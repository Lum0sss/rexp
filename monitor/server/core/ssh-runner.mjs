// Cross-platform SSH runner (ported & generalized from grab/watch.mjs).
// Handles Windows Git ssh.exe ACL workaround, jump hosts, persistent streaming with
// exponential backoff reconnect, and bounded one-shot command execution.
import { execFile, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const GIT_SSH_WIN = "C:\\Program Files\\Git\\usr\\bin\\ssh.exe";

export function detectSshBinary(configured) {
  if (configured && existsSync(configured)) return configured;
  if (process.platform === "win32" && existsSync(GIT_SSH_WIN)) return GIT_SSH_WIN;
  return "ssh";
}

export class SshRunner {
  constructor(sshConfig = {}) {
    this.binary = detectSshBinary(sshConfig.binary);
    this.connectTimeoutSec = sshConfig.connectTimeoutSec ?? 15;
    this.serverAliveIntervalSec = sshConfig.serverAliveIntervalSec ?? 15;
    this.serverAliveCountMax = sshConfig.serverAliveCountMax ?? 3;
    this.reconnectBaseMs = sshConfig.reconnectBaseMs ?? 5000;
    this.reconnectMaxMs = sshConfig.reconnectMaxMs ?? 60000;
    this.activeChildren = new Set();
  }

  buildArgs(target, remoteCommand) {
    const args = [
      "-o", "BatchMode=yes",
      "-o", `ConnectTimeout=${this.connectTimeoutSec}`,
      "-o", `ServerAliveInterval=${this.serverAliveIntervalSec}`,
      "-o", `ServerAliveCountMax=${this.serverAliveCountMax}`,
      "-o", "StrictHostKeyChecking=accept-new",
    ];

    if (target.configFile) {
      args.push("-F", target.configFile);
    }

    if (target.alias) {
      if (target.jumpHost) args.push("-J", target.jumpHost);
      args.push(target.alias);
    } else if (target.host) {
      if (target.keyFile) {
        args.push("-i", target.keyFile, "-o", "IdentitiesOnly=yes");
      }
      if (target.jumpHost) {
        args.push("-J", target.jumpHost);
      }
      if (target.port) {
        args.push("-p", String(target.port));
      }
      const userPrefix = target.user ? `${target.user}@` : "";
      args.push(`${userPrefix}${target.host}`);
    } else {
      throw new Error("SSH target must specify either alias or host");
    }

    args.push(remoteCommand);
    return args;
  }

  buildSpawnSpec(target, remoteCommand) {
    if (target?.local) {
      if (process.platform === "win32") {
        return { bin: "cmd.exe", args: ["/d", "/s", "/c", remoteCommand] };
      }
      return { bin: "bash", args: ["-lc", remoteCommand] };
    }
    return { bin: this.binary, args: this.buildArgs(target, remoteCommand) };
  }

  /**
   * Run a one-shot remote (or local) command and resolve with { stdout, stderr }.
   */
  async exec(target, remoteCommand, { timeoutMs = 20000 } = {}) {
    const { bin, args } = this.buildSpawnSpec(target, remoteCommand);
    const { stdout, stderr } = await execFileAsync(bin, args, {
      timeout: timeoutMs,
      maxBuffer: 4 * 1024 * 1024,
      windowsHide: true,
    });
    return { stdout: String(stdout), stderr: String(stderr) };
  }

  /**
   * Spawn a persistent streaming SSH (or local) process with automatic exponential backoff reconnect.
   * Returns a handle with stop().
   */
  stream(target, remoteCommand, { onLine, onError, onState }) {
    let stopped = false;
    let child = null;
    let timer = null;
    let attempts = 0;

    const connect = () => {
      if (stopped) return;
      onState?.("connecting");
      const { bin, args } = this.buildSpawnSpec(target, remoteCommand);
      const proc = spawn(bin, args, {
        stdio: ["ignore", "pipe", "pipe"],
        windowsHide: true,
      });
      child = proc;
      this.activeChildren.add(proc);

      let buf = "";
      let receivedData = false;

      proc.stdout.on("data", (chunk) => {
        if (!receivedData) {
          receivedData = true;
          attempts = 0;
          onState?.("connected");
        }
        buf += chunk.toString("utf8");
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (line.length) onLine?.(line);
        }
      });

      proc.stderr.on("data", (chunk) => {
        const lines = chunk.toString("utf8").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
        const meaningful = lines.filter((l) => !/Warning: Permanently added|Pseudo-terminal/.test(l));
        if (meaningful.length) {
          onError?.(meaningful.at(-1));
        }
      });

      proc.on("error", (err) => {
        onError?.(err.message);
      });

      proc.on("exit", (code, signal) => {
        this.activeChildren.delete(proc);
        if (child === proc) child = null;
        if (stopped) return;
        attempts += 1;
        const delay = Math.min(this.reconnectMaxMs, this.reconnectBaseMs * 2 ** Math.min(attempts - 1, 4));
        onState?.("reconnecting", { code, signal, retryInMs: delay });
        timer = setTimeout(connect, delay);
      });
    };

    connect();

    return {
      stop: () => {
        stopped = true;
        if (timer) clearTimeout(timer);
        if (child) {
          try {
            child.kill();
          } catch {}
          this.activeChildren.delete(child);
          child = null;
        }
      },
    };
  }

  closeAll() {
    for (const proc of this.activeChildren) {
      try {
        proc.kill();
      } catch {}
    }
    this.activeChildren.clear();
  }
}
