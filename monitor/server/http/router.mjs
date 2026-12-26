// Zero-dependency HTTP micro-router with param extraction, JSON helpers, and safe static SPA serving.
import { createReadStream, existsSync, statSync } from "node:fs";
import { extname, resolve, sep } from "node:path";

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
  ".woff": "font/woff",
};

function compilePattern(pattern) {
  const keys = [];
  const regexStr = pattern
    .replace(/\/+$/, "")
    .split("/")
    .map((seg) => {
      if (seg.startsWith(":")) {
        keys.push(seg.slice(1));
        return "([^/]+)";
      }
      return seg.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    })
    .join("/");
  return { regex: new RegExp(`^${regexStr || "/"}$`), keys };
}

async function readJsonBody(req, maxBytes = 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > maxBytes) throw Object.assign(new Error("Request body too large"), { statusCode: 413 });
    chunks.push(chunk);
  }
  if (!chunks.length) return {};
  const text = Buffer.concat(chunks).toString("utf8").trim();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    throw Object.assign(new Error("Invalid JSON body"), { statusCode: 400 });
  }
}

export class Router {
  #routes = [];

  add(method, pattern, handler) {
    const compiled = compilePattern(pattern);
    this.#routes.push({ method: method.toUpperCase(), ...compiled, handler });
  }

  get(pattern, handler) { this.add("GET", pattern, handler); }
  post(pattern, handler) { this.add("POST", pattern, handler); }
  put(pattern, handler) { this.add("PUT", pattern, handler); }
  delete(pattern, handler) { this.add("DELETE", pattern, handler); }

  match(method, pathname) {
    const normalized = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
    for (const r of this.#routes) {
      if (r.method !== method) continue;
      const m = normalized.match(r.regex);
      if (!m) continue;
      const params = {};
      for (let i = 0; i < r.keys.length; i++) {
        params[r.keys[i]] = decodeURIComponent(m[i + 1]);
      }
      return { handler: r.handler, params };
    }
    return null;
  }

  async dispatch(req, res, url) {
    const found = this.match(req.method.toUpperCase(), url.pathname);
    if (!found) return false;

    req.params = found.params;
    req.query = url.searchParams;
    if (["POST", "PUT", "PATCH"].includes(req.method.toUpperCase())) {
      req.body = await readJsonBody(req);
    }
    await found.handler(req, res);
    return true;
  }
}

export function decorateResponse(res) {
  let statusCode = 200;
  res.status = (code) => {
    statusCode = code;
    return res;
  };
  res.json = (data) => {
    if (res.writableEnded) return;
    const payload = JSON.stringify(data);
    res.writeHead(statusCode, {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "Content-Length": Buffer.byteLength(payload),
    });
    res.end(payload);
  };
  return res;
}

export function tryServeStatic(req, res, staticRoot, pathname) {
  if (req.method !== "GET" && req.method !== "HEAD") return false;
  if (!staticRoot || !existsSync(staticRoot)) return false;

  const root = resolve(staticRoot);
  const rel = decodeURIComponent(pathname).replace(/^\/+/, "");
  let target = resolve(root, rel || "index.html");

  if (!target.startsWith(root + sep) && target !== root) {
    res.writeHead(403);
    res.end("Forbidden");
    return true;
  }

  if (existsSync(target) && statSync(target).isDirectory()) {
    target = resolve(target, "index.html");
  }

  // SPA fallback for client-side routes
  if (!existsSync(target)) {
    if (extname(rel)) return false;
    target = resolve(root, "index.html");
    if (!existsSync(target)) return false;
  }

  const ext = extname(target).toLowerCase();
  const mime = MIME_TYPES[ext] ?? "application/octet-stream";
  const cacheControl = ext === ".html" ? "no-cache" : "public, max-age=31536000, immutable";
  res.writeHead(200, { "Content-Type": mime, "Cache-Control": cacheControl });
  if (req.method === "HEAD") {
    res.end();
    return true;
  }
  createReadStream(target).pipe(res);
  return true;
}
