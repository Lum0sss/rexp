// SSE Hub: coalesced real-time broadcasting, initial snapshot replay, keepalive heartbeats,
// and Nginx-safe `X-Accel-Buffering: no` for bwh reverse-proxy deployments.

export class SseHub {
  #clients = new Set();
  #flushTimer = null;
  #heartbeatTimer = null;
  #dirty = false;

  constructor({ eventBus, store, pluginHost, coalesceMs = 1500, heartbeatMs = 20000 }) {
    this.eventBus = eventBus;
    this.store = store;
    this.pluginHost = pluginHost;
    this.coalesceMs = coalesceMs;

    for (const ev of ["telemetry:gpu", "telemetry:cpu", "telemetry:processes", "telemetry:channel"]) {
      this.eventBus.on(ev, () => this.#scheduleSnapshot());
    }
    for (const ev of ["node:upsert", "node:remove", "health:update", "monitoring:changed"]) {
      this.eventBus.on(ev, () => this.broadcastSnapshot());
    }
    this.eventBus.on("plugin:status", (statuses) => {
      this.broadcast("plugins", statuses);
    });
    this.eventBus.on("event:logged", (entry) => {
      this.broadcast("event", entry);
    });

    this.#heartbeatTimer = setInterval(() => {
      let dropped = false;
      for (const res of [...this.#clients]) {
        try {
          res.write(": ping\n\n");
        } catch {
          this.#clients.delete(res);
          dropped = true;
        }
      }
      if (dropped) this.pluginHost.setViewerCount(this.#clients.size);
    }, heartbeatMs);
    this.#heartbeatTimer.unref?.();
  }

  get clientCount() {
    return this.#clients.size;
  }

  handleRequest(req, res) {
    res.writeHead(200, {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    });

    this.#clients.add(res);
    this.pluginHost.setViewerCount(this.#clients.size);
    this.#writeEvent(res, "snapshot", this.store.buildSnapshot());
    this.#writeEvent(res, "plugins", this.pluginHost.getPluginStatuses());

    req.on("close", () => {
      if (this.#clients.delete(res)) {
        this.pluginHost.setViewerCount(this.#clients.size);
      }
    });
  }

  #scheduleSnapshot() {
    if (!this.#clients.size) return;
    this.#dirty = true;
    if (this.#flushTimer) return;
    this.#flushTimer = setTimeout(() => {
      this.#flushTimer = null;
      if (this.#dirty) {
        this.#dirty = false;
        this.broadcastSnapshot();
      }
    }, this.coalesceMs);
    this.#flushTimer.unref?.();
  }

  broadcastSnapshot() {
    if (!this.#clients.size) return;
    this.broadcast("snapshot", this.store.buildSnapshot());
  }

  broadcast(eventName, data) {
    if (!this.#clients.size) return;
    const frame = `event: ${eventName}\ndata: ${JSON.stringify(data)}\n\n`;
    let dropped = false;
    for (const res of [...this.#clients]) {
      try {
        res.write(frame);
      } catch {
        this.#clients.delete(res);
        dropped = true;
      }
    }
    if (dropped) this.pluginHost.setViewerCount(this.#clients.size);
  }

  #writeEvent(res, eventName, data) {
    try {
      res.write(`event: ${eventName}\ndata: ${JSON.stringify(data)}\n\n`);
    } catch {
      if (this.#clients.delete(res)) {
        this.pluginHost.setViewerCount(this.#clients.size);
      }
    }
  }

  close() {
    if (this.#flushTimer) clearTimeout(this.#flushTimer);
    if (this.#heartbeatTimer) clearInterval(this.#heartbeatTimer);
    for (const res of this.#clients) {
      try {
        res.end();
      } catch {}
    }
    this.#clients.clear();
  }
}
