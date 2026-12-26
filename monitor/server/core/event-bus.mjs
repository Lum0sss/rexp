// Lightweight typed EventBus used for decoupled plugin-to-plugin and collector-to-SSE messaging.

export class EventBus {
  #listeners = new Map();
  #wildcard = new Set();

  on(event, fn) {
    if (event === "*") {
      this.#wildcard.add(fn);
      return () => this.#wildcard.delete(fn);
    }
    let set = this.#listeners.get(event);
    if (!set) {
      set = new Set();
      this.#listeners.set(event, set);
    }
    set.add(fn);
    return () => set.delete(fn);
  }

  emit(event, payload) {
    const set = this.#listeners.get(event);
    if (set) {
      for (const fn of set) {
        try {
          fn(payload, event);
        } catch (err) {
          console.error(`[event-bus] handler error on "${event}":`, err);
        }
      }
    }
    for (const fn of this.#wildcard) {
      try {
        fn(payload, event);
      } catch (err) {
        console.error(`[event-bus] wildcard error on "${event}":`, err);
      }
    }
  }
}
