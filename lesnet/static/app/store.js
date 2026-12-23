// Where the tracker is kept: the browser's own database on this device. Nothing here is sent anywhere.
//
// A photo is a large value, which browsers keep in a file of its own. If the power goes before that file is written, the record can
// never be read again, and asking for the whole list fails because of it. So a save waits for the disk, and a list that fails is read
// one record at a time: a damaged spot costs that spot, not all of them.
(function (g) {
  "use strict";
  class LesNetStore {
    constructor(idb, name = "lesnet-tracker", tables = ["people", "spots"]) { this.idb = idb; this.name = name; this.tables = tables; this.ok = true; this.mem = {}; this.lost = {}; for (const t of tables) { this.mem[t] = []; this.lost[t] = []; } }
    db() { return new Promise((ok, no) => { const r = this.idb.open(this.name, 1); r.onupgradeneeded = () => { for (const t of this.tables) r.result.createObjectStore(t, { keyPath: "id" }); }; r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); }); }
    async ask(d, t, f) { return new Promise((ok, no) => { const r = f(d.transaction(t).objectStore(t)); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); }); }
    async change(t, f) { const d = await this.db(); await new Promise((ok, no) => { const x = d.transaction(t, "readwrite", { durability: "strict" }); f(x.objectStore(t)); x.oncomplete = ok; x.onerror = x.onabort = () => no(x.error); }); }

    async all(t) {
      let list = []; const lost = [];
      try {
        const d = await this.db();
        try { list = await this.ask(d, t, (s) => s.getAll()); } catch (_) {
          for (const k of await this.ask(d, t, (s) => s.getAllKeys())) try { list.push(await this.ask(d, t, (s) => s.get(k))); } catch (_) { lost.push(k); }
        }
        this.lost[t] = lost;
      } catch (_) { this.ok = false; }
      const held = this.mem[t]; return held.length ? [...list.filter((v) => !held.some((h) => h.id === v.id)), ...held] : list;
    }
    async put(t, v) {                                                    // when the browser refuses, it is held until the page closes, and ok says so
      const rest = this.mem[t].filter((q) => q.id !== v.id);
      try { await this.change(t, (s) => s.put(v)); this.mem[t] = rest; g.navigator?.storage?.persist?.().catch(() => {}); } catch (_) { this.ok = false; this.mem[t] = [...rest, v]; }
    }
    async del(t, id) { this.mem[t] = this.mem[t].filter((q) => q.id !== id); try { await this.change(t, (s) => s.delete(id)); } catch (_) { this.ok = false; } }
    async clear(t) { this.mem[t] = []; try { await this.change(t, (s) => s.clear()); } catch (_) { this.ok = false; } }      // the damaged ones too
  }
  g.LesNetStore = LesNetStore;
})(typeof self === "undefined" ? globalThis : self);
