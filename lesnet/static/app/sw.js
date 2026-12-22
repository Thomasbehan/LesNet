// Offline support, and an instant start: a returning visitor gets the stored page at once, even if the server is
// asleep, and a newer release is fetched behind it for next time.
const CACHE = "lesnet-app", HOME = new URL("/", location.origin).href, FONTS = ["https://fonts.googleapis.com", "https://fonts.gstatic.com"];
const ours = (u) => u.origin === location.origin && (u.pathname.startsWith("/static/") || u.pathname === "/manifest.webmanifest");
const listed = (html) => { const m = html.match(/name="lesnet-files" content="([^"]+)"/); return m && m[1].split(" ").map((f) => new URL(f, location.origin).href); };

// The page names every file it needs. They are all stored before the new page replaces the old one, so a release
// that arrives halfway never leaves a page without its files. A host's "waking up" page names none and is ignored.
async function refresh() {
  const c = await caches.open(CACHE), r = await fetch(HOME, { cache: "no-store" }); if (!r.ok) return;
  const html = await r.clone().text(), files = listed(html); if (!files) return;
  const old = await c.match(HOME), before = old ? await old.text() : "";
  await Promise.all(files.map(async (u) => { if (!(await c.match(u))) { const f = await fetch(u); if (!f.ok) throw new Error(u); await c.put(u, f); } }));
  if (before === html) return;
  await c.put(HOME, r);
  const keep = new Set([HOME, ...files, ...(listed(before) || [])]);      // the page still open may need its own files
  for (const k of await c.keys()) if (new URL(k.url).origin === location.origin && !keep.has(k.url)) await c.delete(k);
}

self.addEventListener("install", (e) => { self.skipWaiting(); e.waitUntil(refresh().catch(() => {})); });
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  const u = new URL(e.request.url); if (e.request.method !== "GET") return;
  if (e.request.mode === "navigate" && u.origin === location.origin && u.pathname === "/") {
    const page = caches.open(CACHE).then((c) => c.match(HOME));
    e.respondWith(page.then((hit) => hit || fetch(e.request)));
    e.waitUntil(page.then((hit) => hit && refresh()).catch(() => {}));
  } else if (ours(u) || FONTS.includes(u.origin)) {
    e.respondWith((async () => {
      const c = await caches.open(CACHE), hit = await c.match(e.request); if (hit) return hit;
      const r = await fetch(e.request); if (r.ok) c.put(e.request, r.clone()); return r;
    })());
  }
});
