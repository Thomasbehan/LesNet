// LesNet's summary for a doctor: one plain page of photos, dates and changes, to print, save as a PDF or copy as text.
//
// It is made and shown on the device; nothing is sent anywhere. What a doctor needs comes first (the photos as taken,
// when, where, what the person noticed) and LesNet's own opinion last. How often that is wrong is said at the top.
(function (g) {
  "use strict";
  // The first photo, the latest, and up to two spread evenly between them.
  function pick(checks, most = 4) {
    const n = checks.length; if (n <= most) return checks.slice();
    return Array.from({ length: most }, (_, i) => checks[Math.round(i * (n - 1) / (most - 1))]);
  }
  // w: the app's own words and pictures { day, nice, esc, figure, place, signs, verdict, size, rates }
  const noticed = (k, w) => w.signs.filter(([key]) => k.signs.includes(key)).map((s) => s[1]);
  // On a flagged spot, what a doctor should rule out comes first, however harmless the closest match. Listed by likeness alone,
  // nearly half of the melanomas in the final test were flagged and still led with a harmless name.
  const SERIOUS = ["melanoma", "squamous cell carcinoma", "basal cell carcinoma", "actinic keratosis"], bad = (q) => SERIOUS.includes(q.label);
  function sort(dx, level, d) {                                           // dx: likeliest first. d: a new result, with what was flagged. None for a saved check
    let list = d ? dx.slice(0, 3) : dx.slice(0, 5); if (level !== "check" && level !== "soon") return { rule: [], also: list };
    if (d?.flagged && !list.some(bad)) list.push(...dx.filter(bad).slice(0, 1));
    if (d?.melFlag) list = [...dx.filter((q) => q.label === "melanoma"), ...list.filter((q) => q.label !== "melanoma")];
    return { rule: list.filter(bad), also: list.filter((q) => !bad(q)) };
  }
  const liked = (k, w) => { const s = sort(k.dx, k.level); return [...s.rule, ...s.also].map((q) => `${w.nice(q.label)} ${Math.max(1, Math.round(q.p * 100))}%`).join(", "); };
  const dates = (s, w) => { const a = w.day(s.checks[0].t), b = w.day(s.checks.at(-1).t); return a === b ? `Photo taken ${a}.` : `${s.checks.length} checks, from ${a} to ${b}.`; };
  const about = (w) => `LesNet is a research tool, not a diagnostic device. On photos from a clinic it had never seen, it flagged ${w.rates[1]}% of melanomas, and also ${100 - w.rates[2]}% of harmless spots. Photos are shown as taken, without enhancement.`;

  function spot(s, w) {
    const last = s.checks.at(-1), seen = noticed(last, w), place = w.place(s), size = w.size(s);
    return `<section class="one"><h2>${w.esc(s.name)}</h2><p>${place ? place + ". " : ""}${dates(s, w)}</p>
      <div class="pics">${s.pos ? `<figure class="map">${w.figure(s.side, `<circle cx="${+s.pos[0]}" cy="${+s.pos[1]}" r="6"/>`)}</figure>` : ""}${pick(s.checks).map((k) => `<figure><img src="${k.img}" alt="The spot on ${w.day(k.t)}"><figcaption>${w.day(k.t)}</figcaption></figure>`).join("")}</div>
      <dl><dt>Noticed by the person</dt><dd>${seen.length ? seen.map(w.esc).join(". ") + "." : "None of the warning signs asked about."}</dd>${size ? `<dt>Size</dt><dd>${size}</dd>` : ""}</dl>
      <table><thead><tr><th>Date</th><th>LesNet's advice</th><th>Possible matches</th></tr></thead><tbody>${s.checks.slice(-8).reverse().map((k) => `<tr><td>${w.day(k.t)}</td><td>${w.verdict[k.level][0]}</td><td>${liked(k, w)}</td></tr>`).join("")}</tbody></table></section>`;
  }
  const page = (person, spots, w, now = Date.now()) => `<h1>Skin spot summary</h1><p>${person ? `For ${w.esc(person)}. ` : ""}Made ${w.day(now)}.</p><p class="small">${about(w)}</p>${spots.map((s) => spot(s, w)).join("")}`;

  function text(person, spots, w, now = Date.now()) {
    const one = (s) => { const last = s.checks.at(-1), place = w.place(s), size = w.size(s); return [s.name, `${place ? place + ". " : ""}${dates(s, w)}`, `Noticed: ${noticed(last, w).join("; ") || "none of the warning signs asked about"}`, ...(size ? [`Size: ${size}`] : []), ...s.checks.slice(-8).reverse().map((k) => `${w.day(k.t)}: ${w.verdict[k.level][0]}. Possible matches: ${liked(k, w)}`)].join("\n"); };
    return [`Skin spot summary${person ? ` for ${person}` : ""}, ${w.day(now)}`, about(w), ...spots.map(one)].join("\n\n");
  }
  g.LesNetReport = { page, text, pick, sort };
})(typeof self === "undefined" ? globalThis : self);
