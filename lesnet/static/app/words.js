// LesNet in other languages. The app is written in English. This swaps each text for the chosen language as it reaches the
// page, before it is painted. A text without a translation stays in English, so nothing is ever blank.
//
// words-xx.js holds one language, English on the left. {n} and {m} are numbers. {d} and {e} are kept as they are: dates
// and the names people type. {x} and {y} are translated in their turn.
(function (g) {
  "use strict";
  const NAMES = { en: "English", de: "Deutsch", es: "Español", fr: "Français", it: "Italiano", pt: "Português" };
  const exact = new Map(), small = new Map(), shapes = [], HOLE = /\{(\w)\}/g;
  const W = { NAMES, lang: "en", locale: "en-GB", say, learn, choose, ready: Promise.resolve(), missed: null };

  function learn(list, nouns = false) {                                  // nouns: a language that keeps its capitals inside a sentence
    for (const [en, other] of Object.entries(list)) {
      if (en.search(HOLE) < 0) { exact.set(en, other); small.set(en[0].toLowerCase() + en.slice(1), nouns ? other : other[0].toLowerCase() + other.slice(1)); continue; }
      const holes = [], re = en.replace(/[.*+?^$()|[\]\\]/g, "\\$&").replace(HOLE, (_, k) => { holes.push(k); return k === "n" || k === "m" ? "(\\d+)" : "(.+?)"; });
      shapes.push([new RegExp("^" + re + "$"), holes, other, en.replace(HOLE, "").length]);
    }
    shapes.sort((a, b) => b[3] - a[3]);                                  // the most particular first
  }
  function whole(t) {
    if (exact.has(t)) return exact.get(t); if (small.has(t)) return small.get(t);
    // An {x} never runs on into the next sentence: that one has a translation of its own.
    for (const [re, holes, other] of shapes) { const m = re.exec(t); if (m && !holes.some((k, i) => (k === "x" || k === "y") && /[.?!] /.test(m[i + 1]))) return other.replace(HOLE, (_, k) => { const v = m[holes.indexOf(k) + 1]; return k === "x" || k === "y" ? say(v, true) : v; }); }
    const bare = /[^.]\.$/.test(t) ? whole(t.slice(0, -1)) : null; return bare == null ? null : bare + ".";      // the app adds the full stop itself in places
  }
  // Texts are often several sentences, or a list, put together by the app: translate the longest runs it knows.
  function runs(bits, sep) {
    let out = "", hits = 0;
    for (let i = 0, j; i < bits.length; i = j) {
      let hit = null; for (j = bits.length; j > i && (hit = whole(bits.slice(i, j).join(sep))) == null;) j--;
      if (hit == null) { hit = bits[i]; j = i + 1; W.missed?.add(hit); } else hits++;
      out += (i ? sep : "") + hit;
    }
    return hits ? out : null;
  }
  function say(text, list = false) {
    if (!exact.size || !/[A-Za-z]{2}/.test(text)) return text;
    const t = text.trim().replace(/\s+/g, " "), one = whole(t); let out = one;
    if (out == null) { const s = t.replace(/([.?!]) /g, "$1\n").split("\n"); if (s.length > 1) out = runs(s, " "); }
    if (out == null && list) for (const sep of [", ", "; "]) if (out == null && t.includes(sep)) out = runs(t.split(sep), sep);
    if (out == null) { W.missed?.add(t); return text; }
    return text.match(/^\s*/)[0] + out + text.match(/\s*$/)[0];
  }

  // ---- on the page
  const ATTRS = ["aria-label", "placeholder", "alt"];
  function put(e) {
    if (e.nodeType === 3) { if (/^(SCRIPT|STYLE)$/.test(e.parentNode?.nodeName)) return; const t = say(e.data); if (t !== e.data) e.data = t; return; }
    if (e.nodeType !== 1) return; for (const k of ATTRS) if (e.hasAttribute(k)) attr(e, k); for (const c of e.childNodes) put(c);
  }
  function attr(e, k) { const a = e.getAttribute(k), t = say(a); if (t !== a) e.setAttribute(k, t); }
  function watch() {
    const page = g.document; page.documentElement.lang = W.lang; page.title = say(page.title); put(page.body);
    const eye = new MutationObserver((list) => {                         // runs before the next paint, so the English is never seen
      for (const m of list) if (m.type === "attributes") attr(m.target, m.attributeName); else if (m.type === "characterData") put(m.target); else m.addedNodes.forEach(put);
      eye.takeRecords();                                                 // its own changes
    });
    eye.observe(page.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS });
  }
  function choose(lang) { try { localStorage.setItem("lesnet-lang", lang); } catch (_) {} location.reload(); }

  if (g.document) {
    const likes = (navigator.languages?.length ? navigator.languages : [navigator.language || "en"]).map(String); let mine = null; try { mine = localStorage.getItem("lesnet-lang"); } catch (_) {}
    W.lang = mine in NAMES ? mine : likes.map((l) => l.slice(0, 2).toLowerCase()).find((l) => l in NAMES) || "en";
    W.locale = likes.find((l) => l.toLowerCase().startsWith(W.lang)) || (W.lang === "en" ? "en-GB" : W.lang);
    if (W.lang !== "en") {
      const at = new URL(document.currentScript.src);
      W.ready = new Promise((ok) => { const s = document.createElement("script"); s.src = new URL(`words-${W.lang}.js${at.search}`, at).href; s.onload = () => { watch(); ok(); }; s.onerror = () => { W.lang = "en"; ok(); }; document.head.append(s); });
    }
  }
  g.LesNetWords = W;
})(typeof self === "undefined" ? globalThis : self);
