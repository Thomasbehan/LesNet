// LesNet skin lens: screens, live scanner, results and the tracker, which keeps everything on this device.
// Rule: nothing a person does may end in a dead end or a technical error. Every refusal says what to do next.
{
"use strict";
const TAG = document.currentScript, HERE = new URL(".", TAG.src).href, VER = new URL(TAG.src).search, S = 512, M = 256;   // S: working size of a photo, M: size the model sees
// In the installed phone app the phone scores the photo itself: the page asks it the server's two questions in a message.
const phone = !!window.lesnetPhone; if (phone) {
  let n = 0; const open = new Map(), text = (b) => { let s = ""; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); };
  const ask = (path, more) => new Promise((ok, no) => { open.set(++n, { ok, no }); lesnetPhone.postMessage(JSON.stringify({ id: n, path, ...more })); });
  lesnetPhone.onmessage = ({ data }) => { const d = JSON.parse(data), p = open.get(d.id); open.delete(d.id); if (p) d.status === 200 ? p.ok(d.body) : p.no(new Error("phone " + d.status)); };
  window.askPhone = (path, rgb) => ask(path, rgb && { photo: text(rgb) }); window.lesnetSave = async (name, file) => ask("/save", { name, text: await file.text() }); window.lesnetBright = (on) => ask("/bright", { on }).catch(() => {}); window.lesnetPrint = (name) => ask("/print", { name }); window.lesnetUnlock = () => ask("/unlock").then((r) => r.ok); window.lesnetPrivate = (on) => ask("/private", { on }).catch(() => {}); window.lesnetRemind = (times, may) => ask("/remind", { times, may }).then((r) => r.on, () => false);
}
const CHECKER = phone ? "phone" : TAG.dataset.check || location.origin;       // the server that scores a photo; it keeps nothing
const installed = matchMedia("(display-mode: standalone)").matches || navigator.standalone;
const $ = (q, r = document) => r.querySelector(q), $$ = (q, r = document) => [...r.querySelectorAll(q)];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const canvas = (w, h = w) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; };
const view = $("#view");
if (!phone) { const l = document.createElement("link"); l.rel = "stylesheet"; l.crossOrigin = ""; l.href = "https://fonts.googleapis.com/css2?family=Roboto+Flex:opsz,wdth,wght@8..144,100..151,300..700&display=swap"; document.head.append(l); }   // added here so a slow font never holds up the page; the phone app carries its own

// ------------------------------------------------------------------ engine: worker first, page thread if workers are refused
const engine = (() => {
  let worker = null, n = 0, local = null, ready = null; const open = new Map();
  const script = (src) => new Promise((ok, no) => { const s = document.createElement("script"); s.src = HERE + src + VER; s.onload = ok; s.onerror = no; document.head.append(s); });
  try {
    worker = new Worker(HERE + "engine.js" + VER);
    worker.onmessage = ({ data }) => { if (data.ask) return void askPhone(data.path, data.rgb).then((r) => worker.postMessage({ ask: data.ask, r }), (e) => worker.postMessage({ ask: data.ask, e: e.message })); const p = open.get(data.id); open.delete(data.id); if (p) data.e ? p.no(new Error(data.e)) : p.ok(data.r); };
    worker.onerror = () => { worker = null; for (const [id, p] of open) { open.delete(id); direct(p.op, p.args).then(p.ok, p.no); } };
  } catch (_) { worker = null; }
  async function direct(op, args) { await (local ||= script("engine.js")); return self.LesNetEngine[op](...args); }
  const call = (op, ...args) => worker ? new Promise((ok, no) => { const id = ++n; open.set(id, { ok, no, op, args }); worker.postMessage({ id, op, args }); }) : direct(op, args);
  return { call, ready: false,                                          // load: wake the checker; it may have been asleep
    load() { ready ||= call("connect", CHECKER).then(() => { engine.ready = true; }); ready.catch(() => { ready = null; }); return ready; } };
})();

// ------------------------------------------------------------------ on-device storage for the tracker
const store = new LesNetStore((() => { try { return window.indexedDB; } catch (_) { return null; } })());
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const tr = LesNetWords.say, day = (t) => new Date(t).toLocaleDateString(LesNetWords.locale, { day: "numeric", month: "short", year: "numeric" });

// ------------------------------------------------------------------ words
const DX = {
  "nevus": ["Common mole", "A harmless cluster of pigment cells. Most adults have several."],
  "seborrheic keratosis": ["Seborrhoeic keratosis", "A harmless growth that often looks waxy or stuck on. Very common with age."],
  "actinic keratosis": ["Actinic keratosis", "Rough, sun-damaged skin. Not cancer, but a small share turn into one, so it is worth treating."],
  "basal cell carcinoma": ["Basal cell carcinoma", "The most common skin cancer. It grows slowly, rarely spreads and is very treatable."],
  "squamous cell carcinoma": ["Squamous cell carcinoma", "A common skin cancer that can spread if it is left. Usually cured when removed early."],
  "melanoma": ["Melanoma", "The most serious of the common skin cancers. Early removal makes a very large difference."],
  "other harmless spot": ["Another harmless spot", "Such as a skin tag, a firm scar-like bump, a wart or a small knot of blood vessels."],
};
const nice = (l) => (DX[l] || [l])[0];
const SIGNS = [                                                          // key, full wording for the doctor's summary, short wording, icon
  ["changed", "It has changed size, shape or colour", "Changed", '<circle cx="6" cy="16" r="3"/><circle cx="16" cy="9" r="6"/><path d="M4 9V4h5"/>'], ["bleeds", "It bleeds, crusts or hasn't healed in 4 weeks", "Bleeds or won't heal", '<path d="M12 3s6.500 7 6.500 11.500a6.500 6.500 0 01-13 0C5.500 10 12 3 12 3z"/>'], ["odd", "It looks different from my other spots", "Unlike my others", '<circle cx="5.500" cy="6" r="2.200"/><circle cx="5.500" cy="18" r="2.200"/><circle cx="19" cy="6" r="2.200"/><path d="M11 13c2-3 8-2.500 9 1s-2 7-5 6-6-4-4-7z"/>'],
  ["fast", "It's a firm lump that is growing quickly", "Firm, growing fast", '<path d="M2 19h4c1-7 4-10 6-10s5 3 6 10h4M12 6V2M9.500 4L12 1.500 14.500 4"/>'], ["site", "It's under a nail, or on a palm or sole", "Under a nail, or on a palm or sole", '<path d="M7 21v-6l-3-4a1.600 1.600 0 012.500-2L8 11V4.500a1.500 1.500 0 013 0V10M11 9V3.500a1.500 1.500 0 013 0V10M14 10V5a1.500 1.500 0 013 0v9c0 3-1 5-2 7"/>'],
];
const KIND = {
  bare: ["No spot here", "Put one spot in the middle and move closer."], screen: ["That's a screen or a print", "Point at real skin, or add the original photo."],
  object: ["That's not a skin spot", "I only understand close-ups of skin."], unreadable: ["Couldn't open that file", "Try a JPEG or PNG."],
};
const LAYERS = [
  ["photo", "Photo", (d, s) => s.way === "light" ? "As taken, with the light on" : "As taken"],
  ["view", "Enhanced", (d) => d.frames > 1 ? `${d.frames} frames merged to remove glare` : "Light evened, detail lifted"],
  ["relief", "3D", () => "Drag to turn. Height means darkness."],
  ["pigment", "Pigment", () => "Where brown pigment sits"],
  ["blood", "Blood", () => "Where redness sits"],
  ["focus", "Focus", () => "What raised the score"],
];

// ------------------------------------------------------------------ motion: one easing, short, and only where something changed
const OUT = "cubic-bezier(.2,.85,.25,1)";
const move = (el, frames, o = {}) => calm || !el ? null : el.animate(frames, { duration: 520, easing: OUT, ...o });
const count = (el) => { const to = +el.dataset.n, t0 = performance.now(); if (calm) return; const f = (t) => { if (!el.isConnected || +el.dataset.n !== to) return; const k = Math.max(0, Math.min(1, (t - t0) / 900)), v = Math.round(to * (1 - (1 - k) ** 4)); el.textContent = v + "%"; if (k < 1) requestAnimationFrame(f); }; f(t0); };
const seen = new IntersectionObserver((es) => es.forEach((e) => { if (!e.isIntersecting) return; seen.unobserve(e.target); if (e.target.dataset.n) count(e.target); else move(e.target, [{ width: 0 }, {}], { duration: 950 }); }));
const enliven = (root) => $$("[data-n],.track b", root).forEach((e) => seen.observe(e));
const bar = (t, v, me = 0, k = "") => `<div class="bar ${me ? "me" : ""}" data-k="${k}"><span><span>${t}</span><span class="num" data-n="${v}">${v}%</span></span><span class="track"><b style="width:${v}%"></b></span></div>`;
const fold = (head, body, cls = "") => `<div class="fold ${cls}"><button aria-expanded="false" data-fold>${head}</button><div><div>${body}</div></div></div>`;
const seg = (id, label, opts, k = 0) => `<div class="seg" id="${id}" role="group" aria-label="${label}" style="--c:${opts.length};--k:${k}">${opts.map((t, i) => `<button data-k="${i}" aria-pressed="${i === k}">${t}</button>`).join("")}</div>`;
const onSeg = (id, f) => { const s = $("#" + id); s.onclick = (e) => { const b = e.target.closest("button"); if (!b) return; s.style.setProperty("--k", b.dataset.k); $$("button", s).forEach((q) => q.setAttribute("aria-pressed", q === b)); f(+b.dataset.k); }; };
addEventListener("click", (e) => { const b = e.target.closest?.("[data-fold]"); if (b) b.setAttribute("aria-expanded", b.parentElement.classList.toggle("open")); });
addEventListener("pointerdown", (e) => { const b = e.target.closest?.(".btn,.tile"); if (!b || b.disabled) return; const r = b.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; b.style.setProperty("--tx", x + "px"); b.style.setProperty("--ty", y + "px"); if (calm || !b.matches(".btn")) return; const s = document.createElement("span"), d = r.width * 2.2; s.className = "rip"; s.style.cssText = `width:${d}px;height:${d}px;left:${x - d / 2}px;top:${y - d / 2}px`; b.append(s); s.animate([{ transform: "scale(0)", opacity: 0.22 }, { transform: "scale(1)", opacity: 0 }], { duration: 650, easing: OUT }).onfinish = () => s.remove(); });

// ------------------------------------------------------------------ the lens: LesNet's logo as an instrument
// Twelve capsules, clockwise from the top, exactly as in the logo: singles on the axes, pairs on the diagonals. The lens edge is radius 1.
function rays(a, s, off) {
  const out = []; for (let q = 0; q < 4; q++) for (const [deg, o, r0, r1] of [[q * 90 - 90, 0, a, a + s], [q * 90 - 45, -off, a - s * 0.2, a + s * 1.75], [q * 90 - 45, off, a - s * 0.2, a + s * 1.75]]) { const t = deg * Math.PI / 180, c = Math.cos(t), n = Math.sin(t); out.push([c * r0 - n * o, n * r0 + c * o, c * r1 - n * o, n * r1 + c * o]); }
  return out;
}
const R12 = rays(1.32, 0.34, 0.165);
const IRIS = `<defs><linearGradient id="rise" gradientUnits="userSpaceOnUse" x1="-.3" y1="-1.1" x2=".3" y2="1.1"><stop stop-color="#ffc800"/><stop offset=".5" stop-color="#ff8f3f"/><stop offset="1" stop-color="#ff5f4c"/></linearGradient></defs><g class="iris"><circle r="1.045" fill="none" stroke="url(#rise)" stroke-width=".04"/>${[[0, -1], [1, 0], [0, 1], [-1, 0]].map(([x, y]) => `<circle cx="${x * 1.05}" cy="${y * 1.05}" r=".05" fill="url(#rise)"/>`).join("")}</g>`;
class Lens {
  constructor(el) {
    const L = (cls) => R12.map((r, i) => `<line class="${cls}" style="--i:${i}" x1="${r[0]}" y1="${r[1]}" x2="${r[2]}" y2="${r[3]}" stroke-width=".2" pathLength="1"/>`).join("");
    el.innerHTML = `<svg viewBox="-2 -2 4 4" aria-hidden="true"><g class="rays">${L("off")}<g class="lit">${L("")}</g></g>${IRIS}</svg><div class="glass"><canvas width="720" height="720"></canvas></div><svg viewBox="-2 -2 4 4" aria-hidden="true"><path class="trace" pathLength="1" d=""/></svg>`;
    this.el = el; this.lit = $$(".lit line", el); this.g = $(".glass", el); this.c = $("canvas", this.g); this.x = this.c.getContext("2d"); this.now = null; this.run = 0;
  }
  idle(on) { this.el.classList.toggle("idle", on); }
  busy(on) { this.el.classList.toggle("busy", on); }
  progress(p, spin) {                                                    // each capsule fills from the inside out
    this.lit.forEach((l, i) => { const f = Math.max(0, Math.min(1, p * 12 - i)), glow = spin == null ? 0 : Math.max(0, 1 - ((spin * 12 - i + 12) % 12) / 4); l.style.strokeDasharray = `${Math.max(f, glow > 0 ? 1 : 0)} 2`; l.style.opacity = f > 0.02 ? 1 : glow * 0.7; });
  }
  setup(p) { if (p < 1) { this.idle(false); this.progress(p); } else { this.progress(0); this.idle(true); } }
  bare() { this.g.className = "glass"; this.g.onpointerdown = this.g.onpointermove = this.g.onpointerup = this.g.onpointercancel = this.g.onkeydown = null; for (const a of ["role", "tabindex", "aria-label", "aria-valuenow"]) this.g.removeAttribute(a); $(".gl", this.g)?.remove(); return ++this.run; }
  show(src, wipe) {                                                     // a new layer grows out from the centre of the lens
    const W = 720, x = this.x, old = this.now, id = this.bare(); this.now = src;
    if (!wipe || calm || !old) { x.drawImage(src, 0, 0, W, W); return; }
    const t0 = performance.now(), step = (t) => {
      if (id !== this.run) return; const k = Math.max(0, Math.min(1, (t - t0) / 520)), r = (1 - (1 - k) ** 3) * W * 0.52;
      x.drawImage(old, 0, 0, W, W); x.save(); x.beginPath(); x.arc(W / 2, W / 2, r, 0, 7); x.clip(); x.drawImage(src, 0, 0, W, W); x.restore();
      if (k < 1) { x.strokeStyle = "rgba(255,255,255,.85)"; x.lineWidth = 4; x.beginPath(); x.arc(W / 2, W / 2, r, 0, 7); x.stroke(); requestAnimationFrame(step); }
    }; requestAnimationFrame(step);
  }
  compare(a, b, label, start = 0.5) {                                    // left of the handle is a, right is b
    const W = 720, x = this.x, id = this.bare(), g = this.g; this.now = b; let p = 1;
    const paint = () => { const X = p * W; x.drawImage(a, 0, 0, W, W); if (p < 1) x.drawImage(b, X / W * b.width, 0, (1 - p) * b.width, b.height, X, 0, W - X, W); if (p > 0.01 && p < 0.99) { x.fillStyle = "#fff"; x.fillRect(X - 2, 0, 4, W); x.beginPath(); x.arc(X, W / 2, 27, 0, 7); x.fill(); x.strokeStyle = "#0c3c6c"; x.lineWidth = 6; x.lineCap = x.lineJoin = "round"; for (const d of [-1, 1]) { x.beginPath(); x.moveTo(X + d * 8, W / 2 - 9); x.lineTo(X + d * 16, W / 2); x.lineTo(X + d * 8, W / 2 + 9); x.stroke(); } } g.setAttribute("aria-valuenow", Math.round(p * 100)); };
    g.classList.add("drag"); g.tabIndex = 0; g.setAttribute("role", "slider"); g.setAttribute("aria-label", label);
    const to = (e) => { const r = g.getBoundingClientRect(); p = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)); this.run = -id; paint(); }; let held = false;
    g.onpointerdown = (e) => { held = true; g.setPointerCapture(e.pointerId); to(e); }; g.onpointermove = (e) => { if (held) to(e); }; g.onpointerup = g.onpointercancel = () => { held = false; };
    g.onkeydown = (e) => { const d = { ArrowLeft: -0.05, ArrowRight: 0.05 }[e.key]; if (d) { e.preventDefault(); this.run = -id; p = Math.max(0, Math.min(1, p + d)); paint(); } };
    if (calm) { p = start; return paint(); } const t0 = performance.now(), step = (t) => { if (this.run !== id) return; const k = Math.max(0, Math.min(1, (t - t0) / 800)); p = 1 - (1 - (1 - k) ** 3) * (1 - start); paint(); if (k < 1) requestAnimationFrame(step); }; requestAnimationFrame(step);
  }
  turn(px, tex) {                                                        // the spot as terrain you can rotate
    if (!relief()) return false; const id = this.bare(), g = this.g, m = relief(); m.set(px, tex); m.c.className = "gl"; g.append(m.c); g.classList.add("turn"); this.now = tex; let yaw = 0, tilt = 0, hold = null, touched = 0;
    g.tabIndex = 0; g.setAttribute("role", "img"); g.setAttribute("aria-label", "3D relief of the spot. Arrow keys turn it.");
    g.onpointerdown = (e) => { hold = [e.clientX, e.clientY, yaw, tilt]; touched = 1; g.setPointerCapture(e.pointerId); }; g.onpointermove = (e) => { if (hold) { yaw = hold[2] - (e.clientX - hold[0]) / 110; tilt = Math.max(0, Math.min(1.25, hold[3] - (e.clientY - hold[1]) / 130)); } }; g.onpointerup = g.onpointercancel = () => { hold = null; };
    g.onkeydown = (e) => { const d = { ArrowLeft: [0.15, 0], ArrowRight: [-0.15, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key]; if (d) { e.preventDefault(); touched = 1; yaw += d[0]; tilt = Math.max(0, Math.min(1.25, tilt + d[1])); } };
    const t0 = performance.now(), step = (t) => { if (this.run !== id || !m.c.isConnected) return; const s = Math.max(0, t - t0) / 1000; if (!touched) { tilt = calm ? 0.85 : 0.92 * (1 - Math.exp(-s * 2)); yaw = calm ? 0.5 : Math.sin(s * 0.45) * 0.9; } m.draw(yaw, tilt); requestAnimationFrame(step); }; requestAnimationFrame(step); return true;
  }
  trace(px, w) { const f = findSpot(px, w), p = $(".trace", this.el); p.classList.remove("on"); if (!f) return p.setAttribute("d", ""); p.setAttribute("d", loop(f.edge.map((r, i) => { const a = i / f.edge.length * Math.PI * 2; return [(f.x + Math.cos(a) * r) * 2, (f.y + Math.sin(a) * r) * 2]; }))); requestAnimationFrame(() => p.classList.add("on")); }
}
const loop = (q) => { const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], n = q.length, s = mid(q[n - 1], q[0]), f = (v) => v.map((k) => k.toFixed(3)).join(" "); return `M${f(s)}` + q.map((p, i) => `Q${f(p)} ${f(mid(p, q[(i + 1) % n]))}`).join("") + "Z"; };

let glr; const relief = () => glr === undefined ? (glr = Relief()) : glr;
function Relief() {
  const N = 112, c = canvas(620), gl = c.getContext("webgl2", { antialias: true, powerPreference: "low-power" }); if (!gl) return null;
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, "#version 300 es\nprecision highp float;\n" + s); gl.compileShader(o); return o; }, P = gl.createProgram();
  gl.attachShader(P, sh(gl.VERTEX_SHADER, "in vec3 p;in vec2 n;uniform vec2 r;out vec2 u;out float h;out float l;void main(){u=p.xy;h=p.z;float a=cos(r.x),b=sin(r.x),c=cos(r.y),s=sin(r.y);vec2 q=vec2(a*p.x-b*p.y,b*p.x+a*p.y);float z=p.z*.62-.16;vec3 k=vec3(q.x,q.y*c+z*s,z*c-q.y*s);gl_Position=vec4(k.xy*.97,-k.z*.3,1.-k.z*.2);l=max(0.,dot(normalize(vec3(-n*.62,1.)),normalize(vec3(-.55,.6,.62))));}"));
  gl.attachShader(P, sh(gl.FRAGMENT_SHADER, "in vec2 u;in float h;in float l;uniform sampler2D t;out vec4 o;void main(){float R=length(u);if(R>.985)discard;vec3 c=texture(t,vec2(u.x*.5+.5,.5-u.y*.5)).rgb*(.42+.82*l);float q=h*8.,e=fwidth(q),d=abs(fract(q-.5)-.5);c=mix(c,vec3(.86,.95,1.),(1.-smoothstep(e*.5,e*1.6,d))*.75*smoothstep(.3,.6,q));c=mix(c,vec3(.7,.86,1.),smoothstep(.955,.98,R));o=vec4(c,1.);}"));
  gl.linkProgram(P); if (!gl.getProgramParameter(P, gl.LINK_STATUS)) return null; gl.useProgram(P); gl.enable(gl.DEPTH_TEST);
  const ix = new Uint16Array((N - 1) * (N - 1) * 6); let k = 0; for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) { const a = j * N + i; ix.set([a, a + 1, a + N, a + 1, a + N + 1, a + N], k); k += 6; }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ix, gl.STATIC_DRAW); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  for (const [nm, sz, of] of [["p", 3, 0], ["n", 2, 12]]) { const a = gl.getAttribLocation(P, nm); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, sz, gl.FLOAT, false, 20, of); }
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); const u = gl.getUniformLocation(P, "r");
  return { c, set(px, tex) {                                              // px: 128 x 128 RGBA. Height is darkness against the surrounding skin, smoothed.
    const w = 128, g = new Float32Array(w * w), rim = []; for (let i = 0; i < w * w; i++) { g[i] = 0.3 * px[i * 4] + 0.59 * px[i * 4 + 1] + 0.11 * px[i * 4 + 2]; const r = Math.hypot(i % w - 63.5, (i / w | 0) - 63.5); if (r > 48 && r < 63) rim.push(g[i]); }
    const base = rim.sort((a, b) => a - b)[rim.length >> 1]; let h = g.map((v) => Math.max(0, base - v)); const top = [...h].sort((a, b) => a - b)[(w * w * 0.985) | 0] || 1; h = h.map((v) => Math.min(1.1, v / Math.max(45, top)));
    for (let pass = 0; pass < 3; pass++) for (const s of [1, w]) { const q = h.slice(); for (let i = 2 * s; i < w * w - 2 * s; i++) h[i] = (q[i - 2 * s] + q[i - s] + q[i] + q[i + s] + q[i + 2 * s]) / 5; }
    const H = (i, j) => { const r = Math.hypot(i / (N - 1) - 0.5, j / (N - 1) - 0.5) * 2, x = Math.max(0, Math.min(127, i / (N - 1) * 127)) | 0, y = Math.max(0, Math.min(127, j / (N - 1) * 127)) | 0; return h[y * w + x] * (1 - Math.max(0, Math.min(1, (r - 0.72) / 0.24))); }, v = new Float32Array(N * N * 5), st = 4 / (N - 1);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) v.set([i / (N - 1) * 2 - 1, 1 - j / (N - 1) * 2, H(i, j), (H(i + 1, j) - H(i - 1, j)) / st, (H(i, j - 1) - H(i, j + 1)) / st], (j * N + i) * 5);
    gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, tex);
  }, draw(yaw, tilt) { gl.viewport(0, 0, c.width, c.height); gl.clearColor(0.016, 0.094, 0.18, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.uniform2f(u, yaw, tilt); gl.drawElements(gl.TRIANGLES, ix.length, gl.UNSIGNED_SHORT, 0); } };
}
const toCanvas = (px, w) => { const c = canvas(w); c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(px), w, w), 0, 0); return c; };
function focusLayer(base, focus) {
  const c = canvas(S), x = c.getContext("2d"); x.filter = "grayscale(1) brightness(.62)"; x.drawImage(base, 0, 0, S, S); x.filter = "none";
  const v = [...focus].sort((a, b) => a - b), lo = v[(v.length * 0.5) | 0], hi = v[(v.length * 0.98) | 0], g = canvas(16), gx = g.getContext("2d"), im = gx.createImageData(16, 16);
  focus.forEach((f, i) => { const t = Math.max(0, Math.min(1, (f - lo) / (hi - lo + 1e-6))); im.data.set([255, 120 + 110 * t, 60 + 60 * t, 235 * t], i * 4); });
  gx.putImageData(im, 0, 0); const k = S * 224 / 258, o = (S - k) / 2; x.imageSmoothingQuality = "high"; x.globalCompositeOperation = "screen"; x.drawImage(g, o, o, k, k); x.globalCompositeOperation = "source-over";
  return c;
}

// Finds the spot by how much each point differs from the surrounding skin. Used for coaching, centring and apparent size.
function findSpot(px, w) {
  const n = w * w, rim = [[], [], []];
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) { const r = Math.hypot(x - w / 2 + 0.5, y - w / 2 + 0.5) / w; if (r > 0.4 && r < 0.5) for (let c = 0; c < 3; c++) rim[c].push(px[(y * w + x) * 4 + c]); }
  const med = rim.map((a) => a.sort((p, q) => p - q)[a.length >> 1]), dev = rim.map((a, c) => a.map((v) => Math.abs(v - med[c])).sort((p, q) => p - q)[a.length >> 1]);
  const noise = (dev[0] + dev[1] + dev[2]) / 3, thr = Math.max(20, noise * 3.6), on = new Uint8Array(n), dev2 = new Float32Array(n), lab = new Int32Array(n); let best = null;
  for (let i = 0; i < n; i++) { const x = i % w - w / 2, y = (i / w | 0) - w / 2; if (Math.hypot(x, y) > w / 2) continue; const d = Math.hypot(px[i * 4] - med[0], px[i * 4 + 1] - med[1], px[i * 4 + 2] - med[2]), dark = med[1] - px[i * 4 + 1]; dev2[i] = dark > 0 ? d : 0; if (d > thr && dark > 6) on[i] = 1; }
  let id = 0; const blobs = [];
  for (let i = 0; i < n; i++) if (on[i] && !lab[i]) {
    const q = [i]; lab[i] = ++id; let a = 0, sx = 0, sy = 0;
    while (q.length) { const p = q.pop(), x = p % w, y = p / w | 0; a++; sx += x; sy += y; for (const [X, Y] of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]]) { const k = Y * w + X; if (X >= 0 && Y >= 0 && X < w && Y < w && on[k] && !lab[k]) { lab[k] = id; q.push(k); } } }
    const b = { id, area: a / n, x: sx / a / w - 0.5, y: sy / a / w - 0.5 }; blobs.push(b); const s = b.area * (1 - Math.min(0.9, Math.hypot(b.x, b.y) * 1.5)); if (!best || s > best.s) best = { ...b, s };
  }
  if (!best || best.area < 0.0025) return null;
  best.many = blobs.filter((b) => b.area > best.area * 0.45).length > 1;
  const inside = []; for (let i = 0; i < n; i++) if (lab[i] === best.id) inside.push(dev2[i]); const cut = inside.sort((p, q) => p - q)[inside.length * 0.92 | 0] * 0.5;      // the visible edge: halfway between skin and the darkest part
  let mx = 0, my = 0, mn = 0; for (let i = 0; i < n; i++) if (lab[i] === best.id && dev2[i] > cut) { mx += i % w; my += i / w | 0; mn++; } best.x = mx / mn / w - 0.5 + 0.5 / w; best.y = my / mn / w - 0.5 + 0.5 / w;
  const T = 48, cx = (best.x + 0.5) * w, cy = (best.y + 0.5) * w, e = Array.from({ length: T }, (_, i) => { const a = i / T * Math.PI * 2, c = Math.cos(a), n = Math.sin(a); let far = 1; for (let r = 1; r < w / 2; r++) { const X = cx + c * r | 0, Y = cy + n * r | 0, k = Y * w + X; if (X < 0 || Y < 0 || X >= w || Y >= w) break; if (lab[k] === best.id && dev2[k] > cut) far = r; } return (far + 1) / w; }), mid = e.map((_, i) => [-3, -2, -1, 0, 1, 2, 3].map((d) => e[(i + d + T) % T]).sort((p, q) => p - q)[3]); e.splice(0, T, ...mid);   // furthest edge of the same blob, so shine inside a spot can't cut it short
  best.edge = e.map((_, i) => (e[(i + T - 2) % T] + e[(i + T - 1) % T] * 2 + e[i] * 3 + e[(i + 1) % T] * 2 + e[(i + 2) % T]) / 9); return best;       // outline, as distance from the middle at 48 angles
}
const blurry = (px) => LesNetCamera.study(px, M).clear < LesNetCamera.BLURRED, dark = (px) => LesNetCamera.study(px, M).mean < 55;
const pads = {};                                                          // one reusable canvas per size: the scanner calls this many times a second
const pixels = (src, sx, sy, sw, sh, w) => { const x = (pads[w] ||= canvas(w).getContext("2d", { willReadFrequently: true })); x.imageSmoothingQuality = "high"; x.fillStyle = "#b9a294"; x.fillRect(0, 0, w, w); x.drawImage(src, sx, sy, sw, sh, 0, 0, w, w); return x.getImageData(0, 0, w, w).data; };

// ------------------------------------------------------------------ app state and frame
let check = null, target = null;                                        // check: shots so far; target: spot being re-checked
const fresh = () => (check = { shots: [], signs: new Set(), done: null });
const camIcon = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.200"/><path d="M12 2v2.500M12 19.500V22M2 12h2.500M19.500 12H22M4.900 4.900l1.800 1.800M17.300 17.300l1.800 1.800M19.100 4.900l-1.800 1.800M6.700 17.300l-1.800 1.800"/></svg>';
const LENS = '<div class="lens" id="eye"></div>';
const DISC = '<p class="disc">Research and triage tool, not a diagnostic device. It can miss cancer. If a spot worries you, see a doctor.</p>';
let leave = null, visit = 0;
const nav = $("nav"), pill = () => { const b = $("[aria-current=page]", nav); if (b) { nav.style.setProperty("--x", b.offsetLeft + "px"); nav.style.setProperty("--w", b.offsetWidth + "px"); } };
addEventListener("resize", pill); document.fonts?.ready.then(pill);
function screen(stage, sheet, { tab = "home", acts = "", flow = false, big = false, tone = "", cls = "" } = {}) {
  const was = $(".lens:not(.open) .glass", view)?.getBoundingClientRect(); leave?.(); leave = null; visit++; const d = document.body.dataset; flow ? (d.flow = 1) : delete d.flow; view.className = cls;
  view.innerHTML = `<div class="stage ${big ? "big" : ""} ${tone ? "verd" : ""}" ${tone ? `style="--tone:var(--${tone})"` : ""}>${stage}</div><div class="sheet"><div class="words">${sheet}</div>${DISC}${acts ? `<div class="acts">${acts}</div>` : ""}</div>`;
  $$("button", nav).forEach((b) => b.dataset.go === tab ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")); pill(); scrollTo(0, 0);
  $$(".words>*").forEach((e, i) => e.style.setProperty("--n", Math.min(i, 6))); $$(".acts>*").forEach((e, i) => e.style.setProperty("--n", i + 1)); const h = $("h1", view); if (h) { h.textContent = tr(h.textContent); const w = h.textContent.split(" "); h.setAttribute("aria-label", h.textContent); h.innerHTML = w.map((t, i) => `<span aria-hidden="true"><i style="--i:${i}">${esc(t)}</i></span>`).join(" "); }
  enliven(view); requestAnimationFrame(() => {                            // the lens travels from where it was on the last screen
    const l = $(".lens", view), g = l && $(".glass", l); if (!g) return; const now = g.getBoundingClientRect(), base = "translate(-50%,-50%)"; if (was?.width && now.width) move(l, [{ transform: `translate(${was.x + was.width / 2 - now.x - now.width / 2}px,${was.y + was.height / 2 - now.y - now.height / 2}px) ${base} scale(${was.width / now.width})` }, { transform: base }], { duration: 650 }); else move(l, [{ transform: base + " scale(.7)", opacity: 0 }, { transform: base, opacity: 1 }], { duration: 750 });
  });
}
const cap = (t) => { const c = $("#cap"); if (c) c.innerHTML = t ? `<b>${esc(t)}</b>` : ""; };
const loadImg = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });

// ------------------------------------------------------------------ home
const SAMPLES = { dark: ["Dark patch", 2], pink: ["Pink bump", 3], mole: ["Purple mole", 3] };
async function home() {
  if (lock.shut) target = null; fresh(); const now = ++visit, all = target ? [] : (await store.all("spots")).sort((a, b) => left(a) - left(b)).slice(0, 2); if (now !== visit) return;
  screen(`${LENS}<p class="cap" id="cap"></p>`, `<h1>${target ? `${esc(target.name)}, again` : "Look closer"}</h1><p class="muted">${target ? "Line it up with last time's photo." : "Scan a spot. Know what to do next."}</p>
    <div class="row"><button class="btn go" id="live">${camIcon}<span>Scan a spot</span></button><button class="btn" id="files">Photos</button></div>
    <p class="ready fine"><i></i><span id="ready"></span><span id="get"></span></p><div id="how"></div>
    ${target ? '<button class="link" id="stop">Check a different spot</button>' : ""}
    ${all.length ? `<section>${lock.shut ? `<button class="due" id="mine" style="--tone:transparent"><i class="pad">${PADLOCK}</i><span><strong>My spots</strong><span class="fine">${all.some((s) => left(s) <= 0) ? "Something is due another look" : "Locked"}</span></span><em></em></button>` : all.map(card).join("")}</section>` : ""}
    <div class="tries"><span class="fine">Try a sample</span>${Object.entries(SAMPLES).map(([k, v]) => `<button data-s="${k}" aria-label="Try a sample: ${v[0]}"><img src="${HERE}sample-${k}-1.jpg${VER}" alt=""></button>`).join("")}</div>
    <label class="tongue"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/></svg><select id="tongue" aria-label="Language">${Object.entries(LesNetWords.NAMES).map(([k, t]) => `<option value="${k}" lang="${k}" ${k === LesNetWords.lang ? "selected" : ""}>${t}</option>`).join("")}</select></label>${LesNetWords.lang === "en" ? "" : '<p class="fine">Translated by computer. No doctor has checked it yet. The English is the original.</p>'}`, { cls: "home" });
  $("#tongue").onchange = (e) => LesNetWords.choose(e.target.value);
  $("#live").onclick = () => { $("#eye").classList.add("open"); startScan(); }; $("#files").onclick = () => $("#pick").click(); if (target) $("#stop").onclick = () => { target = null; home(); };
  $$("[data-spot]").forEach((b) => b.onclick = () => spot(b.dataset.spot));
  $$("[data-s]").forEach((b) => b.onclick = async () => { const k = b.dataset.s; for (let i = 1; i <= SAMPLES[k][1]; i++) await addImage(await loadImg(`${HERE}sample-${k}-${i}.jpg${VER}`)); check.sample = true; analyse(); });
  if ($("#mine")) $("#mine").onclick = () => spots(); offer(); const lens = new Lens($("#eye")); lens.idle(true); let on = true; const told = (t) => { if (on && $("#ready")) $("#ready").textContent = t; };
  const ready = () => { if (on) lens.setup(1); }; leave = () => { on = false; };
  told(phone ? "Photos never leave this phone" : "Photos are checked, never kept"); engine.ready ? ready() : engine.load().then(ready, () => {});   // wakes the checker while the visitor lines up a photo
  try {
    const img = await loadImg(HERE + "sample-dark-1.jpg" + VER), px = pixels(img, 0, 0, img.width, img.height, S), photo = toCanvas(px, S); if (!on) return; lens.show(photo); cap("Sample melanoma");
    await wait(calm ? 0 : 900); if (!on) return; if (lens.turn(pixels(photo, 0, 0, S, S, 128), photo)) cap("Drag to turn it");
  } catch (_) {}
}

// ------------------------------------------------------------------ live scanner
const C = window.LesNetCamera;
async function startScan() {
  engine.load().catch(() => {});
  if (!C || !navigator.mediaDevices?.getUserMedia) { $("#eye")?.classList.remove("open"); return $("#shoot").click(); }
  const eye = new C.Eye($("#cam"));
  try { if (!(await eye.open())) return; } catch (_) { eye.close(); return noCamera(); }
  leave?.(); leave = null; scanner(eye);
}
async function noCamera() {
  screen(LENS, `<h1>Use your camera app</h1><p class="muted">Live scanning isn't available here.</p><ul class="facts" style="margin-top:14px"><li><strong>15 cm</strong>away, about a hand's width</li><li><strong>Bright</strong>daylight or a good lamp</li><li><strong>2 or 3</strong>photos, slightly different angles</li></ul>`,
  { flow: true, acts: `<button class="btn go" id="n1">${camIcon}Take a photo</button><button class="btn" id="n2">Photos</button>` });
  $("#n1").onclick = () => $("#shoot").click(); $("#n2").onclick = () => $("#pick").click(); const lens = new Lens($("#eye")); lens.idle(true); const i = await loadImg(HERE + "sample-pink-1.jpg" + VER).catch(() => null), m = i && Math.min(i.width, i.height); if (i) lens.show(toCanvas(pixels(i, (i.width - m) / 2, (i.height - m) / 2, m, m, S), S));
}
// Spoken coaching, for spots you can't see while you hold the phone. Uses only voices stored on the device.
const voice = { on: false, last: "", at: 0, say(t) { if (!this.on || !window.speechSynthesis || (t === this.last && performance.now() - this.at < 6000) || performance.now() - this.at < 1500) return; const v = speechSynthesis.getVoices().filter((q) => q.localService), tongue = LesNetWords.lang, pick = v.find((q) => q.lang.startsWith(tongue)) || (tongue === "en" && v[0]); if (!pick) return; this.last = t; this.at = performance.now(); speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(tr(t)); u.voice = pick; u.lang = pick.lang; u.rate = 1.05; speechSynthesis.speak(u); } };
try { voice.on = localStorage.getItem("lesnet-voice") === "1"; } catch (_) {}
async function scanner(eye) {
  const box = $("#scan"), v = $("#cam"), hud = $("#hud"), x = hud.getContext("2d"), say = $("#say"), done = $("#scan-done"), lamp = $("#lamp"), which = $("#which"), flip = $("#flip"), talk = $("#voice"), memory = new C.Memory();
  box.hidden = false; document.body.style.overflow = "hidden";
  const ghost = target ? await loadImg(target.checks.at(-1).img).catch(() => null) : null, born = performance.now(), clamp = (n, a, b) => Math.max(a, Math.min(b, n));
  let alive = true, busy = false, turning = false, focusing = false, good = 0, off = 0, prev = null, kind = null, looking = false, lastLook = 0, rest = performance.now() + 500, m = [0, 0, 0], shown = [0, 0, 0], flash = 0, sweep = null, arrow = null, lock = null, held = 0, screens = 0, ring = 0, ice = null;
  let soft = 0, again = 0, tries = 0, top = 0, sure = 0, refused = 0, big = false, said = 0, least = 0.16, nearer = 0, hands = 0, sized = 0, gone = 0, touch = null, lightOn = false, dim = 0;

  // ---- what the lens looks at. The app zooms and centres by itself, so the phone can stay far enough away to focus:
  // most can't focus nearer than 10 to 15 cm, where a mole is only a speck without zoom.
  const aim = { z: 1, x: 0.5, y: 0.5 }, goal = { z: 1, x: 0.5, y: 0.5 }, base = { x: 0.5, y: 0.5 };        // zoom, and the point of the picture shown in the middle of the lens
  const geo = () => { const w = box.clientWidth, h = box.clientHeight, r = Math.min(w * 0.36, h * 0.25), vw = v.videoWidth || 1, vh = v.videoHeight || 1, k = Math.max(w / vw, h / vh); return { w, h, r, cx: w / 2, cy: h * 0.49, vw, vh, k, side: 2 * r / (k * aim.z) }; };
  const most = (g) => Math.max(1, 2 * g.r / g.k / 280);                  // beyond this the lens would hold less detail than the model looks at
  const cover = (g, p) => { p.z = clamp(p.z, 1, most(g)); const w = g.k * p.z * g.vw, h = g.k * p.z * g.vh; p.x = clamp(p.x, g.cx / w, 1 - (g.w - g.cx) / w); p.y = clamp(p.y, g.cy / h, 1 - (g.h - g.cy) / h); };      // the picture always fills the screen
  const first = (g) => clamp(2 / eye.zoom, 1, most(g));
  const start = (now) => { const g = geo(); goal.z = first(g); goal.x = 0.5; goal.y = 0.5 + (g.cy - g.h / 2) / (g.k * g.vh); cover(g, goal); Object.assign(base, { x: goal.x, y: goal.y }); if (now) Object.assign(aim, goal); };
  const follow = (g, dx, dy) => { const far = g.r / (g.k * first(g)); goal.x = clamp(aim.x + dx * g.side / g.vw, base.x - far / g.vw, base.x + far / g.vw); goal.y = clamp(aim.y + dy * g.side / g.vh, base.y - far / g.vh, base.y + far / g.vh); cover(g, goal); };      // only what the person pointed at, not the next mark along
  const mirror = () => eye.facing === "front";
  const place = (g) => {                                                  // laid out whole: trimmed to the screen, the picture would show its cut edge when moved
    const z = aim.z, W = `${g.vw * g.k}px`, H = `${g.vh * g.k}px`, X = g.cx - z * aim.x * g.vw * g.k, Y = g.cy - z * aim.y * g.vh * g.k; if (v.style.width !== W || v.style.height !== H) { v.style.width = W; v.style.height = H; }
    v.style.transform = mirror() ? `translate(${g.w - X}px,${Y}px) scale(${-z},${z})` : `translate(${X}px,${Y}px) scale(${z})`;
  };
  const travelling = (g) => Math.abs(goal.z / aim.z - 1) > 0.03 || Math.hypot((goal.x - aim.x) * g.vw, (goal.y - aim.y) * g.vh) > g.side * 0.03;
  const grab = (n, side = 0) => {                                         // side: at least this many of the camera's own pixels across
    const g = geo(), d = clamp(side, g.side, Math.min(g.vw, g.vh)), a = [clamp(aim.x * g.vw - d / 2, 0, g.vw - d), clamp(aim.y * g.vh - d / 2, 0, g.vh - d), d, d, n]; let f = null;
    try { f = new VideoFrame(v); return { px: pixels(f, ...a), side: d }; } catch (_) { return { px: pixels(v, ...a), side: d }; } finally { f?.close(); }      // closing each frame keeps camera memory flat
  };
  function read() {                                                       // one frame into memory
    const now = performance.now(), { px, side } = grab(S), f = { ...C.study(px, S), px, side, t: now, way: lightOn ? "light" : "plain", still: 1 };
    if (prev) { let d = 0; for (let i = 0; i < f.dim.length; i += 5) d += Math.abs(f.dim[i] - prev[i]); f.still = clamp(1.5 - d / (f.dim.length / 5) / Math.max(16, 0.8 * f.spread), 0, 1); } prev = f.dim; return memory.add(f);
  }

  const tell = (a, b = "") => { const h = `<span>${esc(a)}</span>` + (b ? `<small>${esc(b)}</small>` : ""); if (say.dataset.h !== h) { say.dataset.h = h; say.innerHTML = h; } voice.say(a); };
  const away = () => `Hold it ${Math.max(mirror() ? 30 : 10, C.reach(eye.caps))} cm away`;

  // ---- light: automatic, always on, or off. The front of a phone has no lamp, so there the screen turns white.
  const MODES = ["auto", "on", "off"]; let mode = "auto"; try { mode = MODES.find((q) => q === localStorage.getItem("lesnet-light")) || "auto"; } catch (_) {}
  const canLight = () => eye.hasLight || mirror();
  async function light(on) { lightOn = on; if (eye.hasLight) return eye.light(on); const glow = on && mirror(); if (box.classList.contains("glow") !== glow) { box.classList.toggle("glow", glow); window.lesnetBright?.(glow); } }
  lamp.onclick = () => { mode = MODES[(MODES.indexOf(mode) + 1) % 3]; try { localStorage.setItem("lesnet-light", mode); } catch (_) {} dim = 0; buttons(); memory.clear(); light(mode === "on"); };
  function buttons() {
    lamp.hidden = !canLight(); $("span", lamp).textContent = { auto: "Auto", on: "On", off: "Off" }[mode]; lamp.setAttribute("aria-label", "Light: " + mode); lamp.setAttribute("aria-pressed", mode === "on");
    which.hidden = eye.list.length < 2; $("span", which).textContent = eye.which || 1; which.setAttribute("aria-label", `Change lens. Now lens ${eye.which} of ${eye.list.length}`);
    flip.setAttribute("aria-label", mirror() ? "Use the back camera" : "Use the front camera");
  }
  talk.hidden = !window.speechSynthesis; const vo = () => talk.setAttribute("aria-pressed", voice.on); vo(); talk.onclick = () => { voice.on = !voice.on; voice.last = ""; voice.at = -1e4; try { localStorage.setItem("lesnet-voice", voice.on ? "1" : "0"); } catch (_) {} vo(); voice.on ? voice.say("I'll guide you. " + say.innerText.split("\n")[0]) : speechSynthesis.cancel(); };

  // ---- changing camera
  function begin() { goal.set = 0; memory.clear(); prev = lock = arrow = null; good = off = top = soft = tries = sure = 0; kind = null; rest = performance.now() + 400; start(true); buttons(); if (mode === "on") light(true); eye.track.onended = () => { if (alive && !turning) change(eye.facing); }; }
  async function change(facing, id = null) {
    if (turning) return; turning = true; freeze(); await light(false);
    try { await eye.open(facing, id); } catch (_) { try { await eye.open("back"); } catch (_) { if (alive) { stop(); noCamera(); } return; } } finally { turning = false; }
    if (!alive) return eye.close(); begin(); thaw();
  }
  // The last picture stays up while cameras change, so the screen never goes black.
  function freeze() { if (ice || !v.videoWidth) return; ice = canvas(2); ice.width = v.videoWidth; ice.height = v.videoHeight; ice.getContext("2d").drawImage(v, 0, 0); ice.style.cssText = v.style.cssText + ";inset:auto;left:0;top:0;transform-origin:0 0"; v.after(ice); }
  function thaw() { const i = ice; ice = null; if (i) (move(i, [{ opacity: 1 }, { opacity: 0 }], { duration: 260 })?.finished || Promise.resolve()).finally(() => i.remove()); }
  flip.onclick = () => { change(mirror() ? "back" : "front"); };
  which.onclick = async () => { await change(eye.facing, eye.next()); eye.settled(); };      // the person's own choice stands
  Promise.all([eye.names("back"), eye.names("front")]).then(([a, b]) => { flip.hidden = !a.length || !b.length; });
  const back = () => { if (document.visibilityState !== "visible" || !alive) return; if (eye.track?.readyState === "live") v.play().catch(() => {}); else change(eye.facing); }; document.addEventListener("visibilitychange", back);

  const stop = () => { alive = false; ice?.remove(); ice = null; light(false); eye.close(); box.hidden = true; box.classList.remove("glow"); v.removeAttribute("style"); document.body.style.overflow = ""; document.removeEventListener("visibilitychange", back); window.speechSynthesis?.cancel(); };
  $("#scan-x").onclick = () => { stop(); check.shots.length ? review() : home(); };
  done.hidden = true; done.onclick = () => { stop(); analyse(); };
  $("#snap").onclick = () => take(true);

  // ---- focus. The phone follows the spot by itself, and nothing here gets in its way while that works. Only after nearly two seconds of
  // blur is it asked to focus again, then the lens is stepped through close range. A lens left at one distance is let go as soon as it blurs.
  const seek = async (f) => { if (focusing || turning) return; focusing = true; tell("Focusing", "Keep it there"); await f().catch(() => {}); focusing = false; soft = 0; again = performance.now() + 1500; };
  const refocus = () => seek(() => eye.refocus(async () => alive ? C.keen(read()) : 0));
  async function help() {
    tries++; if (tries > 2 && !eye.compared) return compare(); if (tries === 2 && eye.canSweep) return refocus(); if (eye.canFocus) return seek(() => eye.nudge()); again = performance.now() + 1500;
  }
  // ---- which camera. The app never changes it during a scan, but for this: when the main one can't get a spot sharp, every back camera is
  // tried on that spot, once, and the best is kept from then on. The picture is frozen meanwhile.
  async function judge() {                                                // how sharp this camera gets with the spot at its usual size in the lens
    if (eye.caps.focusDistance?.min > 0.3) return 0;                      // a telephoto: it can't focus this close
    const t = performance.now(), long = eye.canFocus ? 1600 : 800; let best = 0, clean = 0; prev = null; memory.clear(); start(true);
    while (alive && performance.now() - t < long) {
      if (v.videoWidth) { const g = geo(), f = read(), p = findSpot(f.small, 128), size = p ? 2 * Math.sqrt(p.area / Math.PI) : 0; if (p) { const z = aim.z; if (size < 0.3 || size > 0.62) { goal.z = aim.z * 0.44 / size; follow(g, p.x, p.y); Object.assign(aim, goal); } if (Math.abs(aim.z / z - 1) < 0.03) { best = Math.max(best, C.keen(f) * Math.min(1, size / 0.3)); clean = C.crisp(f) >= 1 ? clean + 1 : 0; if (clean > 3) break; } } }
      await wait(70);
    } return best;
  }
  async function compare() {
    if (turning) return; turning = true; freeze(); tell("Choosing your best camera", "Just this once. Keep it there"); const main = eye.id, own = top, lamp = lightOn; let pick = main, best = own * 1.25;      // the main one has just had its chance, and stays unless another is clearly better
    for (const { deviceId: d } of eye.list.filter((q) => q.deviceId !== main).slice(0, 3)) { try { await eye.open("back", d); if (!alive) return eye.close(); if (lamp) await eye.light(true); const n = await judge(); if (n > best) { best = n; pick = d; } } catch (_) {} if (!alive) return eye.close(); }
    turning = false; if (pick !== eye.id || !eye.track) await change("back", pick); else { begin(); thaw(); } if (alive) eye.settled(); again = performance.now() + 3000;
  }
  const pts = new Map(); let gap = 0, pinched = false; const span = () => { const [a, b] = [...pts.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
  hud.onpointerdown = (e) => { pts.set(e.pointerId, [e.clientX, e.clientY]); hud.setPointerCapture?.(e.pointerId); pinched = pts.size > 1; if (pinched) gap = span(); };
  hud.onpointermove = (e) => { if (!pts.has(e.pointerId)) return; pts.set(e.pointerId, [e.clientX, e.clientY]); if (pts.size !== 2) return; const n = span(); goal.z *= n / (gap || n); gap = n; cover(geo(), goal); aim.z = goal.z; hands = performance.now() + 8000; memory.clear(); };
  hud.onpointercancel = (e) => { pts.delete(e.pointerId); };
  hud.onpointerup = (e) => {
    const p = pts.get(e.pointerId); pts.delete(e.pointerId); if (!p || pinched || busy) { if (!pts.size) pinched = false; return; }
    const g = geo(), X = mirror() ? g.w - p[0] : p[0]; goal.x = aim.x + (X - g.cx) / (g.k * aim.z * g.vw); goal.y = aim.y + (p[1] - g.cy) / (g.k * aim.z * g.vh); cover(g, goal); Object.assign(base, { x: goal.x, y: goal.y });
    touch = { x: p[0], y: p[1], t: performance.now() }; hands = performance.now() + 900; memory.clear(); top = 0; if (eye.canFocus) seek(() => eye.nudge()); else { tell("Moved to that spot", "Blurred? Move back a little"); rest = performance.now() + 1500; }
  };

  // ---- the photo. It is already in memory when the button is pressed: the sharpest of the last second.
  const photo = (f) => { const t = toCanvas(f.px, S), c = canvas(M), k = c.getContext("2d"); k.imageSmoothingQuality = "high"; k.drawImage(t, 0, 0, M, M); return { frames: memory.like(f).map((q) => q.px), side: Math.round(f.side), px: k.getImageData(0, 0, M, M).data, photo: t, way: f.way }; };
  async function take(pressed) {
    if (busy || turning || !v.videoWidth) return; busy = true; let now = performance.now(); read(); let f = memory.best(now + 50);
    if (!pressed && C.crisp(f) < 1) { busy = false; return; }
    if (C.crisp(f) < 0.8) {                                               // pressed while blurred: the phone gets a moment to focus
      tell("Focusing", "Keep it there"); if (eye.parked) eye.relax(); const t = now; while (alive && performance.now() - t < 900 && C.crisp(read()) < 1) await wait(40); if (!alive) return;
      now = performance.now(); f = memory.best(now + 50); if (C.crisp(f) < 0.5 && now - refused > 8000) { refused = now; rest = now + 2000; busy = false; navigator.vibrate?.([20, 60, 20]); return tell("Too blurred", "Move back a little, then tap again"); }      // a second press is taken at its word
    }
    flash = performance.now(); const n = check.shots.length + 1; navigator.vibrate?.(30);
    tell(n < 3 ? "Got it" : "That's all I need", n < 3 ? "Check it now, or tap for another angle" : "");
    await new Promise(requestAnimationFrame); if (!alive) return;            // the answer to the press comes first, the work after
    const shot = { ...photo(f), wide: grab(S, 620) }; check.shots.push(shot); if (C.crisp(f) >= 1) eye.remember();
    done.hidden = false; done.textContent = "Check"; done.setAttribute("aria-label", `Check ${n} ${n === 1 ? "scan" : "scans"}`);
    await more(shot, f); if (!alive) return; if (n >= 3) { await wait(250); if (!alive) return; stop(); return analyse(); }
    memory.clear(); prev = null; rest = performance.now() + 1500; good = 0; busy = false;
  }
  // Straight after, the same spot with the light on, and once darker if it was glary. Whichever is clearest is used.
  async function more(shot, plain) {
    const tryWith = async (set, unset, way) => {
      const t = performance.now(), before = memory.all.at(-1)?.mean ?? plain.mean; memory.clear(); prev = null; await set(); let since = 0;
      while (alive && performance.now() - t < 650) { const f = { ...read(), way }; memory.all[memory.all.length - 1] = f; if (!since && Math.abs(f.mean - before) > 6) since = performance.now(); if (!since || performance.now() - since < 120) memory.all.pop(); else if (memory.all.length > 2) break; sweep = Math.min(1, (performance.now() - t) / 500); await wait(25); }
      const f = memory.best(performance.now()), made = f && photo(f); await unset(); return f && { ...f, made };
    };
    const lightened = mode === "auto" && canLight() && !lightOn ? await tryWith(() => light(true), () => light(false), "light") : null;
    const dimmed = alive && eye.canDim && plain.hot > 0.03 ? await tryWith(() => eye.dim(true), () => eye.dim(false), "plain") : null;
    sweep = null; const best = C.choose(plain, lightened, dimmed); if (best.made && alive) Object.assign(shot, best.made);
  }

  async function coach() {
    const now = performance.now(), g = geo(), f = read(), spot = findSpot(f.small, 128), size = spot ? 2 * Math.sqrt(spot.area / Math.PI) : 0, moving = travelling(g); top = Math.max(top * 0.997, f.still > 0.5 ? C.keen(f) : 0);
    const bright = f.mean < 60 ? f.mean / 90 : f.hot > 0.05 ? 0.5 : 1, focus = Math.min(1, 0.8 * Math.min(C.crisp(f), C.keen(f) / (0.8 * top || 1))); m = [bright, focus, f.still]; arrow = null; if (spot) big = size > 0.6;
    if (f.mean < 50 && mode === "auto" && canLight() && !lightOn && ++dim > 4) { light(true); memory.clear(); rest = now + 400; }
    const vague = f.clear < C.BLURRED, real = spot && !vague && spot.area > 0.004 && kind !== "object" && kind !== "screen" && kind !== "bare";
    if (real) { held = now; const at = { tx: aim.x * g.vw + spot.x * g.side, ty: aim.y * g.vh + spot.y * g.side, te: spot.edge.map((r) => r * g.side) }; lock = lock ? Object.assign(lock, at) : { x: at.tx, y: at.ty, e: at.te.map((r) => r * 1.9), ...at, a: 0 }; } else if (now - held > 450) lock = null;      // in the picture's own pixels, so the outline stays on the spot while the view moves
    if (engine.ready && !looking && spot && !vague && !moving && now - lastLook > (good > 1 && now - sure > 2500 ? 700 : kind === "spot" ? 8000 : 3500)) { looking = true; const wide = grab(S, 620); engine.call("analyse", pixels(toCanvas(f.px, S), 0, 0, S, S, M), M, wide.px, wide.side).then((r) => { screens = r.kind === "screen" ? screens + 1 : 0; if (r.kind !== "screen" || screens > 1) kind = r.kind; sure = r.kind === "spot" ? now : 0; }).catch(() => {}).finally(() => { looking = false; lastLook = performance.now(); }); }
    if (real && now > hands && !moving) {                                 // bring the spot to the middle, at about half the lens
      const far = Math.hypot(spot.x, spot.y), wrong = size < 0.3 || size > 0.62; sized = wrong || far > 0.08 ? sized + 1 : 0; gone = now;
      if (sized > 1) { const was = { ...goal }; if (wrong) goal.z = aim.z * 0.44 / size; follow(g, spot.x, spot.y); sized = 0; if (Math.abs(goal.z / was.z - 1) > 0.05 || Math.hypot((goal.x - was.x) * g.vw, (goal.y - was.y) * g.vh) > g.side * 0.05) { memory.clear(); prev = null; top = 0; } }
    } else if (!spot && now > hands && now - gone > 2500 && gone) { gone = 0; start(false); }
    if (focus >= 0.8) soft = tries = 0;
    else if (f.still > 0.5 && bright > 0.6 && !moving) { soft ||= now; if (eye.parked ? now - soft > 400 : now - soft > 1800 && now > again) { if (eye.parked) { soft = 0; again = now + 1200; await eye.relax(); } else if (spot || tries < 2) help(); } } else soft = 0;
    const refocusing = tries < 2 ? ["Focusing", "Keep it there"] : ["Move back a little", `${away()}. I'll zoom in`];
    if (now < rest || focusing || turning) return; let msg = null; const ax = spot ? spot.x * (mirror() ? -1 : 1) : 0;
    if (kind === "screen") msg = ["That looks like a screen", "Point at real skin"];
    else if (kind === "object") msg = ["I can't see skin yet", "Point the lens at the spot"];
    else if (bright < 0.75) msg = f.hot > 0.05 ? ["Too much glare", "Tilt a little"] : ["Too dark", canLight() && mode === "off" ? "Turn the light on" : "Find a brighter spot"];
    else if (spot && vague) msg = refocusing;
    else if (!spot && big && kind === "spot") msg = ["Move back a little", "I need to see its edges"];
    else if (!spot || kind === "bare") msg = ["Put one spot in the lens", away()];
    else if (moving) return;
    else if (size < least) { nearer ||= now; if (now - nearer > 2500 || (f.clear < C.SHARP * 0.8 && now - nearer > 600)) least = 0.07; msg = ["Move a little closer"]; }      // a tiny spot: as close as this lens can go will do
    else if (spot.area > 0.62) msg = ["Move back a little", "I need to see its edges"];
    else if (Math.hypot(spot.x, spot.y) > 0.2) { arrow = Math.atan2(spot.y, ax); msg = [`Move ${Math.abs(ax) > Math.abs(spot.y) ? (ax > 0 ? "right" : "left") : spot.y > 0 ? "down" : "up"} a little`, "Bring it to the middle"]; }
    else if (focus < 0.8) { if (soft && now - soft < 900) return void (good = Math.max(0, good - 1)); msg = refocusing; }      // a moment's blur isn't worth a word
    else if (f.still < 0.6) msg = ["Hold still"];
    if (msg) { good = Math.max(0, good - 1); if (++off > 3) { good = 0; if (!spot) sure = 0; if (now - said > 700) { if (say.firstChild?.textContent !== msg[0]) said = now; tell(...msg); } } }
    else {      // the first photo is taken for the person, and only of a sharp, steady skin spot. After that they press
      off = 0; good++; const skin = now - sure < 6000; if (check.shots.length) return good > 3 && tell("Ready", "Tap for another angle"); if (good > 5 && skin) return take(); tell(...(good > 25 && !skin ? ["It looks sharp", "Tap to take it"] : ["Locked on. Hold it there"]));
    }
  }
  const R = rays(1.16, 0.13, 0.1);
  function draw() {
    if (!alive) return; const d = Math.min(2, devicePixelRatio || 1), now = performance.now(); for (const k of ["z", "x", "y"]) aim[k] = calm || Math.abs(goal[k] - aim[k]) < 1e-4 ? goal[k] : aim[k] + (goal[k] - aim[k]) * 0.16;
    const g = geo(); if (v.videoWidth) cover(g, aim); const glow = box.classList.contains("glow"), ink = glow ? "8,36,63" : "255,255,255", mx = mirror() ? -1 : 1; if (v.videoWidth) place(g); if (hud.width !== (g.w * d | 0) || hud.height !== (g.h * d | 0)) { hud.width = g.w * d; hud.height = g.h * d; }
    const open = calm ? 1 : 1 - (1 - Math.min(1, (now - born) / 650)) ** 4, r = g.r * (2.3 - 1.3 * open), at = (p) => [g.cx + p[0], g.cy + p[1]];      // the lens closes in as the camera opens
    x.setTransform(d, 0, 0, d, 0, 0); x.clearRect(0, 0, g.w, g.h); x.fillStyle = glow ? "#fff" : "rgba(3,16,32,.74)"; x.beginPath(); x.rect(0, 0, g.w, g.h); x.moveTo(g.cx + r, g.cy); x.arc(g.cx, g.cy, r, 0, Math.PI * 2, true); x.fill();
    if (ghost && !busy) { x.save(); x.globalAlpha = 0.34; x.beginPath(); x.arc(g.cx, g.cy, g.r, 0, 7); x.clip(); x.translate(g.cx, g.cy); x.scale(mx, 1); x.drawImage(ghost, -g.r, -g.r, g.r * 2, g.r * 2); x.restore(); }
    const rise = x.createLinearGradient(g.cx - r * 0.3, g.cy - r, g.cx + r * 0.3, g.cy + r); rise.addColorStop(0, "#ffc800"); rise.addColorStop(0.5, "#ff8f3f"); rise.addColorStop(1, "#ff5f4c");
    x.strokeStyle = x.fillStyle = rise; x.lineWidth = 4; ring += ((busy || good ? 1 : 0) - ring) * 0.12; for (const [c, al] of [[`rgb(${ink})`, 1 - ring], [rise, ring]]) { if (al < 0.02) continue; x.globalAlpha = al; x.strokeStyle = c; x.beginPath(); x.arc(g.cx, g.cy, r + 3, 0, 7); x.stroke(); } x.globalAlpha = 1;      // plain while looking, sunrise once locked on
    x.lineCap = "round"; x.lineWidth = r * 0.105;                         // four capsules each for light, focus and steadiness; all twelve fill while the light is on
    for (let i = 0; i < 12; i++) { const k = i / 4 | 0; if (i % 4 === 0) shown[k] += (m[k] - shown[k]) * 0.1; const on = sweep != null ? clamp(sweep * 12 - i, 0, 1) : clamp(shown[k] / 0.8 * 4 - i % 4, 0, 1), [a, b, c, e] = R[i].map((q) => q * r); x.strokeStyle = `rgba(${ink},.2)`; x.beginPath(); x.moveTo(...at([a, b])); x.lineTo(...at([c, e])); x.stroke(); if (on > 0.03) { x.strokeStyle = `rgb(${ink})`; x.beginPath(); x.moveTo(...at([a, b])); x.lineTo(...at([a + (c - a) * on, b + (e - b) * on])); x.stroke(); } }
    if (lock && !busy) { const q = lock, n = g.k * aim.z; q.a = Math.min(1, q.a + 0.06); q.x += (q.tx - q.x) * 0.16; q.y += (q.ty - q.y) * 0.16; q.e = q.e.map((e, i) => e + (q.te[i] - e) * 0.14); const path = new Path2D(loop(q.e.map((e, i) => { const a = i / q.e.length * Math.PI * 2; return [g.cx + mx * (q.x - aim.x * g.vw + Math.cos(a) * e) * n, g.cy + (q.y - aim.y * g.vh + Math.sin(a) * e) * n]; }))); x.save(); x.beginPath(); x.arc(g.cx, g.cy, g.r * 0.98, 0, 7); x.clip(); x.lineJoin = "round"; x.strokeStyle = `rgba(4,24,46,${0.4 * q.a})`; x.lineWidth = 6; x.stroke(path); x.strokeStyle = `rgba(255,255,255,${0.95 * q.a})`; x.lineWidth = 2.4; x.stroke(path); x.restore(); }
    x.font = "600 15px 'Roboto Flex', Roboto, system-ui, sans-serif"; x.textAlign = "center"; const y = Math.min(g.cy + g.r * 1.36 + 34, g.h - 128); ["Light", "Focus", "Steady"].forEach((t, i) => { const X = g.cx + (i - 1) * 94, ok = shown[i] > 0.75; x.fillStyle = `rgba(${ink},${ok ? 1 : 0.6})`; x.fillText((ok ? "✓ " : "") + tr(t), X, y); });
    if (arrow != null) { x.save(); x.translate(g.cx, g.cy); x.rotate(arrow); x.strokeStyle = "#fff"; x.lineWidth = 7; x.lineJoin = "round"; const n = g.r * (0.74 + 0.05 * Math.sin(now / 160)); x.beginPath(); x.moveTo(n, -15); x.lineTo(n + 16, 0); x.lineTo(n, 15); x.stroke(); x.restore(); }
    if (touch) { const t = (now - touch.t) / 700; if (t >= 1) touch = null; else { x.strokeStyle = `rgba(255,200,0,${1 - t * t})`; x.lineWidth = 3; x.beginPath(); x.arc(touch.x, touch.y, 40 - 12 * (1 - (1 - Math.min(1, t * 2.5)) ** 3), 0, 7); x.stroke(); } }
    const f = (now - flash) / 350; if (flash && f < 1) { x.fillStyle = `rgba(255,255,255,${0.7 * (1 - f)})`; x.beginPath(); x.arc(g.cx, g.cy, g.r, 0, 7); x.fill(); }
    requestAnimationFrame(draw);
  }
  begin(); tell("Put one spot in the lens", ghost ? "Line it up with last time" : away()); draw();
  while (alive) { const t = performance.now(); if (v.videoWidth && !busy && !turning && !focusing) { if (!goal.set) { goal.set = 1; start(true); } await coach(); } await wait(clamp(100 - (performance.now() - t), 30, 100)); }
}

// ------------------------------------------------------------------ photos from files: centre and zoom, with the spot found for you
async function addFiles(files) {
  engine.load().catch(() => {}); let bad = 0;
  for (const f of [...files].slice(0, 4 - check.shots.length)) { try { await addImage(await createImageBitmap(f, { imageOrientation: "from-image" })); } catch (_) { try { const u = URL.createObjectURL(f), i = await loadImg(u); await addImage(i); URL.revokeObjectURL(u); } catch (_) { bad++; } } }
  if (!check.shots.length) return refuse("unreadable"); review(check.shots.length - 1, bad);
}
async function addImage(img) {
  const k = Math.min(1, 1280 / Math.max(img.width, img.height)), c = canvas(Math.max(1, Math.round(img.width * k)), Math.max(1, Math.round(img.height * k))), x = c.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(img, 0, 0, c.width, c.height); img.close?.();
  const m = Math.min(c.width, c.height), s = { src: c, cx: c.width / 2, cy: c.height / 2, side: m };
  const f = findSpot(pixels(c, s.cx - m / 2, s.cy - m / 2, m, m, 128), 128);
  if (f && !f.many && f.area < 0.06) { s.cx += f.x * m; s.cy += f.y * m; s.side = Math.max(m * 0.22, Math.min(m, m * Math.sqrt(f.area) * 3)); s.found = true; }
  fit(s); cut(s); check.shots.push(s);
}
const fit = (s) => { const m = Math.min(s.src.width, s.src.height); s.side = Math.max(m * 0.12, Math.min(m, s.side)); s.cx = Math.max(s.side / 2, Math.min(s.src.width - s.side / 2, s.cx)); s.cy = Math.max(s.side / 2, Math.min(s.src.height - s.side / 2, s.cy)); };
function cut(s) { const a = [s.src, s.cx - s.side / 2, s.cy - s.side / 2, s.side, s.side]; const p = pixels(...a, S); s.frames = [p]; s.px = pixels(...a, M); s.photo = toCanvas(p, S); s.r = s.d = null; }
function hint(s) {
  const f = findSpot(pixels(s.photo, 0, 0, S, S, 128), 128);
  if (dark(s.px)) return ["Quite dark", "Daylight works better."];
  if (blurry(s.px)) return ["Looks blurry", "Take it again from a little further back."];
  if (s.side < 200) return ["Not much detail", "Take it closer instead of zooming."];
  if (!f) return ["I can't pick out a spot", "Drag it to the middle."];
  if (f.area < 0.02) return ["Looks small", "Zoom in a little."];
  if (f.many) return ["More than one spot", "Zoom in on the one you want."];
  return null;
}
const dotAt = (i, label, on, cls = "") => { const a = (122 + i * 15) * Math.PI / 180; return `<button data-i="${i}" aria-label="${label}" aria-pressed="${on}" class="${cls}" style="--cx:${Math.cos(a).toFixed(3)};--sy:${Math.sin(a).toFixed(3)}"></button>`; };
function review(at = 0, bad = 0) {
  if (!check.shots.length) return home(); const s = check.shots[at], movable = !!s.src;
  screen(`${LENS}<div class="shots">${check.shots.length > 1 ? check.shots.map((_, i) => dotAt(i, `Photo ${i + 1}`, i === at)).join("") : ""}</div>${movable ? '<p class="cap" style="bottom:52px"><b>Drag to move, pinch to zoom</b></p>' : ""}`,
    `<h1>Centre the spot</h1><p class="muted">Fill about half of the lens.</p>${movable ? '<input type="range" id="zoom" min="0" max="100" aria-label="Zoom" style="margin-top:12px">' : ""}<div id="hint"></div>${bad ? `<div class="flag"><strong>${bad} file${bad > 1 ? "s" : ""} couldn't be opened</strong>JPEG and PNG work best.</div>` : ""}
    <div class="row">${check.shots.length < 4 ? '<button class="btn" id="more">Add an angle</button>' : ""}<button class="btn" id="drop">Remove</button></div>`,
    { flow: true, big: true, acts: `<button class="btn go" id="go">Check ${check.shots.length === 1 ? "this photo" : check.shots.length + " photos"}</button>` });
  const lens = new Lens($("#eye")), x = lens.x, paint = () => movable ? (x.fillRect(0, 0, 720, 720), x.drawImage(s.src, s.cx - s.side / 2, s.cy - s.side / 2, s.side, s.side, 0, 0, 720, 720)) : x.drawImage(s.photo, 0, 0, 720, 720);
  const note = () => { const h = hint(s); $("#hint").innerHTML = h ? `<div class="flag"><strong>${h[0]}</strong>${h[1]}</div>` : ""; };
  const thumbs = () => $$(".shots button").forEach((b, i) => { b.replaceChildren(small(check.shots[i].photo)); });
  const settle = () => { cut(s); note(); thumbs(); }; paint(); note(); thumbs();
  $$(".shots button").forEach((b) => b.onclick = () => review(+b.dataset.i)); $("#go").onclick = analyse; $("#drop").onclick = () => { check.shots.splice(at, 1); review(); }; if ($("#more")) $("#more").onclick = () => movable ? $("#pick").click() : startScan();
  if (!movable) return; const mm = Math.min(s.src.width, s.src.height), z = $("#zoom"), g = lens.g; g.classList.add("move"); const setZ = () => { z.value = (1 - Math.log(s.side / (mm * 0.12)) / Math.log(1 / 0.12)) * 100; }; setZ();
  z.oninput = () => { s.side = mm * 0.12 * (1 / 0.12) ** (1 - z.value / 100); fit(s); paint(); }; z.onchange = settle;
  const pts = new Map(); let gap = 0; const span = () => { const [a, b] = [...pts.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };                                // one finger moves, two fingers pinch, a wheel zooms
  g.onpointerdown = (e) => { pts.set(e.pointerId, [e.clientX, e.clientY]); g.setPointerCapture(e.pointerId); if (pts.size === 2) gap = span(); };
  g.onpointermove = (e) => { const p = pts.get(e.pointerId); if (!p) return; const k = s.side / g.clientWidth / pts.size; s.cx -= (e.clientX - p[0]) * k; s.cy -= (e.clientY - p[1]) * k; pts.set(e.pointerId, [e.clientX, e.clientY]); if (pts.size === 2) { const n = span(); s.side *= gap / n; gap = n; } fit(s); setZ(); paint(); };
  g.onpointerup = g.onpointercancel = (e) => { if (pts.delete(e.pointerId) && !pts.size) settle(); }; let rest = 0; g.onwheel = (e) => { e.preventDefault(); s.side *= e.deltaY > 0 ? 1.06 : 0.94; fit(s); setZ(); paint(); clearTimeout(rest); rest = setTimeout(() => { if (g.isConnected) settle(); }, 200); };
}
const small = (src) => { const c = canvas(108); c.getContext("2d").drawImage(src, 0, 0, 108, 108); return c; };

// ------------------------------------------------------------------ analyse while the person answers five questions
async function analyse() {
  const c = check; let ready = false;
  screen(`${LENS}<p class="cap" id="cap" aria-live="polite"><b>Looking closely</b></p>`, `<h1>Noticed anything?</h1><div class="tiles">${SIGNS.map(([k, , t, svg], i) => `<label class="tile" style="--i:${i}"><input type="checkbox" id="sign-${k}" ${c.signs.has(k) ? "checked" : ""}><svg viewBox="0 0 24 24" aria-hidden="true">${svg}</svg><span>${t}</span></label>`).join("")}</div>`, { flow: true, acts: '<button class="btn go" id="see" disabled>Looking…</button>' });
  const lens = new Lens($("#eye")), btn = $("#see"), name = () => { if (ready && btn.isConnected) btn.textContent = c.signs.size ? "See the result" : "None of these"; }; lens.busy(true);
  SIGNS.forEach(([k]) => { $("#sign-" + k).onchange = (e) => { e.target.checked ? c.signs.add(k) : c.signs.delete(k); name(); }; });
  lens.show(c.shots[0].photo); lens.trace(pixels(c.shots[0].photo, 0, 0, S, S, 128), 128); let on = true, frac = 0; const off = () => { on = false; }; leave = off;
  (async () => { while (on && !ready) { lens.progress(frac, calm ? null : (performance.now() / 1300) % 1); await wait(50); } if (on) { lens.progress(1); lens.busy(false); } })();
  const slow = setTimeout(() => { if (on && !engine.ready) cap(phone ? "Getting ready" : "Waking up, about 20 seconds"); }, 2500);
  try {
    await engine.load(); clearTimeout(slow); frac = 0.3;
    for (const [i, s] of c.shots.entries()) {
      if (on) cap(c.shots.length > 1 ? `Photo ${i + 1} of ${c.shots.length}` : "Looking closely");
      s.d ||= await engine.call("derm", s.frames, S); if (on && i) { lens.show(s.photo, true); lens.trace(pixels(s.photo, 0, 0, S, S, 128), 128); } frac = 0.3 + 0.7 * (i + 0.5) / c.shots.length;
      s.r ||= await engine.call("analyse", s.px, M, s.wide?.px || s.frames[0], s.wide?.side || s.side); frac = 0.3 + 0.7 * (i + 1) / c.shots.length;
    }
    c.done = await engine.call("combine", c.shots.map((s) => s.r), !!c.force); ready = true; if (!on) return;
    if (!c.done.valid) return refuse(c.done.why); cap("Done"); btn.disabled = false; name(); move(btn, [{ transform: "scale(.94)" }, { transform: "scale(1)" }]); btn.onclick = result;
  } catch (e) { console.warn(e); ready = true; clearTimeout(slow); if (on) { screen(LENS, `<h1>${phone ? "That one didn't finish" : navigator.onLine === false ? "You're offline" : "The checker is busy"}</h1><p class="muted">Your photo wasn't checked. ${phone ? "Close a few other apps, then try again." : navigator.onLine === false ? "Try again when you have a signal." : "Try again in a minute."}</p>`, { flow: true, acts: '<button class="btn go" id="again">Try again</button><button class="btn" id="back">Start over</button>' }); new Lens($("#eye")).show(c.shots[0].photo); $("#again").onclick = analyse; $("#back").onclick = home; } }
}
function refuse(why) {
  const [t, b] = KIND[why] || KIND.object, has = check.shots.length > 0;
  screen(LENS, `<h1>${t}</h1><p class="muted">${b}</p>${has ? '<button class="link" id="force">It is a skin spot, check it anyway</button>' : ""}`,
    { flow: true, tone: "unsure", acts: `<button class="btn go" id="again">${camIcon}Scan again</button><button class="btn" id="files">Photos</button>` });
  const lens = new Lens($("#eye")); if (has) lens.show(check.shots[0].photo); const old = check;
  $("#again").onclick = () => { fresh(); startScan(); }; $("#files").onclick = () => { fresh(); $("#pick").click(); }; if (has) $("#force").onclick = () => { old.force = true; check = old; analyse(); };
}

// ------------------------------------------------------------------ result
function judge(c) {
  const d = c.done, red = ["changed", "bleeds", "odd", "site"].filter((k) => c.signs.has(k)), fast = c.signs.has("fast");
  if (fast || d.soon || (d.flagged && red.length)) return "soon"; if (d.flagged || red.length) return "check";
  return c.force || d.used < 1 || c.shots.every((s) => blurry(s.px) || dark(s.px)) ? "unsure" : "low";     // a poor photo never earns a reassuring answer
}
const VERDICT = {
  soon: ["Get this seen soon", "Contact a doctor this week and show them this."],
  check: ["Get this checked", "Book a doctor in the next few weeks. Many harmless spots get this answer too."],
  unsure: ["Can't tell from this", "Try again in daylight, sharp and close. Worried? See a doctor."],
  low: ["Nothing stood out", "Not an all-clear. It misses about 1 in 8 melanomas. New, changing or bothering you? See a doctor."],
};
function strength(p) { return p >= 0.6 ? "A strong match. At this level it was right about 7 times in 10." : p >= 0.4 ? "A fair match. At this level it was right about 6 times in 10." : p >= 0.3 ? "A loose match. At this level it was right about half the time." : "A weak match. At this level it was right about 4 times in 10."; }
function why(c, level) {
  const d = c.done, w = []; if (d.melFlag) w.push("The melanoma check picked up features in the photo."); if (d.flagged && !d.melFlag) w.push("The photo shares features with spots that needed treatment.");
  for (const [k, t] of SIGNS) if (c.signs.has(k)) w.push({ changed: "You've seen it change.", bleeds: "It bleeds, crusts or isn't healing.", odd: "It looks different from your other spots.", fast: "It's a firm lump growing quickly, which should be seen promptly whatever the photo shows.", site: "Spots under nails or on palms and soles need a doctor's eye. This check hasn't learned from them." }[k]);
  if (!w.length) w.push(level === "unsure" ? "The photo was too unclear, or didn't look like a skin spot, so finding nothing in it means very little." : "Nothing in the photo matched the spots that needed treatment, and you reported no warning signs."); return w;
}
function result() {
  const c = check, d = c.done, level = judge(c), top = d.dx, { rule, also } = LesNetReport.sort(top, level, d), low = level === "low", benignTop = ["nevus", "seborrheic keratosis", "other harmless spot"].includes(top[0].label); let at = 0, layer = "photo";
  const notes = []; if (!d.sameSpot) notes.push(["These may be different spots", "Check one spot at a time."]); if (d.used < c.shots.length) notes.push([`${c.shots.length - d.used} photo${c.shots.length - d.used > 1 ? "s" : ""} left out`, "Didn't look like a close-up of a spot."]); if (c.force) notes.push(["Trust this less", "The photo didn't look like a skin spot."]);
  if (c.shots.some((s) => blurry(s.px))) notes.push(["Blurry photo", "A sharper one could change this."]);
  if (target && c.shots[0].r && target.checks.at(-1).id && target.checks.at(-1).by === d.model) { let s = 0; const q = target.checks.at(-1).id; for (let i = 0; i < q.length; i++) s += q[i] * c.shots[0].r.id[i]; if (s < d.same) notes.push([`Is this “${esc(target.name)}”?`, "It looks different from last time. If it has changed this much, have it seen."]); }
  if (d.melFlag && top[0].label !== "melanoma") notes.unshift(["Melanoma can't be ruled out", "Let a doctor decide, whatever the matches say."]);
  const step = { low: 0, check: 1, soon: 2 }[level], layers = LAYERS.filter((l) => l[0] !== "relief" || relief());
  screen(`${LENS}${c.shots.length > 1 ? `<div class="shots">${c.shots.map((s, i) => dotAt(i, `Photo ${i + 1}`, false, s.r.kind === "spot" || c.force ? "" : "bad")).join("")}</div>` : ""}<div class="layers" role="group" aria-label="Ways to look at it"><span class="halo"></span>${layers.map((l, i) => `<button data-l="${l[0]}" aria-pressed="false" style="--i:${i}">${l[1]}</button>`).join("")}</div><p class="cap" id="cap"></p>`,
    `<div class="verdict" style="--tone:var(--${level})"><h1>${VERDICT[level][0]}</h1><p>${VERDICT[level][1]}</p>${step == null ? "" : `<ol class="when" aria-label="How soon to act" style="--k:${step}">${["Next month", "Next few weeks", "This week"].map((t, i) => `<li ${i === step ? 'class="now" aria-current="step"' : ""}>${t}</li>`).join("")}</ol>`}</div>
    ${notes.map((n) => `<div class="flag"><strong>${n[0]}</strong>${n[1]}</div>`).join("")}
    ${[["To rule out", rule], [rule.length ? "Also looks like" : "Closest matches", also]].filter((g) => g[1].length).map(([t, list]) => `<section><h2>${t}</h2>${list.map((q) => { const v = Math.max(1, Math.round(q.p * 100)); return fold(`<span><span>${nice(q.label)}</span><span class="num" data-n="${v}">${v}%</span></span><span class="track"><b style="width:${v}%"></b></span>`, `<p>${DX[q.label][1]}</p>`); }).join("")}</section>`).join("")}
    <section>${fold('<span>Why this result<i class="plus"></i></span>', `<ul class="do">${why(c, level).map((t) => `<li>${t}</li>`).join("")}</ul>`)}${fold('<span>How sure is it?<i class="plus"></i></span>', `<p>${d.flagged && !low && benignTop ? "" : strength(top[0].p) + " "}The right answer was in the top three 9 times in 10.${low ? "" : " It is set to be cautious, and flags about 7 in 10 harmless spots too."}${!low && benignTop ? d.flagged ? " The closest match is harmless, but so it was for about half the melanomas it flagged in tests." : " The closest match is harmless, but the warning signs count for more." : ""}</p>`)}</section>
    <button class="link" id="new" style="margin-top:14px">Check another spot</button>`,
    { flow: true, big: true, tone: level, acts: `<button class="btn go" id="save">${target ? "Add to timeline" : "Track it"}</button><button class="btn" id="doc">For a doctor</button>` });
  const lens = new Lens($("#eye")), halo = $(".halo"), src = (s, l) => l === "photo" || l === "relief" ? s.photo : l === "focus" ? focusLayer(s.photo, s.r.focus) : toCanvas(s.d[l], S);
  const show = (w) => { const s = c.shots[at]; if (layer === "relief") lens.turn(pixels(s.photo, 0, 0, S, S, 128), toCanvas(s.d.view, S)); else if (layer === "photo") lens.show(s.photo, w); else lens.compare(s.photo, src(s, layer), "Compare with your photo", layer === "view" ? 0.5 : 0.08); cap(LAYERS.find((l) => l[0] === layer)[2](s.d, s)); $$("[data-l]").forEach((q) => { const me = q.dataset.l === layer; q.setAttribute("aria-pressed", me); if (me) { halo.style.setProperty("--x", q.offsetLeft + q.offsetWidth / 2 - halo.offsetWidth / 2 + "px"); if (!halo.classList.contains("on")) { halo.offsetWidth; halo.classList.add("on"); } } }); $$("[data-i]").forEach((q) => q.setAttribute("aria-pressed", +q.dataset.i === at)); };
  const thumbs = () => $$("[data-l]").forEach((q) => { const s = c.shots[at], l = q.dataset.l; let k; if (l === "relief") { const m = relief(); m.set(pixels(s.photo, 0, 0, S, S, 128), s.photo); m.draw(0.5, 0.95); k = small(m.c); } else k = small(src(s, l)); $("canvas", q)?.remove(); q.prepend(k); });
  thumbs(); $$("[data-l]").forEach((q) => q.onclick = () => { layer = q.dataset.l; show(true); }); $$("[data-i]").forEach((q) => { q.append(small(c.shots[+q.dataset.i].photo)); q.onclick = () => { at = +q.dataset.i; thumbs(); show(true); }; }); show(); setTimeout(() => { if (lens.el.isConnected && layer === "photo") { layer = "view"; show(true); } }, calm ? 0 : 900);
  $("#new").onclick = () => { target = null; home(); }; $("#save").onclick = () => target ? addCheck(target, c, level) : saveNew(c, level);
  $("#doc").onclick = (e) => report("", [{ name: target?.name || "Spot checked today", side: target?.side, pos: target?.pos, checks: [...(target?.checks || []), pack(c, level)] }], e.currentTarget);
}
// ------------------------------------------------------------------ the summary for a doctor: a page to print, save as a PDF or copy
const site = (s) => { if (!s.pos) return ""; const t = where(s.side, ...s.pos); return /hand|arm|leg|thigh|foot|neck/i.test(t) ? `${t}, ${s.side}` : t; };
// No width is given for two photos of a spot: each is zoomed to about three times the spot's width, so a spot that grew looks much the same.
const PAPER = { day, nice, esc, figure: (side, dot) => figure(side, dot), place: site, signs: SIGNS, verdict: VERDICT, get rates() { return SETS[0][0]; }, size: (s) => s.checks.length > 1 ? "Not measured. Each photo is zoomed to the spot, so growth may not show." : "" };
function report(person, list, b) {                                          // b: the button pressed. Not document.activeElement: an iPhone gives a tapped button no focus
  const box = document.createElement("div"); box.id = "report"; box.setAttribute("role", "dialog"); box.setAttribute("aria-label", "Summary for a doctor");
  box.innerHTML = `<article>${LesNetReport.page(person, list, PAPER)}</article><div class="acts"><button class="btn go" id="print">Print or save</button><button class="btn" id="words">Copy text</button><button class="btn" id="shut">Close</button></div>`;
  document.body.append(box); document.body.dataset.paper = 1; const shut = () => { box.remove(); delete document.body.dataset.paper; b.focus({ preventScroll: true }); };
  $("#shut").onclick = shut; box.onkeydown = (e) => { if (e.key === "Escape") shut(); }; $("#print").focus({ preventScroll: true });
  $("#print").onclick = async () => {                                     // the page's title becomes the file's name
    const was = document.title; await Promise.all($$("img", box).map((i) => i.decode().catch(() => {}))); document.title = `${tr("Skin spot summary")} ${new Date().toLocaleDateString("en-CA")}`;
    try { window.lesnetPrint ? await lesnetPrint(document.title) : print(); } catch (_) {} document.title = was;
  };
  $("#words").onclick = async (e) => { const t = LesNetReport.text(person, list, PAPER).split("\n").map((q) => tr(q)).join("\n"); try { await navigator.clipboard.writeText(t); e.target.textContent = "Copied"; } catch (_) { $("article", box).innerHTML = `<textarea class="field" readonly aria-label="Summary for a doctor">${esc(t)}</textarea>`; $("textarea", box).select(); } };
}

// ------------------------------------------------------------------ tracker: people, spots on a body map, dated checks
const BODY = `<g fill="#fff" stroke="#fff" opacity=".3" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="50" cy="17" rx="10.500" ry="13" stroke="none"/><path d="M50 28v10" stroke-width="9"/><path d="M37 46h26l-3 34 3 24H37l3-24z" stroke-width="11"/><path d="M33 47L21 78l-6 28M67 47l12 31 6 28" fill="none" stroke-width="9.500"/><path d="M42 108l-3 44 1 46M58 108l3 44-1 46" fill="none" stroke-width="13"/><path d="M40 199l-5 5M60 199l5 5" stroke-width="8"/></g>`;
function where(side, x, y) {
  const lr = (side === "front") === (x < 50) ? "Right" : "Left", arm = x < 29 || x > 71;
  if (y < 32) return side === "front" ? "Face" : "Back of head"; if (y < 42 && !arm) return "Neck";
  if (arm) return y > 100 ? lr + " hand" : y > 76 ? lr + " forearm" : lr + " upper arm"; if (y < 72) return side === "front" ? "Chest" : "Upper back"; if (y < 96) return side === "front" ? "Stomach" : "Lower back"; if (y < 112) return side === "front" ? "Hip" : "Buttock"; return y > 194 ? lr + " foot" : y > 152 ? lr + " lower leg" : lr + " thigh";
}
const figure = (side, dots = "", id = "") => `<svg viewBox="0 0 100 212" ${id ? `id="${id}"` : ""} role="img" aria-label="${side === "front" ? "Front" : "Back"} of the body">${BODY}${dots}<text x="50" y="${side === "front" ? -100 : -100}"></text></svg>`;
const DOT = { low: "#fff", check: "#ffe08a", soon: "#ff8c95", unsure: "#b9c8d5" };
const mark = (x, y, ink, id = "") => `<g ${id ? `data-spot="${id}" style="cursor:pointer"` : ""}><circle cx="${x}" cy="${y}" r="12" fill="transparent"/><circle class="blip" cx="${x}" cy="${y}" r="10" fill="none" stroke="${ink}" stroke-width="1.500"/><circle cx="${x}" cy="${y}" r="4.200" fill="${ink}" stroke="#0c3c6c" stroke-width="1.200"/></g>`;
const card = (s) => `<button class="due" data-spot="${s.id}" style="--tone:var(--${s.checks.at(-1).level})"><img src="${s.checks.at(-1).img}" alt=""><span><strong>${esc(s.name)}</strong><span class="fine">${due(s)}</span></span><em></em></button>`;
const named = (c, level) => { const { rule, also } = LesNetReport.sort(c.done.dx, level, c.done); return [...rule, ...also]; };       // in the order shown
const seemed = (k) => { const { rule, also } = LesNetReport.sort(k.dx, k.level); return rule.length ? `To rule out: ${rule.map((q) => nice(q.label).toLowerCase()).join(", ")}.` : `Looked most like ${nice(also[0].label).toLowerCase()}, ${Math.round(also[0].p * 100)}%.`; };
const pack = (c, level) => ({ t: Date.now(), img: c.shots[0].photo.toDataURL("image/jpeg", 0.86), derm: toCanvas(c.shots[0].d.view, S).toDataURL("image/jpeg", 0.86), level, dx: named(c, level), signs: [...c.signs], id: c.shots[0].r.id, by: c.done.model });

async function saveNew(c, level) {
  if (lock.shut) return locked(() => saveNew(c, level));
  const people = await store.all("people"); let side = "front", pos = null, pid = people[0]?.id || "new", every = 30;
  screen(`<div class="bodies" id="map" style="cursor:crosshair;bottom:88px"></div><p class="cap" id="cap"><b>Tap where it is</b></p><button class="chip flip" id="flip">Turn</button>`,
    `<h1>Track it</h1><div class="chips" id="who" role="group" aria-label="Whose spot is it?" style="margin-top:18px">${[...people, { id: "new", name: people.length ? "Someone new" : "New person" }].map((p) => `<button class="chip" data-p="${p.id}" aria-pressed="${p.id === pid}">${esc(p.name)}</button>`).join("")}</div>
    <input class="field" id="pname" placeholder="Whose is it?" autocomplete="off" aria-label="Whose spot is it?" style="margin-top:12px"><input class="field" id="sname" placeholder="Name this spot" aria-label="Name this spot" autocomplete="off" style="margin-top:12px">
    <section><h2>Look again in</h2>${seg("every", "Check again in", ["1 month", "3 months", "6 months"])}</section><p id="miss" role="alert" style="color:var(--soon);margin-top:12px"></p>`, { flow: true, tab: "spots", acts: '<button class="btn go" id="ok">Save on this device</button><button class="btn" id="back">Back</button>' });
  const name = $("#sname"), pn = $("#pname"); let typed = false; name.oninput = () => { typed = true; }; onSeg("every", (k) => { every = [30, 90, 180][k]; });
  const map = () => { $("#map").innerHTML = figure(side, pos ? mark(...pos, "#fff") : "", "fig"); const f = $("#fig"); if (pos) f.style.animation = "none"; f.onclick = (e) => { const r = f.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 100, y = (e.clientY - r.top) / r.height * 212; pos = [x, y]; const p = where(side, x, y); cap(p); if (!typed) name.value = tr(p); map(); }; };
  map(); const sync = () => { pn.hidden = pid !== "new"; $$("[data-p]").forEach((q) => q.setAttribute("aria-pressed", q.dataset.p === pid)); }; sync(); $$("[data-p]").forEach((q) => q.onclick = () => { pid = q.dataset.p; sync(); });
  $("#flip").onclick = async () => { const m = $("#map"); await move(m, [{ transform: "perspective(700px) rotateY(0)" }, { transform: "perspective(700px) rotateY(90deg)" }], { duration: 190, easing: "ease-in" })?.finished; side = side === "front" ? "back" : "front"; pos = null; cap(side === "front" ? "Front. Tap where it is" : "Back. Tap where it is"); map(); $("#fig").style.animation = "none"; move(m, [{ transform: "perspective(700px) rotateY(-90deg)" }, { transform: "perspective(700px) rotateY(0)" }], { duration: 380 }); }; $("#back").onclick = result;
  $("#ok").onclick = async () => {
    if (pid === "new" && !pn.value.trim()) { $("#miss").textContent = "Whose spot is it?"; move(pn, [0, -9, 8, -5, 3, 0].map((v) => ({ transform: `translateX(${v}px)` })), { duration: 380 }); return pn.focus(); }
    if (pid === "new") { pid = uid(); await store.put("people", { id: pid, name: pn.value.trim() }); }
    const s = { id: uid(), person: pid, name: name.value.trim() || tr("Unnamed spot"), side, pos, every, checks: [pack(c, level)] }; await store.put("spots", s); target = null; whose = pid; await remind("saved"); spot(s.id);
  };
}
async function addCheck(t, c, level) { t.checks.push(pack(c, level)); await store.put("spots", t); target = null; await remind(); spot(t.id); }
const { left, next, calendar } = window.LesNetReminders;
// Tells the phone every date; it answers whether it may remind. may: "saved" lets it ask for permission once, "pressed" lets it insist.
async function remind(may = "") {
  const all = await store.all("spots"), late = all.filter((s) => left(s) <= 0).length; try { late ? navigator.setAppBadge?.(late).catch(() => {}) : navigator.clearAppBadge?.().catch(() => {}); } catch (_) {}
  return window.lesnetRemind ? lesnetRemind(all.map((s) => +next(s)), may) : false;
}
const due = (s) => { const d = left(s); return d <= 0 ? "Due now" : d === 1 ? "Due tomorrow" : d < 45 ? `Look again in ${d} days` : `Look again in ${Math.round(d / 30)} months`; };

const told = (yes) => { if (yes && $("#bell")) { $("#told").textContent = " This phone will remind you."; $("#bell").remove(); } };
document.addEventListener("visibilitychange", async () => { if (!document.hidden) told(await remind()); });      // back in the app, perhaps from the phone's settings
const save = (f, name) => { const a = document.createElement("a"); a.href = URL.createObjectURL(f); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 6e4); };

// ------------------------------------------------------------------ the lock on My spots
const lock = new LesNetLock(window.lesnetUnlock || null), hush = () => window.lesnetPrivate?.(lock.on);
const PADLOCK = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="10.500" width="14" height="10" rx="3"/><path d="M8 10.500V7.500a4 4 0 018 0v3"/></svg>';
const codeField = (id, label) => `<input class="field" id="${id}" type="password" inputmode="numeric" autocomplete="off" maxlength="32" placeholder="${label}" aria-label="${label}" style="margin-top:12px">`;
const shake = (e) => { move(e, [0, -9, 8, -5, 3, 0].map((v) => ({ transform: `translateX(${v}px)` })), { duration: 380 }); e.focus(); };
const enter = (q, b) => { $(q).onkeydown = (e) => { if (e.key === "Enter") $(b).click(); }; };
// next: the screen that was asked for, shown once the right person is here
function locked(next) {
  const code = lock.way === "code", say = (t) => { const m = $("#msg"); if (m) m.textContent = t; }, go = async (how) => { let yes = false; try { yes = await how(); } catch (_) {} if (yes) next(); return yes; };
  screen(`<div class="bodies veil">${figure("front")}${figure("back")}</div>`, `<h1>Locked</h1><p class="muted">${code ? "Your passcode opens My spots." : "This phone's own lock opens My spots."}</p>${code ? codeField("code", "Passcode") : ""}
    <div class="row"><button class="btn go" id="open">Unlock</button>${lock.touch ? '<button class="btn" id="touch">Fingerprint or face</button>' : ""}</div><p id="msg" role="alert" style="color:var(--soon);margin-top:12px"></p>
    <div id="lost"><button class="link">Can't open it?</button></div>`, { tab: "spots" });
  if (!code) $("#open").onclick = () => go(() => lock.tryPhone());
  else { enter("#code", "#open"); $("#open").onclick = async (e) => {
    const f = $("#code"), s = lock.waiting(); if (s) return say(`Too many tries. Wait ${s < 90 ? s + " seconds" : Math.ceil(s / 60) + " minutes"}.`); if (!f.value) return shake(f);
    e.target.disabled = true; const yes = await go(() => lock.tryCode(f.value)); if (yes || !f.isConnected) return; e.target.disabled = false; f.value = ""; shake(f); say("That isn't the passcode."); }; }
  if (lock.touch) { const t = () => go(() => lock.tryTouch()); $("#touch").onclick = t; t(); } else if (!code) go(() => lock.tryPhone());      // asks at once
  $("#lost button").onclick = () => {
    $("#lost").innerHTML = '<div class="flag"><strong>There is no other way in</strong>Erasing the spots on this device also removes the lock. If you made a backup, you can restore it afterwards.</div><button class="link">Erase my spots</button>'; let sure = false;
    $("#lost button").onclick = async (e) => { if (!sure) { sure = true; e.target.textContent = "Erase every photo and date for good?"; return; } for (const t of ["spots", "people"]) await store.clear(t); lock.forget(); hush(); remind(); spots(); };
  };
}
async function setLock() {
  const r = await lock.usePhone().catch(() => false); if (r) { hush(); return spots("Locked with this phone's own lock."); } if (r === false) return;
  screen(`<div class="bodies veil">${figure("front")}${figure("back")}</div>`, `<h1>Lock My spots</h1><p class="muted">Keeps out anyone who picks up this device. Nobody can reset it, so don't forget it.</p>${codeField("one", "New passcode, 4 or more digits")}${codeField("two", "The same again")}<p id="msg" role="alert" style="color:var(--soon);margin-top:12px"></p>`, { flow: true, tab: "spots", acts: '<button class="btn go" id="ok">Lock</button><button class="btn" id="back">Back</button>' });
  $("#back").onclick = () => spots(); enter("#one", "#ok"); enter("#two", "#ok");
  $("#ok").onclick = async (e) => {
    const [a, b] = [$("#one"), $("#two")]; if (a.value.length < 4) { $("#msg").textContent = "Use 4 or more digits."; return shake(a); } if (a.value !== b.value) { $("#msg").textContent = "The two don't match."; b.value = ""; return shake(b); }
    e.target.disabled = true; await lock.useCode(a.value); hush(); spots("Locked. It opens with your passcode.");
  };
}
// Out of sight for a minute, it locks again and anything private on the screen goes.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) return lock.away(); if (!lock.back()) return; const paper = $("#report"); if (paper) $("#shut").click();
  if ($("[aria-current=page]", nav)?.dataset.go === "spots" && !check?.shots.length) spots(); else if (view.className === "home") home();
});

let whose = null;
async function spots(news = "") {
  if (lock.shut) return locked(() => spots());
  const [folk, all] = await Promise.all([store.all("people"), store.all("spots")]), people = folk.filter((p) => all.some((s) => s.person === p.id)), who = people.find((p) => p.id === whose) || people[0], mine = who ? all.filter((s) => s.person === who.id).sort((a, b) => left(a) - left(b)) : [];
  const gone = store.lost.spots.length, dot = (side) => mine.filter((s) => s.pos && s.side === side).map((s) => mark(+s.pos[0], +s.pos[1], DOT[s.checks.at(-1).level], s.id)).join("");
  const hole = gone ? `<div class="flag"><strong>${gone === 1 ? "1 saved spot can't be opened" : `${gone} saved spots can't be opened`}</strong>The photos were damaged on this device. Restore a backup if you have one, or check the spot again. <button class="link" id="gone">Remove</button></div>` : "";
  screen(`<div class="bodies">${figure("front", dot("front"))}${figure("back", dot("back"))}</div>`, who ? `<h1>My spots</h1>${store.ok ? "" : '<div class="flag"><strong>Not being kept</strong>This browser is blocking storage.</div>'}${hole}
    ${people.length > 1 ? `<div class="chips" role="group" aria-label="Whose spots" style="margin-top:14px">${people.map((p) => `<button class="chip" data-who="${p.id}" aria-pressed="${p === who}">${esc(p.name)}</button>`).join("")}</div>` : `<p class="muted">${esc(who.name)}</p>`}
    <div class="spots" style="margin-top:18px">${mine.map(card).join("")}</div>
    <div class="row"><button class="btn go" id="doc">Summary for a doctor</button></div><div class="row" style="margin-top:10px"><button class="btn" id="out">Back up</button><button class="btn" id="in">Restore</button></div><p class="fine" id="msg" role="status" style="margin-top:12px">Kept only on this device. ${phone ? "Remove the app" : "Clear your browser"} and they're gone.</p><div class="ends"><button class="link" id="lock">${lock.on ? "Turn off the lock" : "Lock My spots"}</button><button class="link" id="touch" hidden>Use a fingerprint or face too</button></div>`
    : `<h1>Watch for change</h1><p class="muted">Pin a spot to the body. Check it again next month. Slide between the two.</p>${hole}<div class="row"><button class="btn go" id="first">${camIcon}Check a spot</button><button class="btn" id="in">Restore</button></div><p class="fine" id="msg" role="status" style="margin-top:12px">Kept only on this device.</p>`, { tab: "spots" });
  $$("[data-spot]").forEach((b) => b.onclick = () => spot(b.dataset.spot)); $$("[data-who]").forEach((b) => b.onclick = () => { whose = b.dataset.who; spots(); }); if ($("#first")) $("#first").onclick = home;
  let sure = false; if (gone) $("#gone").onclick = async (e) => { if (!sure) { sure = true; e.target.textContent = "Remove for good?"; return; } for (const k of [...store.lost.spots]) await store.del("spots", k); spots(); };
  if (who) {
    $("#doc").onclick = (e) => report(who.name, mine, e.currentTarget); if (news) $("#msg").textContent = news; $("#lock").onclick = () => { if (!lock.on) return setLock(); lock.off(); hush(); spots("The lock is off."); };
    if (lock.way === "code" && !lock.touch) LesNetLock.canTouch().then((can) => { const b = $("#touch"); if (!can || !b) return; b.hidden = false; b.onclick = async () => { try { if (await lock.addTouch()) spots("Your fingerprint or face opens it too."); } catch (_) {} }; });
  }
  if ($("#out")) $("#out").onclick = async () => { const f = new Blob([JSON.stringify({ lesnet: 1, people, spots: all })], { type: "application/json" }), n = `lesnet-spots-${new Date().toLocaleDateString("en-CA")}.json`; try { if (window.lesnetSave) await window.lesnetSave(n, f); else save(f, n); $("#msg").textContent = "Backed up. It holds your photos, so keep it private."; } catch (_) { $("#msg").textContent = "The backup wasn't saved. You can try again."; } };
  $("#in").onclick = () => { const i = document.createElement("input"); i.type = "file"; i.accept = ".json,application/json"; i.onchange = async () => { try { const j = JSON.parse(await i.files[0].text()), okImg = (u) => /^data:image\/jpeg;base64,[\w+/=]+$/.test(u), okId = (v) => /^\w+$/.test(v); if (j.lesnet !== 1) throw 0; for (const p of j.people) if (okId(p.id)) await store.put("people", { id: p.id, name: String(p.name) }); for (const s of j.spots) if (okId(s.id) && okId(s.person) && s.checks.length && s.checks.every((k) => okImg(k.img) && okImg(k.derm) && VERDICT[k.level] && k.dx.every((q) => DX[q.label]))) await store.put("spots", { ...s, name: String(s.name), every: +s.every || 30, side: s.side === "back" ? "back" : "front", pos: Array.isArray(s.pos) ? s.pos.map(Number) : null }); remind(); await spots(); $("#msg").textContent = "Restored to this device."; } catch (_) { $("#msg").textContent = "That file isn't a LesNet backup."; } }; i.click(); };
}

async function spot(id) {
  if (lock.shut) return locked(() => spot(id));
  const s = (await store.all("spots")).find((q) => q.id === id); if (!s) return spots(); const n = s.checks.length, last = s.checks[n - 1], p = (await store.all("people")).find((q) => q.id === s.person); let a = 0, derm = false, on = await remind(); whose = s.person;
  screen(`${LENS}<p class="cap ${n > 1 ? "ends" : ""}" id="cap" style="bottom:102px"></p><div class="layers" style="bottom:46px"><button class="chip" id="skin">Enhanced</button></div>`,
    `<h1>${esc(s.name)}</h1><p class="muted">${esc(p?.name || "")}. ${due(s)}.<span id="told">${on ? " This phone will remind you." : ""}</span></p>${n > 1 ? '<div class="flag"><strong>Compare them by eye</strong>Each photo is zoomed to the spot, so growth may not show. Measure it with a ruler. A growing spot should be seen by a doctor.</div>' : ""}
    <div class="row"><button class="btn go" id="re">${camIcon}Check again</button>${on ? "" : '<button class="btn" id="bell">Remind me</button>'}</div>
    <section><h2>Timeline</h2>${s.checks.map((k, i) => fold(`<span><span>${day(k.t)}</span><span style="color:var(--${k.level})">${VERDICT[k.level][0]}</span></span>`, `<p>${seemed(k)}${k.signs.length ? " You noted: " + SIGNS.filter((q) => k.signs.includes(q[0])).map((q) => q[2].toLowerCase()).join(", ") + "." : ""}</p>${n > 2 && i < n - 1 ? `<button class="link" data-a="${i}">Compare with the latest</button>` : ""}`)).reverse().join("")}</section>
    <div class="ends"><button class="link" id="doc">Summary for a doctor</button><button class="link" id="del">Delete this spot</button></div>`, { tab: "spots", big: true });
  const lens = new Lens($("#eye")); let turn = 0; const draw = async () => { const t = ++turn, k = derm ? "derm" : "img", A = toCanvas(pixels(await loadImg(s.checks[a][k]), 0, 0, S, S, S), S), B = toCanvas(pixels(await loadImg(last[k]), 0, 0, S, S, S), S); if (t !== turn || !lens.el.isConnected) return; n > 1 ? lens.compare(A, B, "Slide between the two dates") : lens.show(B, true); $("#cap").innerHTML = n > 1 ? `<span>${day(s.checks[a].t)}</span><span>${day(last.t)}</span>` : `<b>${day(last.t)}</b>`; };
  draw(); $("#skin").onclick = (e) => { derm = !derm; e.target.textContent = derm ? "Photo" : "Enhanced"; draw(); }; $$("[data-a]").forEach((q) => q.onclick = () => { a = +q.dataset.a; draw(); scrollTo({ top: 0, behavior: calm ? "auto" : "smooth" }); });
  $("#doc").onclick = (e) => report(p?.name || "", [s], e.currentTarget); $("#re").onclick = () => { target = s; home(); }; let sure = false;
  if (!on) $("#bell").onclick = async () => {
    if (window.lesnetRemind) { return told(await remind("pressed")); }
    const f = new File([calendar(s, location.origin + "/", Date.now(), tr)], "lesnet-reminder.ics", { type: "text/calendar" });
    if (navigator.standalone && navigator.canShare?.({ files: [f] })) return void navigator.share({ files: [f] }).catch(() => {});      // an iPhone's home screen app can't download
    save(f, f.name); $("#told").textContent = " Open the file to put it in your calendar.";
  }; $("#del").onclick = async (e) => { if (!sure) { sure = true; e.target.textContent = `Delete ${n} check${n > 1 ? "s" : ""} for good?`; return; } await store.del("spots", s.id); remind(); spots(); };
}

// ------------------------------------------------------------------ accuracy: measured, including where it is weak
const COMPARE = [["LesNet 5.3", 22.3, 83, 76, 96, 83, 25, 1], ["PE-Core Small", 23.6, 81, 79, 97, 83, 26, 0], ["SigLIP 2 Base", 92.9, 80, 74, 98, 91, 12, 0], ["PE-Core Tiny", 6.0, 80, 74, 97, 91, 20, 0], ["EfficientNetV2-S", 20.2, 79, 71, 96, 82, 27, 0], ["LesNet 5.2", 21.6, 76, 63, 91, 68, 35, 0], ["ResNet-50", 23.5, 76, 69, 93, 75, 41, 0]];     // name, million parameters, then percentages: AUC, melanoma AUC, cancers flagged, melanomas flagged, harmless left alone; ours?
const COUNT = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"];
const SETS = [[[98, 88, 30], 9, "Shown 10 melanomas from a new clinic, it flags about 9", "3,835 photos from a team it never learned from. Yours will be closest to this."], [[98, 98, 33], 10, "On photos like its training set, nearly all of them", "1,998 photos of people it had never seen, from hospitals it learned from."]];
function about() {
  screen(`<div class="ten"><div role="img" aria-label="Ten circles showing how many melanomas are flagged">${Array.from({ length: 10 }, (_, i) => `<i style="--i:${i}"></i>`).join("")}</div><p id="ten"></p></div>`, `<h1>How good is it?</h1><div style="margin-top:18px">${seg("tabs", "Sections", ["Accuracy", "Compare", "Fooling it", "Limits"])}</div><div class="panel" id="panel"></div>`, { tab: "about", cls: "about" });
  const P = $("#panel"), stage = (k) => { $$(".ten i").forEach((e, i) => setTimeout(() => e.classList.toggle("hit", i < SETS[k][1]), 60)); $("#ten").textContent = SETS[k][2]; move($("#ten"), [{ opacity: 0, transform: "translateY(12px)" }, { opacity: 1, transform: "none" }]); };
  const put = (h) => { P.innerHTML = h; [...P.children].forEach((e, i) => e.style.setProperty("--n", i)); enliven(P); };
  const panels = [() => {
    put(`${bar("Skin cancers flagged", SETS[0][0][0])}${bar("Melanomas flagged", SETS[0][0][1])}${bar("Harmless spots left alone", SETS[0][0][2])}<div style="margin-top:16px">${seg("which", "Test photos", ["New clinic", "Familiar photos"])}</div><p class="fine" id="note" style="margin-top:12px">${SETS[0][3]}</p>`);
    onSeg("which", (k) => { stage(shown = k); $("#note").textContent = SETS[k][3]; $$(".bar", P).forEach((b, i) => { const v = SETS[k][0][i], m = $(".num", b), from = +m.dataset.n, t0 = performance.now(); m.dataset.n = v; $("b", b).style.width = v + "%"; const f = (t) => { if (+m.dataset.n !== v) return; const q = calm ? 1 : Math.max(0, Math.min(1, (t - t0) / 700)); m.textContent = Math.round(from + (v - from) * (1 - (1 - q) ** 4)) + "%"; if (q < 1) requestAnimationFrame(f); }; f(t0); }); });
  }, () => {
    const order = (k) => [...COMPARE].sort((a, b) => b[k] - a[k]);
    put(`<div>${seg("kind", "What to rank", ["Any skin cancer", "Melanoma"])}</div><div class="dim" id="race" style="margin-top:12px">${order(2).map((r) => bar(r[0], r[2], r[7], r[0])).join("")}</div><p class="fine" style="margin-top:12px">How often each model ranks a harmful spot above a harmless one, on the new clinic's photos. A coin flip gets 50%.</p><p style="margin-top:12px">LesNet 5.3 started from PE-Core Small and was then trained on skin. They're level here. On 3,835 sharper photos it pulls ahead, 77% to 72% on melanoma.</p>
      ${fold('<span>All the numbers<i class="plus"></i></span>', `<div class="scroll"><table><thead><tr>${["Model", "Million parameters", "Ranks cancers", "Ranks melanomas", "Cancers flagged", "Melanomas flagged", "Harmless left alone"].map((t) => `<th>${t}</th>`).join("")}</tr></thead><tbody>${COMPARE.map((r) => `<tr class="${r[7] ? "me" : ""}">${r.slice(0, 7).map((v, i) => i ? `<td>${v}${i > 1 ? "%" : ""}</td>` : `<th scope="row">${v}</th>`).join("")}</tr>`).join("")}</tbody></table></div><p>${COUNT[COMPARE.length]} image models on the same 1,405 small copies of photos. LesNet 5.3 was trained on skin from end to end. The others were left as released, with the same simple final step. With 77 melanomas, gaps under about 10 points could be chance. Other apps' advertised figures aren't here because they used different photos.</p>`)}`);
    onSeg("kind", (k) => { const R = $("#race"), top = new Map($$(".bar", R).map((e) => [e, e.getBoundingClientRect().top])); for (const r of order(k + 2)) { const e = $$(".bar", R).find((q) => q.dataset.k === r[0]), v = r[k + 2], m = $(".num", e); m.dataset.n = v; m.textContent = v + "%"; $("b", e).style.width = v + "%"; R.append(e); } for (const [e, y] of top) { const d = y - e.getBoundingClientRect().top; if (d) move(e, [{ transform: `translateY(${d}px)` }, { transform: "none" }], { duration: 650 }); } });   // rows slide to their new places
  }, () => put(`${bar("Bare skin refused", 98)}${bar("Everyday objects refused", 99)}${bar("Photos of a screen refused", 77)}${bar("Real spots let through", 97)}<p class="fine" style="margin-top:12px">Screen photos were simulated. Real spots are counted at the unseen hospital where it did worst. A good drawing on skin could still get past it.</p>`),
  () => put(`<ul class="facts"><li><strong>6</strong>conditions known by name. Not rashes, warts or infections.</li><li><strong>54%</strong>right name first time. 91% within the top three.</li><li><strong>387</strong>photos of the darkest two skin types, out of 62,560. Too few to vouch for.</li><li><strong>0</strong>patients in a clinical trial. Nobody has run one.</li></ul>
    ${fold('<span>Is Enhanced a real dermoscope image?<i class="plus"></i></span>', "<p>No. It removes glare, evens light and separates brown from red. A dermatoscope also sees slightly below the surface. The score uses your original photo.</p>")}${fold('<span>Where do my photos go?<i class="plus"></i></span>', phone ? "<p>Nowhere. This phone checks them itself, and the app has no permission to use the internet. Spots you track stay here too.</p>" : "<p>A small square around the spot goes to LesNet's server, is scored in about a second, and is dropped. It is never saved. No name, place or camera details go with it. Spots you track stay on this device.</p>")}${fold('<span>Credits<i class="plus"></i></span>', "<p>LesNet's own network, starting from PE-Core Small by Meta (Apache 2.0). It learned from 62,560 openly licensed photos in the ISIC Archive (CC0 and CC BY); every contributor is listed in docs/own-model.md. The sample photos are from PAD-UFES-20, Federal University of Espírito Santo (CC BY 4.0), and are among those it learned from. New clinic test photos: MILK10k, MILK study team (CC BY-NC), used only for testing. Everyday objects: Caltech 101 (CC BY 4.0).</p>")}`)];
  let shown = 0; const back = () => { if (shown) stage(shown = 0); }; onSeg("tabs", (k) => { panels[k](); back(); }); panels[0](); stage(0);
}

// ------------------------------------------------------------------ installing and working offline (only where the page asks for it)
let prompter = null;
addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); prompter = e; offer(); });
function offer() {
  const box = $("#get"); if (!box || installed || !TAG.dataset.sw) return; const ios = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  if (!prompter && !ios) return void (box.innerHTML = "");
  box.innerHTML = '<button class="link" id="add">Install</button>';
  $("#add").onclick = async () => { if (!prompter) return void ($("#how").innerHTML = '<div class="flag"><strong>Install on this phone</strong>Tap Share, then Add to Home Screen.</div>'); prompter.prompt(); await prompter.userChoice; prompter = null; box.innerHTML = ""; };
}
if (TAG.dataset.sw && "serviceWorker" in navigator) {
  const go = () => navigator.serviceWorker.register(TAG.dataset.sw).catch(() => {});
  setTimeout(go, 2500);                                                 // after the page has settled
}

// ------------------------------------------------------------------ wiring
$$("[data-go]").forEach((b) => b.onclick = () => { target = null; ({ home, spots, about })[b.dataset.go](); }); $("#quit").onclick = () => { target = null; home(); };
window.lesnetBack = () => { if ($("#report")) $("#shut").click(); else if (!$("#scan").hidden) $("#scan-x").click(); else if (document.body.dataset.flow || $("[aria-current=page]", nav)?.dataset.go !== "home") $("#quit").click(); else return false; return true; };   // the phone's back button
$("#pick").onchange = (e) => { const f = [...e.target.files]; e.target.value = ""; if (f.length) addFiles(f); }; $("#shoot").onchange = (e) => { const f = [...e.target.files]; e.target.value = ""; if (f.length) addFiles(f); };
addEventListener("dragover", (e) => e.preventDefault()); addEventListener("drop", (e) => { e.preventDefault(); const f = [...(e.dataTransfer?.files || [])]; if (f.length) { if (check.done) fresh(); addFiles(f); } });
LesNetWords.ready.then(() => { home(); remind(); hush(); });
}
