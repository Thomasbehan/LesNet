// LesNet camera. It picks the lens, keeps the spot sharp, and remembers the last second so that a tap never waits.
//
//   lenses()   the phone's cameras on one side, the main one first
//   study()    how sharp, bright, glary and grainy one frame is
//   Memory     the last second of frames, and the best of them
//   Eye        an open camera: lens, focus, light and zoom, as far as this phone allows each
//
// Every phone allows something different, so nothing here is assumed. What a camera can't do is skipped, never an error.
(function (g) {
  "use strict";
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  // ---------------------------------------------------------------- which camera
  // Chrome on Android lists back cameras from the highest number down and opens the first, which on many phones is a
  // wide lens that can't focus. The main camera is the lowest number. Safari puts the best one first by itself.
  const ODD = /ultra|tele|macro|depth|infrared|desk|virtual/i;
  const about = (d) => { try { return d.getCapabilities?.() || {}; } catch (_) { return {}; } };
  function side(d) {
    const f = about(d).facingMode?.[0]; if (f) return f === "user" ? "front" : f === "environment" ? "back" : "";
    return /front|user|face ?time|selfie/i.test(d.label) ? "front" : /back|rear|environment/i.test(d.label) ? "back" : "";
  }
  const number = (d) => { const m = /(\d+)\D*facing/i.exec(d.label || ""); return m ? +m[1] : null; };
  function lenses(devices, facing) {
    const all = devices.filter((d) => d.kind === "videoinput"), known = all.some(side), mine = known ? all.filter((d) => side(d) === facing) : facing === "back" ? all : [];      // a computer's webcams face no particular way
    if (!mine.length || mine.some((d) => number(d) === null)) return mine.filter((d) => !/desk|infrared|depth/i.test(d.label));
    return mine.filter((d) => !/infrared|depth/i.test(d.label)).sort((a, b) => ODD.test(a.label) - ODD.test(b.label) || number(a) - number(b));
  }
  const focuses = (c) => Array.isArray(c.focusMode) && c.focusMode.length ? c.focusMode.some((m) => m === "continuous" || m === "single-shot") : null;     // null: this browser doesn't say

  // How far to hold it, in centimetres: a little beyond the nearest point this lens can focus on.
  function reach(c) {
    const near = c.focusDistance?.min; if (!(near > 0)) return 15;
    return Math.max(10, Math.min(30, Math.ceil(near * 130 / 5) * 5));
  }

  // ---------------------------------------------------------------- how good a frame is
  const half = (v, w) => { const h = w >> 1, o = new Float32Array(h * h); for (let y = 0; y < h; y++) for (let x = 0; x < h; x++) { const i = (y * w + x) * 2; o[y * h + x] = (v[i] + v[i + 1] + v[i + w] + v[i + w + 1]) / 4; } return o; };
  const T = 16, INSIDE = []; for (let i = 0; i < T * T; i++) if (Math.hypot(i % T - 7.5, (i / T | 0) - 7.5) < 7.6) INSIDE.push(i);
  function detail(v, w) {                                               // strength of the finest detail in each of 16 x 16 tiles
    const e = new Float32Array(T * T), k = w / T;
    for (let y = 1; y < w - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x, l = 4 * v[i] - v[i - 1] - v[i + 1] - v[i - w] - v[i + w]; e[(y / k | 0) * T + (x / k | 0)] += l * l / (k * k); }
    return INSIDE.map((i) => e[i]);
  }
  const quiet = (e) => [...e].sort((a, b) => a - b)[e.length * 0.1 | 0];
  // Sharp edges are as strong at one size as at the next size up; blurred ones fade first in the finer size. Measuring
  // that where the edges are, less what is found where there are none, works for any subject and contrast. Grain is
  // known by fading four times over at each halving, and is taken off. Zoomed grain fades more slowly, so a second,
  // coarser pair of sizes has to agree. Without both, a badly blurred photo passes for a sharp one.
  const edges = (coarse) => coarse.map((q, i) => [q, i]).sort((a, b) => b[0] - a[0]).slice(0, coarse.length / 5 | 0);
  function clarity(fine, coarse, grain) {
    const at = edges(coarse), a = quiet(fine), b = quiet(coarse), n = grain / 2;
    let p = 0, q = 0; for (const [, i] of at) { p += (fine[i] - a) / at.length; q += (coarse[i] - b) / at.length; } return q > 0 ? Math.max(0, Math.min(2, (p - n) / (q + n + 1e-6))) : 0;
  }
  // How strong the fine detail is at those edges. All that's left in a very blurred view is grain, and that is faint.
  const strength = (fine, coarse) => edges(coarse).reduce((s, [, i], _, all) => s + fine[i] / all.length, -quiet(fine));
  // px: S x S RGBA. clear: sharpness at the size the model sees. fine: the same one size up, to tell good from best.
  function study(px, S) {
    const n = 128, k = S / n, small = new Uint8ClampedArray(n * n * 4), dim = new Float32Array(n * n); let mean = 0, hot = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let r = 0, v = 0, b = 0; for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) { const o = ((y * k + j) * S + x * k + i) * 4; r += px[o]; v += px[o + 1]; b += px[o + 2]; }
      const o = (y * n + x) * 4, a = k * k; small[o] = r / a; small[o + 1] = v / a; small[o + 2] = b / a; small[o + 3] = 255;
      const l = dim[y * n + x] = (0.3 * r + 0.59 * v + 0.11 * b) / a; mean += l / (n * n); if (v / a > 246) hot += 1 / (n * n);
    }
    let l = new Float32Array(S * S); for (let i = 0; i < S * S; i++) l[i] = 0.3 * px[i * 4] + 0.59 * px[i * 4 + 1] + 0.11 * px[i * 4 + 2];
    let w = S; while (w > 256) { l = half(l, w); w >>= 1; }
    const e = []; for (; w >= 32; w >>= 1) { e.push(detail(l, w)); if (w > 32) l = half(l, w); }
    const grain = Math.max(0, Math.min(...e[0]) - quiet(e[1])) * 4 / 3, last = e.length - 1, pair = (i) => clarity(e[i], e[i + 1], grain / 4 ** i);
    let spread = 0; for (const v of dim) spread += (v - mean) ** 2 / (n * n);
    return { small, dim, mean, hot, spread: Math.sqrt(spread), clear: Math.min(pair(last - 2), 0.8 * pair(last - 1)), fine: last > 2 ? pair(0) : 0, bite: strength(e[0], e[1]) };
  }
  const SHARP = 0.27, BLURRED = 0.17;                                   // from 110 clinic photos blurred on purpose, with and without grain: see tests/test_app_camera.py
  // In focus: 1 or more. Of the same 110 photos, 85% pass when sharp, 10% when a little soft and none when plainly blurred. SHARP by
  // itself passed 37% of the little soft ones, because it only looks at coarse detail.
  const crisp = (f) => Math.min(f.clear / 0.22, f.fine / 0.16, f.bite / 18), keen = (f) => f.clear + f.fine * 0.5;
  const lit = (m) => m < 55 ? m / 90 : m < 75 ? 0.85 : 1;
  const grade = (f) => Math.min(1, f.clear / SHARP) * lit(f.mean) * (1 - Math.min(0.7, f.hot * 5));
  const worth = (f) => keen(f) * (0.4 + 0.6 * (f.still ?? 1)) * lit(f.mean) * (1 - Math.min(0.7, f.hot * 5));
  // The ordinary photo wins unless another is clearly better: the network has not been tested on the same spot lit both ways.
  const choose = (plain, ...others) => others.filter(Boolean).reduce((a, b) => grade(b) > grade(a) + (a === plain ? 0.15 : 0) ? b : a, plain);

  class Memory {
    constructor(keep = 9) { this.keep = keep; this.all = []; }
    add(f) { this.all.push(f); if (this.all.length > this.keep) this.all.shift(); return f; }
    clear() { this.all = []; }
    best(now, within = 1100) { return this.all.filter((f) => now - f.t <= within).reduce((a, b) => !a || worth(b) > worth(a) ? b : a, null); }
    like(f, n = 6) {                                                    // f first, then its sharp neighbours, for removing glare
      const near = this.all.filter((q) => q !== f && q.clear > f.clear * 0.6 && Math.abs(q.t - f.t) < 1200).sort((a, b) => Math.abs(a.t - f.t) - Math.abs(b.t - f.t));
      return [f, ...near.slice(0, n - 1)];
    }
  }

  // ---------------------------------------------------------------- the open camera
  const SIZE = { width: { ideal: 2560 }, height: { ideal: 1440 } };     // enough for the app's own zoom; a still photo would stop the picture while the phone takes it
  const MIDDLE = { pointsOfInterest: [{ x: 0.5, y: 0.5 }] };
  const kept = { get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch (_) {} } };
  class Eye {
    constructor(video) { this.video = video; this.facing = "back"; this.list = []; this.caps = {}; this.stream = this.track = null; this.id = null; this.held = this.nearest = this.parked = false; this.turn = 0; }
    get media() { return navigator.mediaDevices; }
    async names(facing) { try { return lenses(await this.media.enumerateDevices(), facing); } catch (_) { return []; } }
    ask(video) { return this.media.getUserMedia({ video: { ...video, ...SIZE }, audio: false }); }
    close() { this.turn++; this.stream?.getTracks().forEach((t) => t.stop()); this.stream = this.track = null; this.caps = {}; this.held = this.nearest = this.parked = false; this.video.srcObject = null; }

    // id: a lens the person chose. Otherwise the one that worked last time, or the main one.
    async open(facing = "back", id = null) {
      this.close(); const turn = this.turn, mode = { facingMode: { ideal: facing === "front" ? "user" : "environment" } }, exact = (d) => this.ask({ deviceId: { exact: d } });
      let list = await this.names(facing); const label = kept.get("lesnet-lens-name-" + facing), last = (label && list.find((q) => q.label === label)?.deviceId) || kept.get("lesnet-lens-" + facing), known = (d) => list.some((q) => q.deviceId && q.deviceId === d), numbered = () => list.length > 0 && list.every((d) => number(d) !== null);
      const first = id || (known(last) ? last : numbered() ? list[0].deviceId : null); let s = null;
      if (first) try { s = await exact(first); } catch (_) {}
      s ||= await this.ask(mode); if (turn !== this.turn) { s.getTracks().forEach((t) => t.stop()); return false; }
      list = await this.names(facing);                                  // names are hidden until the person has said yes once
      const has = () => s.getVideoTracks()[0].getSettings?.().deviceId; let sure = !!first && has() === first;
      const swap = async (d) => { s.getTracks().forEach((t) => t.stop()); try { s = await exact(d); return true; } catch (_) { s = await this.ask(mode); return false; } };
      if (!sure && numbered() && list[0].deviceId !== has()) sure = await swap(list[0].deviceId);
      let caps = await this.ready(s);
      if (!id && !(sure && has() === last) && focuses(caps) === false) for (const d of list) {       // a lens that can't focus: look for one that can, unless it did well before
        if (d.deviceId === has()) continue; const was = has(); await swap(d.deviceId); caps = await this.ready(s); if (focuses(caps) !== false) break;
        if (d === list.at(-1) && was) { await swap(was); caps = await this.ready(s); }
      }
      if (turn !== this.turn) { s.getTracks().forEach((t) => t.stop()); return false; }
      this.facing = facing; this.stream = s; this.track = s.getVideoTracks()[0]; this.caps = caps; this.list = list; this.id = has() || null; if (!id && numbered()) this.remember();      // so the search above happens once, not at every scan
      this.video.srcObject = s; await this.video.play().catch(() => {}); await this.settle(); return true;
    }
    async ready(s) {                                                    // older Chromes on Android learn what a camera can do a moment after opening it
      const t = s.getVideoTracks()[0], read = () => { try { return t.getCapabilities?.() || {}; } catch (_) { return {}; } }; let c = read();
      if (/Android/.test(navigator.userAgent) && "ImageCapture" in g) for (let i = 0; i < 8 && !c.focusMode; i++) { await wait(50); c = read(); }
      return c;
    }
    // Each group of settings is taken or left as a whole, so what a phone may refuse goes in a group of its own.
    async set(...groups) { try { await this.track?.applyConstraints({ advanced: groups }); return !!this.track; } catch (_) { return false; } }
    // Just under 2: at 2 many phones change to their telephoto lens by themselves, which can't focus this close, and back again.
    async settle() {                                                    // zoom first: changing it makes Android forget the focus point
      this.zoom = this.caps.zoom?.max > 1 ? Math.min(1.8, this.caps.zoom.max) : 1; if (this.zoom > 1) await this.set({ zoom: this.zoom });
      await this.relax();
    }
    // Follow whatever is in the middle. The point is given as the middle because phones disagree on which way up it is.
    async relax() { this.held = this.nearest = this.parked = false; if (focuses(this.caps)) await this.set({ focusMode: this.caps.focusMode.includes("continuous") ? "continuous" : "single-shot" }, MIDDLE); }
    // Ask the phone to focus once more. Afterwards the lens stays where it is (parked) until relax() lets it follow again.
    async nudge() { if (!this.canFocus) return false; await this.relax(); if (this.caps.focusMode.includes("single-shot")) { await this.set({ focusMode: "single-shot" }, MIDDLE); this.parked = true; } await wait(500); return true; }
    get canFocus() { return !!focuses(this.caps); }
    get canSweep() { return !!this.caps.focusMode?.includes?.("manual") && this.caps.focusDistance?.min > 0 && focuses(this.caps) !== false; }
    // Focus again, now. Where the phone allows it, step the lens through close range and stop where the spot is sharpest:
    // pale, even skin often gives a phone's own autofocus nothing to hold on to. look() returns the sharpness it sees.
    async refocus(look) {
      const turn = this.turn;
      if (!this.canSweep) return this.nudge();
      const near = 1 / this.caps.focusDistance.min, far = Math.min(2.5, near / 2), n = 6, step = (near - far) / (n - 1) / 2; let best = null;
      const go = async (d) => { if (turn !== this.turn || d <= 0 || d > near) return; await this.set({ focusMode: "manual", focusDistance: 1 / d }); await wait(130); const v = await look(); if (!best || v > best.v) best = { v, d }; };
      if (this.held) for (const d of [this.held, this.held - step, this.held + step]) await go(d);       // it was sharp a moment ago: the hand has only moved a little
      else for (let i = 0; i < n; i++) await go(near + (far - near) * i / (n - 1));
      const d = best?.d; for (const q of [d + step, d - step, ...(this.held ? [d - 2 * step] : [])]) if (!this.held || Math.abs(q - this.held) > step * 1.5) await go(q);
      if (turn !== this.turn || !best) return false; await this.set({ focusMode: "manual", focusDistance: 1 / best.d }); this.held = best.d; this.parked = true; this.nearest = best.d > near - step / 2; return true;
    }
    get hasLight() { return !!this.caps.torch; }
    light(on) { return this.hasLight ? this.set({ torch: !!on }) : Promise.resolve(false); }
    get canDim() { const e = this.caps.exposureCompensation; return !!e && e.min <= -1; }
    dim(on) { return this.set({ exposureCompensation: on ? -1 : 0 }); }
    next() { const i = this.list.findIndex((d) => d.deviceId === this.id); return this.list.length > 1 ? this.list[(i + 1) % this.list.length].deviceId : null; }
    get which() { return Math.max(0, this.list.findIndex((d) => d.deviceId === this.id)) + 1; }
    remember() { if (!this.id) return; kept.set("lesnet-lens-" + this.facing, this.id); const d = this.list.find((q) => q.deviceId === this.id); if (number(d || {}) !== null) kept.set("lesnet-lens-name-" + this.facing, d.label); }
    // The back cameras are compared with each other once per phone, and only where they have numbers: an iPhone picks its own.
    get compared() { return this.facing !== "back" || this.list.length < 2 || this.list.some((d) => number(d) === null) || !!kept.get("lesnet-compared"); }
    settled() { kept.set("lesnet-compared", "1"); this.remember(); }
  }

  g.LesNetCamera = { lenses, reach, study, grade, choose, crisp, keen, Memory, Eye, SHARP, BLURRED };
})(typeof self === "undefined" ? globalThis : self);
