// LesNet engine. Runs in a Web Worker (or on the page if workers are refused).
//
//   connect()  wake the site's checker and fetch the cut-offs that belong to its model
//   analyse()  send 256 x 256 bare pixels to the checker (lesnet/spot.py), and look for a screen's grid here
//   combine()  several photos of one spot into one answer
//   derm()     burst fusion (glare removal) + pigment / blood separation. Arithmetic, not generated, all on this device.
(function (g) {
  "use strict";
  const DIM = 384;
  let heads = null, loading = null, far = null;

  // ---------------------------------------------------------------- the checker
  // It sleeps when nobody uses it and takes one photo at a time, so a refusal means "ask again", never an error.
  // In the installed phone app the checker is the phone itself, reached through the page and never the internet.
  async function ask(path, rgb) {
    if (far === "phone") return g.askPhone(path, rgb);
    const body = rgb && new Blob([rgb]);
    for (let k = 0; ; k++) {
      const stop = new AbortController(), t = setTimeout(() => stop.abort(), 60000); let r = null;
      try { r = await fetch(far + path, { method: body ? "POST" : "GET", body, signal: stop.signal, cache: "no-store" }); if (r.ok) return await r.json(); }
      catch (_) { /* asleep, or no connection */ } finally { clearTimeout(t); }
      if (k >= 8 || (r && r.status === 400) || g.navigator.onLine === false) throw new Error("check " + (r ? r.status : "offline"));
      await new Promise((ok) => setTimeout(ok, Math.min(8000, 800 * 2 ** k)));
    }
  }
  function connect(at) {
    if (loading) return loading; far = at;
    loading = ask("/ready").then((rules) => { heads = rules; }); loading.catch(() => { loading = null; });
    return loading;
  }
  async function score(px, side) {
    const rgb = new Uint8Array(side * side * 3); for (let i = 0; i < side * side; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = px[i * 4 + c];
    return ask("/check", rgb);                                         // bare pixels: no name, place, time or camera details
  }

  // fine: 512 px crop; fineSide: its true resolution before resizing
  async function analyse(px, side, fine, fineSide) {
    const r = await score(px, side), grid = fine && fineSide >= 512 ? pixelGrid(fine) : 0;
    return { ...r, grid, kind: grid > heads.screen ? "screen" : r.kind };
  }
  // Several photos of one spot: average the scores (measured better than one photo or than taking the worst).
  function combine(rs, force) {
    const use = force ? rs : rs.filter((r) => r.kind === "spot"); if (!use.length) return { valid: false, why: rs[0].kind };
    const avg = (f) => use.reduce((s, r) => s + f(r), 0) / use.length;
    const gen = avg((r) => r.gen), mel = avg((r) => r.mel), soft = heads.dx.temperature || 1, names = [...heads.dx.classes, ...(heads.dx.more || [])], z = names.map((_, i) => avg((r) => r.dx[i]) / soft);
    const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), t = e.reduce((a, b) => a + b, 0);
    const dx = names.map((label, i) => ({ label, p: e[i] / t })).sort((a, b) => b.p - a.p);
    return { valid: true, used: use.length, gen, mel, dx, flagged: gen >= heads.gen.check || mel >= heads.mel.check, melFlag: mel >= heads.mel.check, soon: gen >= heads.gen.soon || mel >= heads.mel.soon, model: heads.version, same: heads.same, sameSpot: use.every((r) => alike(r.id, use[0].id)) };
  }
  const alike = (a, b) => { let s = 0; for (let i = 0; i < DIM; i++) s += a[i] * b[i]; return s >= heads.same; };

  // A photo of a phone, monitor or print carries a repeating grid that skin never has: look for isolated peaks in its spectrum.
  let scratch = null;
  function pixelGrid(px) {
    const S = 512, re = (scratch ||= [new Float32Array(S * S), new Float32Array(S * S)])[0], im = scratch[1].fill(0), h = Float32Array.from({ length: S }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (S - 1)));
    let mu = 0; for (let i = 0; i < S * S; i++) { re[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]; mu += re[i] / (S * S); }
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) re[y * S + x] = (re[y * S + x] - mu) * h[x] * h[y];
    const c = Float32Array.from({ length: S / 2 }, (_, i) => Math.cos(2 * Math.PI * i / S)), sn = Float32Array.from({ length: S / 2 }, (_, i) => -Math.sin(2 * Math.PI * i / S));
    const fft = (o, d) => {
      for (let i = 1, j = 0; i < S; i++) { let b = S >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { const p = o + i * d, q = o + j * d; let t = re[p]; re[p] = re[q]; re[q] = t; t = im[p]; im[p] = im[q]; im[q] = t; } }
      for (let L = 2; L <= S; L <<= 1) for (let i = 0; i < S; i += L) for (let k = 0, w = S / L; k < L / 2; k++) { const p = o + (i + k) * d, q = p + (L / 2) * d, a = re[q] * c[k * w] - im[q] * sn[k * w], b = re[q] * sn[k * w] + im[q] * c[k * w]; re[q] = re[p] - a; im[q] = im[p] - b; re[p] += a; im[p] += b; }
    };
    for (let y = 0; y < S; y++) fft(y * S, 1); for (let x = 0; x < S; x++) fft(x, S);
    const sum = new Float64Array(400), cnt = new Uint32Array(400), at = (x, y) => Math.hypot(x < 256 ? x : x - S, y < 256 ? y : y - S);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const i = y * S + x, r = at(x, y) | 0; re[i] = Math.log1p(Math.hypot(re[i], im[i])); sum[r] += re[i]; cnt[r]++; }
    const top = new Float32Array(8).fill(-9);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) { const r = at(x, y); if (r < 40 || r > 250 || Math.min(x, S - x) < 3 || Math.min(y, S - y) < 3) continue; const v = re[y * S + x] - sum[r | 0] / cnt[r | 0]; if (v > top[0]) { top[0] = v; top.sort(); } }
    return top.reduce((a, b) => a + b, 0) / 8;
  }

  // ---------------------------------------------------------------- enhanced view
  const luma = (px, i) => 0.3 * px[i] + 0.59 * px[i + 1] + 0.11 * px[i + 2];
  function small(px, S, s) {
    const k = S / s, o = new Float32Array(s * s);
    for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) { let v = 0; for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) v += luma(px, ((y * k + j) * S + x * k + i) * 4); o[y * s + x] = v / (k * k); }
    return o;
  }
  function shift(a, b, s, cx, cy, r) {                                  // translation of b onto a, zero-mean so lighting changes don't matter
    let best = [Infinity, 0, 0]; const m = s >> 2;
    for (let dy = cy - r; dy <= cy + r; dy++) for (let dx = cx - r; dx <= cx + r; dx++) {
      let n = 0, sd = 0, sq = 0;
      for (let y = m; y < s - m; y++) for (let x = m; x < s - m; x++) { const X = x + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= s || Y >= s) continue; const d = Math.max(-34, Math.min(34, b[Y * s + X] - a[y * s + x])); n++; sd += d; sq += d * d; }     // capped, so moving glare can't spoil the match
      const v = n ? sq / n - (sd / n) ** 2 : Infinity; if (v < best[0]) best = [v, dx, dy];
    }
    return best;
  }
  function blur(src, S, r) {                                            // two box passes, edges clamped
    const n = r * 2 + 1, cl = (v) => (v < 0 ? 0 : v >= S ? S - 1 : v); let a = src;
    for (let k = 0; k < 2; k++) for (const [step, line] of [[1, S], [S, 1]]) {
      const o = new Float32Array(S * S);
      for (let q = 0; q < S; q++) {
        let t = 0; for (let j = -r; j <= r; j++) t += a[q * line + cl(j) * step];
        for (let x = 0; x < S; x++) { o[q * line + x * step] = t / n; t += a[q * line + cl(x + r + 1) * step] - a[q * line + cl(x - r) * step]; }
      }
      a = o;
    }
    return a;
  }

  function derm(frames, S) {
    const base = frames[0], n = S * S, aligned = [[0, 0]]; let kept = [base];
    if (frames.length > 1) {
      const a64 = small(base, S, 64), a256 = small(base, S, 256);
      for (const f of frames.slice(1)) {
        const c = shift(a64, small(f, S, 64), 64, 0, 0, 7), k = S / 256, q = shift(a256, small(f, S, 256), 256, c[1] * 4, c[2] * 4, 3);
        if (q[0] < 200) { kept.push(f); aligned.push([q[1] * k, q[2] * k]); }    // a frame that doesn't line up is dropped, never blended
      }
    }
    // Glare moves between frames, skin doesn't: at each pixel average the darker half of the aligned samples.
    const rgb = new Float32Array(n * 3), glare = new Uint8Array(n), m = kept.length, half = Math.max(1, Math.ceil(m / 2)); let glareN = 0, fixed = 0;
    const cand = Array.from({ length: m }, () => [0, 0]);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const i = y * S + x;
      for (let f = 0; f < m; f++) { const X = Math.min(S - 1, Math.max(0, x + aligned[f][0])), Y = Math.min(S - 1, Math.max(0, y + aligned[f][1])), o = (Y * S + X) * 4; cand[f][0] = luma(kept[f], o); cand[f][1] = o; cand[f][2] = f; }
      const was = isGlare(base, i * 4);
      if (m > 1) cand.sort((p, q) => p[0] - q[0]);
      for (let h = 0; h < half; h++) { const p = kept[cand[h][2]], o = cand[h][1]; rgb[i * 3] += p[o] / half; rgb[i * 3 + 1] += p[o + 1] / half; rgb[i * 3 + 2] += p[o + 2] / half; }
      const still = rgb[i * 3] > 214 && rgb[i * 3 + 2] > 188 && rgb[i * 3] - rgb[i * 3 + 2] < 42;
      if (still) { glare[i] = 1; glareN++; } else if (was) fixed++;
    }
    // Optical density split: shading + melanin + haemoglobin (absorbance directions after Tsumura et al.)
    const lin = new Float32Array(256); for (let i = 0; i < 256; i++) { const v = i / 255; lin[i] = Math.max(0.004, v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); }
    const M = [[1, 0.4143, 0.2988], [1, 0.3570, 0.6838], [1, 0.8372, 0.6657]], I = inv(M), mel = new Float32Array(n), hb = new Float32Array(n), lum = new Float32Array(n);
    const w = 128, k = S / w, shade = new Float32Array(w * w);
    const cell = (i) => ((i / S / k) | 0) * w + (((i % S) / k) | 0);
    for (let i = 0; i < n; i++) {
      const r = -Math.log(lin[rgb[i * 3] | 0]), gg = -Math.log(lin[rgb[i * 3 + 1] | 0]), b = -Math.log(lin[rgb[i * 3 + 2] | 0]);
      shade[cell(i)] += (I[0][0] * r + I[0][1] * gg + I[0][2] * b) / (k * k);
      mel[i] = I[1][0] * r + I[1][1] * gg + I[1][2] * b; hb[i] = I[2][0] * r + I[2][1] * gg + I[2][2] * b;
      lum[i] = 0.3 * rgb[i * 3] + 0.59 * rgb[i * 3 + 1] + 0.11 * rgb[i * 3 + 2];
    }
    // Dense or deep pigment looks grey, blue or black, so the split calls it shade. Give back what light can't explain.
    const dense = island(shade, w); for (let i = 0; i < n; i++) mel[i] += Math.max(0, dense[cell(i)] - 0.3);
    // Even lighting + local detail
    const ill = blur(lum, S, S >> 2), soft = blur(lum, S, 3), mid = blur(lum, S, 14); let mu = 0; for (let i = 0; i < n; i++) mu += ill[i] / n;
    const view = new Uint8ClampedArray(n * 4);
    for (let i = 0; i < n; i++) {
      const gain = (0.35 + 0.65 * mu / (ill[i] + 1)), d = 0.9 * (lum[i] - soft[i]) + 0.45 * (soft[i] - mid[i]);
      for (let c = 0; c < 3; c++) view[i * 4 + c] = rgb[i * 3 + c] * gain + d; view[i * 4 + 3] = 255;
    }
    return { view, pigment: paint(blur(mel, S, 6), S, [[250, 240, 226], [214, 160, 104], [122, 68, 36], [34, 16, 12]]), blood: paint(blur(hb, S, 6), S, [[252, 240, 236], [240, 168, 156], [200, 48, 58], [84, 8, 30]]), glare, frames: m, glareLeft: glareN / n, glareFixed: fixed / n };
  }
  // How much darker each point is than the lightest way from it to the photo's edge. Shadows and creases run on to the
  // edge and score nothing; a dark spot is an island in lighter skin and scores its full depth.
  function island(v, w) {
    const widen = (a, f) => {                                           // f over 5 cells across, then 5 down
      for (const [step, line] of [[1, w], [w, 1]]) {
        const o = new Float32Array(w * w);
        for (let q = 0; q < w; q++) for (let x = 0; x < w; x++) {
          let m = a[q * line + x * step]; const end = Math.min(w - 1, x + 2);
          for (let j = Math.max(0, x - 2); j <= end; j++) m = f(m, a[q * line + j * step]);
          o[q * line + x * step] = m;
        }
        a = o;
      }
      return a;
    };
    const a = widen(widen(blur(v, w, 1), Math.min), Math.max);          // drops hairs and creases, which bridge skin
    const out = a.slice(), last = w * w - w - 1;
    for (let y = 1; y < w - 1; y++) out.fill(-Infinity, y * w + 1, y * w + w - 1);
    for (let more = true; more;) {                                      // the way out, by sweeping down and back up
      more = false;
      for (const [from, d] of [[w + 1, 1], [last - 1, -1]]) for (let i = from; i > w && i < last; i += d) {
        if (i % w === 0 || i % w === w - 1) continue;
        const t = Math.min(a[i], Math.max(out[i - d], out[i - d * w])); if (t > out[i]) { out[i] = t; more = true; }
      }
    }
    return a.map((q, i) => q - out[i]);
  }
  const isGlare = (p, o) => p[o] > 214 && p[o + 2] > 188 && p[o] - p[o + 2] < 42;
  function inv(m) {
    const [[a, b, c], [d, e, f], [g2, h, i]] = m, D = a * (e * i - f * h) - b * (d * i - f * g2) + c * (d * h - e * g2);
    return [[(e * i - f * h) / D, (c * h - b * i) / D, (b * f - c * e) / D], [(f * g2 - d * i) / D, (a * i - c * g2) / D, (c * d - a * f) / D], [(d * h - e * g2) / D, (b * g2 - a * h) / D, (a * e - b * d) / D]];
  }
  function paint(v, S, stops) {                                         // scaled from surrounding skin (median of the rim) to the strongest 1%
    const rim = [], all = []; for (let y = 0; y < S; y += 4) for (let x = 0; x < S; x += 4) { const q = v[y * S + x], r = Math.hypot(x - S / 2, y - S / 2) / S; if (r < 0.5) { all.push(q); if (r > 0.42) rim.push(q); } }
    rim.sort((a, b) => a - b); all.sort((a, b) => a - b);
    const lo = rim[rim.length >> 1] - 0.1, hi = Math.max(lo + 0.9, all[(all.length * 0.99) | 0]), out = new Uint8ClampedArray(S * S * 4), k = stops.length - 1;
    for (let i = 0; i < S * S; i++) { const t = Math.min(0.9999, Math.max(0, (v[i] - lo) / (hi - lo))) * k, j = t | 0, f = t - j; for (let c = 0; c < 3; c++) out[i * 4 + c] = stops[j][c] + f * (stops[j + 1][c] - stops[j][c]); out[i * 4 + 3] = 255; }
    return out;
  }

  g.LesNetEngine = { connect, analyse, combine, derm, alike, pixelGrid };

  // ---------------------------------------------------------------- worker wiring
  if (typeof WorkerGlobalScope !== "undefined" && g instanceof WorkerGlobalScope) {
    const open = new Map(); let n = 0;                                  // a worker can't reach the phone, so the page asks for it
    g.askPhone = (path, rgb) => new Promise((ok, no) => { open.set(++n, { ok, no }); g.postMessage({ ask: n, path, rgb }); });
    g.onmessage = async ({ data: { id, op, args, ask, r, e } }) => {
      if (ask) { const p = open.get(ask); open.delete(ask); return e ? p.no(new Error(e)) : p.ok(r); }
      try { g.postMessage({ id, r: await g.LesNetEngine[op](...args) }); }
      catch (e) { g.postMessage({ id, e: String((e && e.message) || e) }); }
    };
  }
})(self);
