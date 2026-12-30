/* Feedback analyser engine: runs the trained network and the topic finder in the browser.
   Works in the page (window) and in Node (for testing). Needs window.FEEDBACK_MODEL from model.js. */
(function (root) {
  "use strict";

  function b64(s) {
    if (typeof atob === "function") {
      const bin = atob(s), out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(s, "base64"));
  }
  const f32 = s => { const u = b64(s); return new Float32Array(u.buffer, u.byteOffset, u.byteLength / 4); };
  const i8 = s => { const u = b64(s); return new Int8Array(u.buffer, u.byteOffset, u.byteLength); };

  // Same steps as tokenize() in train_demo_model.py
  function tokenize(t) {
    t = String(t).toLowerCase().replace(/\u2019/g, "'");
    t = t.replace(/https?:\/\/\S+/g, " http ");
    t = t.replace(/@\w+/g, " @user ");
    t = t.replace(/\b(can)'t\b/g, "$1 not");
    t = t.replace(/\bwon't\b/g, "will not");
    t = t.replace(/n't\b/g, " not");
    return t.match(/[a-z0-9]+|[!?]/g) || [];
  }

  const STOP = new Set(("a an the and or but if so of to in on at for with by from as is are was were be been being am i me my we our us you your " +
    "he she it its they them their this that these those there here what which who whom when where why how all any both each few more most " +
    "other some such no nor only own same than too very s t can will just should now not do does did doing have has had having " +
    "would could also get got go went one two three again even really still ever back after before into out up down over about").split(" "));
  // extra words skipped only when NAMING a topic (they say how people feel, not what the topic is)
  const LABEL_STOP = new Set(("good great bad okay fine nice average decent might way bit little lot much many never always like well " +
    "better best worse worst terrible awful poor amazing excellent love loved hate made make thing things try alright special nothing").split(" "));

  function Analyser(M) {
    this.labels = M.labels;
    this.dim = M.dim;
    this.vocab = new Map(M.vocab.split("\n").map((w, i) => [w, i + 1]));
    this.glove = i8(M.glove);
    this.gscale = f32(M.gloveScale);
    this.convs = M.convs.map(c => ({ width: c.width, w: f32(c.w), b: f32(c.b) }));
    this.filters = M.filters;
    this.fcw = f32(M.fcw);
    this.fcb = f32(M.fcb);
    this.info = { tweetMacroF1: M.tweetMacroF1, reviewMacroF1: M.reviewMacroF1, trainedOn: M.trainedOn };
  }

  // word vector for id (1-based); id 0 = unknown word -> zeros
  Analyser.prototype.vec = function (id, out) {
    out.fill(0);
    if (!id) return out;
    const r = id - 1, s = this.gscale[r], base = r * this.dim;
    for (let d = 0; d < this.dim; d++) out[d] = this.glove[base + d] * s;
    return out;
  };

  // Sentiment: 1D convolution (widths 2, 3, 4) -> ReLU -> max over positions -> dense -> softmax
  Analyser.prototype.sentiment = function (text) {
    let ids = tokenize(text).map(w => this.vocab.get(w) || 0).slice(0, 60);
    if (!ids.length) ids = [0];
    const D = this.dim, L = ids.length, X = new Float32Array(L * D), tmp = new Float32Array(D);
    for (let t = 0; t < L; t++) X.set(this.vec(ids[t], tmp), t * D);
    const F = this.filters, feats = new Float32Array(F * this.convs.length);
    this.convs.forEach((c, ci) => {
      const W = c.width, P = L + W - 1;             // padding = width - 1 on both sides, as in PyTorch
      for (let f = 0; f < F; f++) {
        let best = 0;                                // ReLU output is >= 0
        for (let p = 0; p < P; p++) {
          let s = c.b[f];
          for (let k = 0; k < W; k++) {
            const t = p - (W - 1) + k;
            if (t < 0 || t >= L) continue;
            const xo = t * D, wo = f * D * W;
            for (let d = 0; d < D; d++) s += c.w[wo + d * W + k] * X[xo + d];
          }
          if (s > best) best = s;
        }
        feats[ci * F + f] = best;
      }
    });
    const n = this.labels.length, z = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      let s = this.fcb[j];
      for (let i = 0; i < feats.length; i++) s += this.fcw[j * feats.length + i] * feats[i];
      z[j] = s;
    }
    const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), tot = e.reduce((a, b) => a + b, 0);
    const probs = e.map(v => v / tot);
    let k = 0;
    for (let j = 1; j < n; j++) if (probs[j] > probs[k]) k = j;
    return { label: this.labels[k], confidence: probs[k], probs };
  };

  // ---------- complaint topics: weighted mean word vectors -> k-means (cosine) -> distinctive words ----------
  function rngFrom(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  function normalise(v) { const n = Math.sqrt(dot(v, v)) || 1; for (let i = 0; i < v.length; i++) v[i] /= n; return v; }

  function kmeans(V, k, seed) {
    const rnd = rngFrom(seed), n = V.length, cents = [V[Math.floor(rnd() * n)].slice()];
    while (cents.length < k) {                     // k-means++ start
      const d = V.map(v => Math.max(0, 1 - Math.max(...cents.map(c => dot(v, c)))) ** 2);
      let r = rnd() * d.reduce((a, b) => a + b, 0), i = 0;
      while (i < n - 1 && (r -= d[i]) > 0) i++;
      cents.push(V[i].slice());
    }
    let lab = new Array(n).fill(0);
    for (let it = 0; it < 50; it++) {
      const next = V.map(v => { let b = 0, bs = -2; cents.forEach((c, j) => { const s = dot(v, c); if (s > bs) { bs = s; b = j; } }); return b; });
      const same = next.every((x, i) => x === lab[i]);
      lab = next;
      cents.forEach((c, j) => {
        const m = new Float32Array(c.length); let cnt = 0;
        V.forEach((v, i) => { if (lab[i] === j) { cnt++; for (let d = 0; d < v.length; d++) m[d] += v[d]; } });
        if (cnt) cents[j] = normalise(m);
      });
      if (same && it > 0) break;
    }
    return { labels: lab, centres: cents };
  }

  function silhouette(V, lab, k) {
    let total = 0;
    for (let i = 0; i < V.length; i++) {
      const sums = new Array(k).fill(0), cnt = new Array(k).fill(0);
      for (let j = 0; j < V.length; j++) if (i !== j) { sums[lab[j]] += 1 - dot(V[i], V[j]); cnt[lab[j]]++; }
      const a = cnt[lab[i]] ? sums[lab[i]] / cnt[lab[i]] : 0;
      let b = Infinity;
      for (let c = 0; c < k; c++) if (c !== lab[i] && cnt[c]) b = Math.min(b, sums[c] / cnt[c]);
      total += (b === Infinity || !cnt[lab[i]]) ? 0 : (b - a) / Math.max(a, b);
    }
    return total / V.length;
  }

  Analyser.prototype.topics = function (texts) {
    const n = texts.length;
    if (n < 4) return { k: n ? 1 : 0, assign: texts.map(() => 0), topics: n ? [{ words: ["complaints"], size: n, examples: texts.slice(0, 3) }] : [] };
    const toks = texts.map(t => tokenize(t).filter(w => w.length > 2 && !STOP.has(w) && !/^\d+$/.test(w)));
    const df = new Map();
    toks.forEach(ts => new Set(ts).forEach(w => df.set(w, (df.get(w) || 0) + 1)));
    const idf = w => Math.log((1 + n) / (1 + (df.get(w) || 0))) + 1;
    const tmp = new Float32Array(this.dim);
    const V = toks.map(ts => {                      // idf-weighted average of word vectors
      const v = new Float32Array(this.dim); let used = 0;
      ts.forEach(w => { const id = this.vocab.get(w); if (!id) return; this.vec(id, tmp); const g = idf(w); used++; for (let d = 0; d < this.dim; d++) v[d] += g * tmp[d]; });
      if (!used) v[0] = 1e-3;
      return normalise(v);
    });
    // remove the direction all complaints share (like SIF's common-component removal), so topics separate
    const mean = new Float32Array(this.dim);
    V.forEach(v => { for (let d = 0; d < this.dim; d++) mean[d] += v[d] / n; });
    V.forEach(v => { for (let d = 0; d < this.dim; d++) v[d] -= mean[d]; normalise(v); });
    const minK = n >= 12 ? 3 : 2, maxK = Math.max(minK, Math.min(6, Math.floor(n / 4)));
    let best = null;
    for (let k = minK; k <= maxK; k++) {
      for (const seed of [1, 2, 3]) {
        const r = kmeans(V, k, seed * 97 + k), s = silhouette(V, r.labels, k);
        if (!best || s > best.score) best = { k, score: s, ...r };
      }
    }
    // distinctive words per topic (the c-TF-IDF idea): frequent inside the topic, rare in the others
    const k = best.k, tf = Array.from({ length: k }, () => new Map()), size = new Array(k).fill(0);
    toks.forEach((ts, i) => { const c = best.labels[i]; size[c]++; new Set(ts.filter(w => !LABEL_STOP.has(w))).forEach(w => tf[c].set(w, (tf[c].get(w) || 0) + 1)); });
    const topics = tf.map((m, c) => {
      const scored = [...m.entries()].map(([w, cnt]) => {
        let other = 0; tf.forEach((m2, c2) => { if (c2 !== c) other += m2.get(w) || 0; });
        return [w, (cnt / size[c]) * Math.log(1 + (cnt + 1) / (other + 1)) * (cnt > 1 ? 1 : 0.5)];
      }).sort((a, b) => b[1] - a[1]);
      const members = best.labels.map((l, i) => l === c ? i : -1).filter(i => i >= 0)
        .sort((a, b) => dot(V[b], best.centres[c]) - dot(V[a], best.centres[c]));
      return { words: scored.slice(0, 4).map(x => x[0]).concat(scored.length ? [] : ["other"]), size: size[c], examples: members.slice(0, 3).map(i => texts[i]) };
    });
    return { k, silhouette: best.score, assign: best.labels, topics };
  };

  root.FeedbackEngine = { Analyser, tokenize };
})(typeof window !== "undefined" ? window : globalThis);
