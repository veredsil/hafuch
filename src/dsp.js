// ===== DSP: resampling, reversing, MFCC + DTW comparison =====
const DSP = (() => {
  const SR = 16000, FRAME = 512, HOP = 256, MELS = 26, COEFS = 13;

  function resample(x, from, to = SR) {
    if (from === to) return Float32Array.from(x);
    const ratio = from / to;
    // Moving average as a cheap anti-alias filter before decimating.
    const k = Math.max(1, Math.round(ratio));
    let src = x;
    if (k > 1) {
      src = new Float32Array(x.length);
      let acc = 0;
      for (let i = 0; i < x.length; i++) {
        acc += x[i];
        if (i >= k) acc -= x[i - k];
        src[i] = acc / Math.min(i + 1, k);
      }
    }
    const n = Math.floor(src.length / ratio);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = i * ratio, j = Math.floor(p), f = p - j;
      out[i] = src[j] * (1 - f) + (src[j + 1] ?? src[j]) * f;
    }
    return out;
  }

  function reverse(x) {
    const n = x.length, out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = x[n - 1 - i];
    return out;
  }

  function normalize(x, target = 0.9, maxGain = 8) {
    let peak = 0;
    for (let i = 0; i < x.length; i++) peak = Math.max(peak, Math.abs(x[i]));
    const g = peak > 0 ? Math.min(target / peak, maxGain) : 1;
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * g;
    return out;
  }

  function waveform(x, bins = 64) {
    const size = Math.max(1, Math.floor(x.length / bins));
    const out = [];
    for (let s = 0; s < x.length && out.length < bins; s += size) {
      let p = 0;
      for (let i = s; i < Math.min(x.length, s + size); i++) p = Math.max(p, Math.abs(x[i]));
      out.push(p);
    }
    const top = Math.max(...out, 1e-9);
    return out.map(v => v / top);
  }

  function trimSilence(x) {
    const win = 320;
    if (x.length < win * 3) return x;
    const rms = [];
    for (let i = 0; i + win <= x.length; i += win) {
      let s = 0;
      for (let j = i; j < i + win; j++) s += x[j] * x[j];
      rms.push(Math.sqrt(s / win));
    }
    const top = Math.max(...rms);
    const th = Math.max(top * 0.1, 0.003);
    const first = rms.findIndex(v => v > th);
    let last = -1;
    for (let i = rms.length - 1; i >= 0; i--) if (rms[i] > th) { last = i; break; }
    if (first < 0) return x;
    return x.subarray(Math.max(0, first - 1) * win, Math.min(x.length, (last + 2) * win));
  }

  // In-place radix-2 FFT.
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
          const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
        }
      }
    }
  }

  const HALF = FRAME / 2;
  const hann = Float32Array.from({ length: FRAME }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FRAME));
  const melFilters = (() => {
    const hz2mel = f => 2595 * Math.log10(1 + f / 700);
    const mel2hz = m => 700 * (10 ** (m / 2595) - 1);
    const lo = hz2mel(80), hi = hz2mel(SR / 2);
    const pts = Array.from({ length: MELS + 2 }, (_, i) => mel2hz(lo + (hi - lo) * i / (MELS + 1)) * FRAME / SR);
    return Array.from({ length: MELS }, (_, m) => {
      const [l, c, r] = [pts[m], pts[m + 1], pts[m + 2]];
      return Float32Array.from({ length: HALF }, (_, k) =>
        k <= l || k >= r ? 0 : k <= c ? (k - l) / (c - l) : (r - k) / (r - c));
    });
  })();
  const dct = Array.from({ length: COEFS }, (_, k) =>
    Float32Array.from({ length: MELS }, (_, n) => Math.cos(Math.PI * k * (n + 0.5) / MELS)));

  function mfcc(input) {
    if (input.length < FRAME) return [];
    const x = Float32Array.from(input);
    for (let i = x.length - 1; i > 0; i--) x[i] -= 0.97 * x[i - 1];
    const frames = [];
    const re = new Float32Array(FRAME), im = new Float32Array(FRAME), power = new Float32Array(HALF);
    const logMel = new Float32Array(MELS);
    for (let s = 0; s + FRAME <= x.length; s += HOP) {
      for (let i = 0; i < FRAME; i++) { re[i] = x[s + i] * hann[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < HALF; k++) power[k] = re[k] * re[k] + im[k] * im[k];
      for (let m = 0; m < MELS; m++) {
        let e = 0; const f = melFilters[m];
        for (let k = 0; k < HALF; k++) e += f[k] * power[k];
        logMel[m] = Math.log(Math.max(e, 1e-10));
      }
      const c = new Float32Array(COEFS - 1);
      for (let k = 1; k < COEFS; k++) {
        let v = 0; const d = dct[k];
        for (let n = 0; n < MELS; n++) v += d[n] * logMel[n];
        c[k - 1] = v;
      }
      frames.push(c);
    }
    if (frames.length < 2) return frames;
    const dims = frames[0].length;
    for (let d = 0; d < dims; d++) {
      let mean = 0;
      for (const f of frames) mean += f[d];
      mean /= frames.length;
      let v = 0;
      for (const f of frames) { f[d] -= mean; v += f[d] * f[d]; }
      const std = Math.max(Math.sqrt(v / frames.length), 1e-6);
      for (const f of frames) f[d] /= std;
    }
    return frames;
  }

  function dtw(a, b) {
    const n = a.length, m = b.length;
    if (!n || !m) return Infinity;
    let prev = new Float64Array(m + 1).fill(Infinity), curr = new Float64Array(m + 1);
    prev[0] = 0;
    for (let i = 1; i <= n; i++) {
      curr[0] = Infinity;
      const ai = a[i - 1];
      for (let j = 1; j <= m; j++) {
        const bj = b[j - 1];
        let s = 0;
        for (let d = 0; d < ai.length; d++) { const t = ai[d] - bj[d]; s += t * t; }
        const c = Math.sqrt(s);
        curr[j] = Math.min(prev[j - 1] + 2 * c, prev[j] + c, curr[j - 1] + c);
      }
      [prev, curr] = [curr, prev];
    }
    return prev[m] / (n + m);
  }

  const clamp = v => Math.min(1, Math.max(0, v));

  // All inputs are 16 kHz Float32Arrays.
  // original: the phrase. attempt: the imitation as recorded (should sound like the reversed phrase).
  function compare(original, attempt) {
    const fo = mfcc(trimSilence(original));
    const fa = mfcc(trimSilence(attempt));
    if (fo.length < 6 || fa.length < 6) return { score: 0, good: Infinity, wrong: Infinity };
    const faRev = fa.slice().reverse();   // reversing frames ≈ reversing the audio
    const good = dtw(fo, faRev);          // attempt flipped back: should match the original
    const wrong = dtw(fo, fa);            // same sounds in the wrong order: the baseline to beat
    const lenRatio = Math.min(fo.length, fa.length) / Math.max(fo.length, fa.length);
    // relative: the flipped attempt must match clearly better than the unflipped one.
    const relative = clamp((CAL.ratioZero - good / wrong) / CAL.ratioSpan);
    // absolute: how close the flipped attempt is to the original at all.
    const absolute = clamp((CAL.distZero - good) / CAL.distSpan);
    const lengthOk = clamp((lenRatio - 0.25) / 0.35);
    // absolute only counts once the direction is clearly right.
    const score = (0.6 * relative + 0.4 * absolute * Math.min(1, relative * 3)) * lengthOk;
    return { score, good, wrong, absolute, relative, lenRatio };
  }

  const CAL = { ratioZero: 0.98, ratioSpan: 0.18, distZero: 3.3, distSpan: 1.0 };

  return { SR, resample, reverse, normalize, waveform, trimSilence, mfcc, dtw, compare, CAL };
})();
if (typeof module !== "undefined") module.exports = DSP;
