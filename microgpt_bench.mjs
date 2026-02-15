import fs from 'node:fs';

const N_EMBD = 32;
const N_HEAD = 4;
const N_LAYER = 2;
const BLOCK_SIZE = 16;
const VOCAB_SIZE = 64;
const HEAD_DIM = N_EMBD / N_HEAD;
const MLP_DIM = 4 * N_EMBD;
const BOS_DATASET = 26;

class RNG {
  constructor(seed = 123456789) {
    this.state = seed >>> 0;
    this.hasSpare = false;
    this.spare = 0.0;
  }

  nextU32() {
    let x = this.state >>> 0;
    x ^= (x << 13) >>> 0;
    x ^= x >>> 17;
    x ^= (x << 5) >>> 0;
    this.state = x >>> 0;
    return this.state;
  }

  nextF64() {
    return (this.nextU32() + 1.0) / 4294967297.0;
  }

  nextNorm(std = 0.08) {
    if (this.hasSpare) {
      this.hasSpare = false;
      return this.spare * std;
    }
    const u1 = Math.max(this.nextF64(), 1e-12);
    const u2 = this.nextF64();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    const z0 = r * Math.cos(theta);
    const z1 = r * Math.sin(theta);
    this.spare = z1;
    this.hasSpare = true;
    return z0 * std;
  }
}

function makeMatrix(rows, cols, rng) {
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < out.length; i++) out[i] = rng.nextNorm();
  return out;
}

function linear(x, w, outDim, inDim) {
  const out = new Float64Array(outDim);
  for (let o = 0; o < outDim; o++) {
    const base = o * inDim;
    let s = 0.0;
    for (let i = 0; i < inDim; i++) s += w[base + i] * x[i];
    out[o] = s;
  }
  return out;
}

function softmax(logits) {
  let m = logits[0];
  for (let i = 1; i < logits.length; i++) {
    if (logits[i] > m) m = logits[i];
  }
  const out = new Float64Array(logits.length);
  let total = 0.0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - m);
    out[i] = e;
    total += e;
  }
  const inv = 1.0 / total;
  for (let i = 0; i < out.length; i++) out[i] *= inv;
  return out;
}

function rmsnorm(x) {
  let ms = 0.0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    ms += v * v;
  }
  ms /= x.length;
  const scale = 1.0 / Math.sqrt(ms + 1e-5);
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale;
  return out;
}

class Model {
  constructor(seed) {
    const rng = new RNG(seed);
    this.wte = makeMatrix(VOCAB_SIZE, N_EMBD, rng);
    this.wpe = makeMatrix(BLOCK_SIZE, N_EMBD, rng);
    this.lmHead = makeMatrix(VOCAB_SIZE, N_EMBD, rng);

    this.wq = [];
    this.wk = [];
    this.wv = [];
    this.wo = [];
    this.fc1 = [];
    this.fc2 = [];
    for (let li = 0; li < N_LAYER; li++) {
      this.wq.push(makeMatrix(N_EMBD, N_EMBD, rng));
      this.wk.push(makeMatrix(N_EMBD, N_EMBD, rng));
      this.wv.push(makeMatrix(N_EMBD, N_EMBD, rng));
      this.wo.push(makeMatrix(N_EMBD, N_EMBD, rng));
      this.fc1.push(makeMatrix(MLP_DIM, N_EMBD, rng));
      this.fc2.push(makeMatrix(N_EMBD, MLP_DIM, rng));
    }
  }

  gptStep(tokenId, posId, keys, values) {
    const xInit = new Float64Array(N_EMBD);
    const baseTok = tokenId * N_EMBD;
    const basePos = posId * N_EMBD;
    for (let i = 0; i < N_EMBD; i++) xInit[i] = this.wte[baseTok + i] + this.wpe[basePos + i];
    let x = rmsnorm(xInit);

    for (let li = 0; li < N_LAYER; li++) {
      const xRes = x;
      const xNorm = rmsnorm(x);
      const q = linear(xNorm, this.wq[li], N_EMBD, N_EMBD);
      const k = linear(xNorm, this.wk[li], N_EMBD, N_EMBD);
      const v = linear(xNorm, this.wv[li], N_EMBD, N_EMBD);
      keys[li].push(k);
      values[li].push(v);

      const xAttn = new Float64Array(N_EMBD);
      const tlen = keys[li].length;
      for (let h = 0; h < N_HEAD; h++) {
        const hs = h * HEAD_DIM;
        const logits = new Float64Array(tlen);
        for (let t = 0; t < tlen; t++) {
          let dot = 0.0;
          const kt = keys[li][t];
          for (let j = 0; j < HEAD_DIM; j++) dot += q[hs + j] * kt[hs + j];
          logits[t] = dot / Math.sqrt(HEAD_DIM);
        }
        const weights = softmax(logits);
        for (let j = 0; j < HEAD_DIM; j++) {
          const idx = hs + j;
          let s = 0.0;
          for (let t = 0; t < tlen; t++) s += weights[t] * values[li][t][idx];
          xAttn[idx] = s;
        }
      }

      const xProj = linear(xAttn, this.wo[li], N_EMBD, N_EMBD);
      x = new Float64Array(N_EMBD);
      for (let i = 0; i < N_EMBD; i++) x[i] = xProj[i] + xRes[i];

      const xRes2 = x;
      const xNorm2 = rmsnorm(x);
      let xMlp = linear(xNorm2, this.fc1[li], MLP_DIM, N_EMBD);
      for (let i = 0; i < xMlp.length; i++) {
        if (xMlp[i] < 0.0) xMlp[i] = 0.0;
      }
      xMlp = linear(xMlp, this.fc2[li], N_EMBD, MLP_DIM);
      x = new Float64Array(N_EMBD);
      for (let i = 0; i < N_EMBD; i++) x[i] = xMlp[i] + xRes2[i];
    }

    return linear(x, this.lmHead, VOCAB_SIZE, N_EMBD);
  }
}

function parseArg(name, defaultValue) {
  const prefix = `${name}=`;
  for (const a of process.argv.slice(2)) {
    if (a.startsWith(prefix)) return Number(a.slice(prefix.length));
  }
  return defaultValue;
}

function parseStrArg(name, defaultValue) {
  const prefix = `${name}=`;
  for (const a of process.argv.slice(2)) {
    if (a.startsWith(prefix)) return a.slice(prefix.length);
  }
  return defaultValue;
}

function loadSmallDataset(path) {
  const content = fs.readFileSync(path, 'utf8');
  const docs = [];
  for (const line of content.split(/\r?\n/)) {
    const cleaned = line.toLowerCase().replace(/[^a-z]/g, '');
    if (cleaned.length > 0) docs.push(cleaned);
  }
  if (docs.length === 0) {
    throw new Error(`No valid docs in dataset: ${path}`);
  }
  return docs;
}

const steps = parseArg('--steps', 120);
const seed = parseArg('--seed', 42);
const mode = parseStrArg('--mode', 'synthetic');
const datasetPath = parseStrArg(
  '--dataset',
  new URL('./small_names.txt', import.meta.url).pathname
);

const model = new Model(seed);
let checksum = 0.0;

const t0 = process.hrtime.bigint();
if (mode === 'synthetic') {
  let token = seed % VOCAB_SIZE;
  for (let step = 0; step < steps; step++) {
    const keys = Array.from({ length: N_LAYER }, () => []);
    const values = Array.from({ length: N_LAYER }, () => []);
    for (let pos = 0; pos < BLOCK_SIZE; pos++) {
      const logits = model.gptStep(token, pos, keys, values);
      const probs = softmax(logits);

      const target = (token + step + pos + 1) % VOCAB_SIZE;
      const p = Math.max(probs[target], 1e-12);
      checksum += -Math.log(p);

      let bestIdx = 0;
      let bestVal = logits[0];
      for (let i = 1; i < VOCAB_SIZE; i++) {
        if (logits[i] > bestVal) {
          bestVal = logits[i];
          bestIdx = i;
        }
      }
      token = bestIdx;
      checksum += bestVal * 1e-3;
    }
  }
} else if (mode === 'dataset') {
  const docs = loadSmallDataset(datasetPath);
  for (let step = 0; step < steps; step++) {
    const doc = docs[step % docs.length];
    const tokens = [BOS_DATASET];
    for (let i = 0; i < doc.length; i++) tokens.push(doc.charCodeAt(i) - 97);
    tokens.push(BOS_DATASET);

    const n = Math.min(BLOCK_SIZE, tokens.length - 1);
    const keys = Array.from({ length: N_LAYER }, () => []);
    const values = Array.from({ length: N_LAYER }, () => []);
    for (let pos = 0; pos < n; pos++) {
      const token = tokens[pos];
      const target = tokens[pos + 1];
      const logits = model.gptStep(token, pos, keys, values);
      const probs = softmax(logits);
      const p = Math.max(probs[target], 1e-12);
      checksum += -Math.log(p);
      checksum += logits[target] * 1e-3;
    }
  }
} else {
  throw new Error(`Unknown mode: ${mode}`);
}
const t1 = process.hrtime.bigint();
const elapsedSec = Number(t1 - t0) / 1e9;
console.log(`lang=nodejs steps=${steps} elapsed_sec=${elapsedSec.toFixed(6)} checksum=${checksum.toFixed(6)}`);
