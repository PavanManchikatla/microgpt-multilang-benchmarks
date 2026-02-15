use std::env;
use std::f64::consts::PI;
use std::fs;
use std::time::Instant;

const N_EMBD: usize = 32;
const N_HEAD: usize = 4;
const N_LAYER: usize = 2;
const BLOCK_SIZE: usize = 16;
const VOCAB_SIZE: usize = 64;
const BOS_DATASET: usize = 26;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
const MLP_DIM: usize = 4 * N_EMBD;

struct Rng {
    state: u32,
    has_spare: bool,
    spare: f64,
}

impl Rng {
    fn new(seed: u32) -> Self {
        Self {
            state: seed,
            has_spare: false,
            spare: 0.0,
        }
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u32() as f64 + 1.0) / 4294967297.0
    }

    fn next_norm(&mut self, std: f64) -> f64 {
        if self.has_spare {
            self.has_spare = false;
            return self.spare * std;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.spare = z1;
        self.has_spare = true;
        z0 * std
    }
}

fn make_matrix(rows: usize, cols: usize, rng: &mut Rng) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for v in &mut out {
        *v = rng.next_norm(0.08);
    }
    out
}

fn linear(x: &[f64], w: &[f64], out_dim: usize, in_dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; out_dim];
    for o in 0..out_dim {
        let base = o * in_dim;
        let mut s = 0.0;
        for i in 0..in_dim {
            s += w[base + i] * x[i];
        }
        out[o] = s;
    }
    out
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let mut m = logits[0];
    for &v in logits.iter().skip(1) {
        if v > m {
            m = v;
        }
    }
    let mut out = vec![0.0; logits.len()];
    let mut total = 0.0;
    for i in 0..logits.len() {
        out[i] = (logits[i] - m).exp();
        total += out[i];
    }
    let inv = 1.0 / total;
    for v in &mut out {
        *v *= inv;
    }
    out
}

fn rmsnorm(x: &[f64]) -> Vec<f64> {
    let mut ms = 0.0;
    for &v in x {
        ms += v * v;
    }
    ms /= x.len() as f64;
    let scale = 1.0 / (ms + 1e-5).sqrt();
    let mut out = vec![0.0; x.len()];
    for i in 0..x.len() {
        out[i] = x[i] * scale;
    }
    out
}

struct Model {
    wte: Vec<f64>,
    wpe: Vec<f64>,
    lm_head: Vec<f64>,
    wq: Vec<Vec<f64>>,
    wk: Vec<Vec<f64>>,
    wv: Vec<Vec<f64>>,
    wo: Vec<Vec<f64>>,
    fc1: Vec<Vec<f64>>,
    fc2: Vec<Vec<f64>>,
}

impl Model {
    fn new(seed: u32) -> Self {
        let mut rng = Rng::new(seed);
        let wte = make_matrix(VOCAB_SIZE, N_EMBD, &mut rng);
        let wpe = make_matrix(BLOCK_SIZE, N_EMBD, &mut rng);
        let lm_head = make_matrix(VOCAB_SIZE, N_EMBD, &mut rng);

        let mut wq = Vec::with_capacity(N_LAYER);
        let mut wk = Vec::with_capacity(N_LAYER);
        let mut wv = Vec::with_capacity(N_LAYER);
        let mut wo = Vec::with_capacity(N_LAYER);
        let mut fc1 = Vec::with_capacity(N_LAYER);
        let mut fc2 = Vec::with_capacity(N_LAYER);

        for _ in 0..N_LAYER {
            wq.push(make_matrix(N_EMBD, N_EMBD, &mut rng));
            wk.push(make_matrix(N_EMBD, N_EMBD, &mut rng));
            wv.push(make_matrix(N_EMBD, N_EMBD, &mut rng));
            wo.push(make_matrix(N_EMBD, N_EMBD, &mut rng));
            fc1.push(make_matrix(MLP_DIM, N_EMBD, &mut rng));
            fc2.push(make_matrix(N_EMBD, MLP_DIM, &mut rng));
        }

        Self {
            wte,
            wpe,
            lm_head,
            wq,
            wk,
            wv,
            wo,
            fc1,
            fc2,
        }
    }

    fn gpt_step(
        &self,
        token_id: usize,
        pos_id: usize,
        keys: &mut [Vec<Vec<f64>>],
        values: &mut [Vec<Vec<f64>>],
    ) -> Vec<f64> {
        let base_tok = token_id * N_EMBD;
        let base_pos = pos_id * N_EMBD;
        let mut x = vec![0.0; N_EMBD];
        for i in 0..N_EMBD {
            x[i] = self.wte[base_tok + i] + self.wpe[base_pos + i];
        }
        x = rmsnorm(&x);

        for li in 0..N_LAYER {
            let x_res = x.clone();
            let x_norm = rmsnorm(&x);
            let q = linear(&x_norm, &self.wq[li], N_EMBD, N_EMBD);
            let k = linear(&x_norm, &self.wk[li], N_EMBD, N_EMBD);
            let v = linear(&x_norm, &self.wv[li], N_EMBD, N_EMBD);
            keys[li].push(k);
            values[li].push(v);

            let mut x_attn = vec![0.0; N_EMBD];
            let tlen = keys[li].len();
            for h in 0..N_HEAD {
                let hs = h * HEAD_DIM;
                let mut logits = vec![0.0; tlen];
                for (t, logit) in logits.iter_mut().enumerate().take(tlen) {
                    let mut dot = 0.0;
                    for j in 0..HEAD_DIM {
                        dot += q[hs + j] * keys[li][t][hs + j];
                    }
                    *logit = dot / (HEAD_DIM as f64).sqrt();
                }
                let weights = softmax(&logits);
                for j in 0..HEAD_DIM {
                    let idx = hs + j;
                    let mut s = 0.0;
                    for (t, &w) in weights.iter().enumerate().take(tlen) {
                        s += w * values[li][t][idx];
                    }
                    x_attn[idx] = s;
                }
            }

            let x_proj = linear(&x_attn, &self.wo[li], N_EMBD, N_EMBD);
            x = vec![0.0; N_EMBD];
            for i in 0..N_EMBD {
                x[i] = x_proj[i] + x_res[i];
            }

            let x_res2 = x.clone();
            let x_norm2 = rmsnorm(&x);
            let mut x_mlp = linear(&x_norm2, &self.fc1[li], MLP_DIM, N_EMBD);
            for v in &mut x_mlp {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
            x_mlp = linear(&x_mlp, &self.fc2[li], N_EMBD, MLP_DIM);
            x = vec![0.0; N_EMBD];
            for i in 0..N_EMBD {
                x[i] = x_mlp[i] + x_res2[i];
            }
        }

        linear(&x, &self.lm_head, VOCAB_SIZE, N_EMBD)
    }
}

fn parse_arg(name: &str, default_value: usize) -> usize {
    let prefix = format!("{}=", name);
    for a in env::args().skip(1) {
        if a.starts_with(&prefix) {
            if let Ok(v) = a[prefix.len()..].parse::<usize>() {
                return v;
            }
        }
    }
    default_value
}

fn parse_str_arg(name: &str, default_value: &str) -> String {
    let prefix = format!("{}=", name);
    for a in env::args().skip(1) {
        if a.starts_with(&prefix) {
            return a[prefix.len()..].to_string();
        }
    }
    default_value.to_string()
}

fn load_small_dataset(path: &str) -> Vec<String> {
    let content = fs::read_to_string(path).expect("failed to read dataset file");
    let mut docs = Vec::new();
    for line in content.lines() {
        let clean: String = line
            .chars()
            .filter_map(|c| {
                if c.is_ascii_alphabetic() {
                    Some(c.to_ascii_lowercase())
                } else {
                    None
                }
            })
            .collect();
        if !clean.is_empty() {
            docs.push(clean);
        }
    }
    assert!(!docs.is_empty(), "no valid docs in dataset");
    docs
}

fn main() {
    let steps = parse_arg("--steps", 120);
    let seed = parse_arg("--seed", 42);
    let mode = parse_str_arg("--mode", "synthetic");
    let dataset_path = parse_str_arg("--dataset", "small_names.txt");

    let model = Model::new(seed as u32);
    let mut checksum = 0.0;

    let t0 = Instant::now();
    if mode == "synthetic" {
        let mut token = seed % VOCAB_SIZE;
        for step in 0..steps {
            let mut keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); N_LAYER];
            let mut values: Vec<Vec<Vec<f64>>> = vec![Vec::new(); N_LAYER];

            for pos in 0..BLOCK_SIZE {
                let logits = model.gpt_step(token, pos, &mut keys, &mut values);
                let probs = softmax(&logits);

                let target = (token + step + pos + 1) % VOCAB_SIZE;
                let p = probs[target].max(1e-12);
                checksum += -p.ln();

                let mut best_idx = 0usize;
                let mut best_val = logits[0];
                for (i, &v) in logits.iter().enumerate().take(VOCAB_SIZE).skip(1) {
                    if v > best_val {
                        best_val = v;
                        best_idx = i;
                    }
                }
                token = best_idx;
                checksum += best_val * 1e-3;
            }
        }
    } else if mode == "dataset" {
        let docs = load_small_dataset(&dataset_path);
        for step in 0..steps {
            let doc = &docs[step % docs.len()];
            let mut tokens: Vec<usize> = Vec::with_capacity(doc.len() + 2);
            tokens.push(BOS_DATASET);
            for c in doc.chars() {
                tokens.push((c as u8 - b'a') as usize);
            }
            tokens.push(BOS_DATASET);

            let n = BLOCK_SIZE.min(tokens.len() - 1);
            let mut keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); N_LAYER];
            let mut values: Vec<Vec<Vec<f64>>> = vec![Vec::new(); N_LAYER];

            for pos in 0..n {
                let token = tokens[pos];
                let target = tokens[pos + 1];
                let logits = model.gpt_step(token, pos, &mut keys, &mut values);
                let probs = softmax(&logits);
                let p = probs[target].max(1e-12);
                checksum += -p.ln();
                checksum += logits[target] * 1e-3;
            }
        }
    } else {
        panic!("unknown mode: {}", mode);
    }
    let elapsed = t0.elapsed().as_secs_f64();

    println!(
        "lang=rust steps={} elapsed_sec={:.6} checksum={:.6}",
        steps, elapsed, checksum
    );
}
