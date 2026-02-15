import math
import time
import argparse
from pathlib import Path


class RNG:
    __slots__ = ("state", "has_spare", "spare")

    def __init__(self, seed: int = 123456789):
        self.state = seed & 0xFFFFFFFF
        self.has_spare = False
        self.spare = 0.0

    def next_u32(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        self.state = x & 0xFFFFFFFF
        return self.state

    def next_f64(self) -> float:
        return (self.next_u32() + 1.0) / 4294967297.0

    def next_norm(self, std: float = 0.08) -> float:
        if self.has_spare:
            self.has_spare = False
            return self.spare * std
        u1 = self.next_f64()
        u2 = self.next_f64()
        r = math.sqrt(-2.0 * math.log(max(u1, 1e-12)))
        theta = 2.0 * math.pi * u2
        z0 = r * math.cos(theta)
        z1 = r * math.sin(theta)
        self.spare = z1
        self.has_spare = True
        return z0 * std


N_EMBD = 32
N_HEAD = 4
N_LAYER = 2
BLOCK_SIZE = 16
VOCAB_SIZE = 64
HEAD_DIM = N_EMBD // N_HEAD
MLP_DIM = 4 * N_EMBD
BOS_DATASET = 26


def make_matrix(rows: int, cols: int, rng: RNG):
    return [rng.next_norm() for _ in range(rows * cols)]


def linear(x, w, out_dim: int, in_dim: int):
    out = [0.0] * out_dim
    for o in range(out_dim):
        base = o * in_dim
        s = 0.0
        for i in range(in_dim):
            s += w[base + i] * x[i]
        out[o] = s
    return out


def softmax(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    inv = 1.0 / total
    return [e * inv for e in exps]


def rmsnorm(x):
    ms = 0.0
    for v in x:
        ms += v * v
    ms /= len(x)
    scale = 1.0 / math.sqrt(ms + 1e-5)
    return [v * scale for v in x]


class Model:
    def __init__(self, seed: int):
        rng = RNG(seed)
        self.wte = make_matrix(VOCAB_SIZE, N_EMBD, rng)
        self.wpe = make_matrix(BLOCK_SIZE, N_EMBD, rng)
        self.lm_head = make_matrix(VOCAB_SIZE, N_EMBD, rng)
        self.wq = [make_matrix(N_EMBD, N_EMBD, rng) for _ in range(N_LAYER)]
        self.wk = [make_matrix(N_EMBD, N_EMBD, rng) for _ in range(N_LAYER)]
        self.wv = [make_matrix(N_EMBD, N_EMBD, rng) for _ in range(N_LAYER)]
        self.wo = [make_matrix(N_EMBD, N_EMBD, rng) for _ in range(N_LAYER)]
        self.fc1 = [make_matrix(MLP_DIM, N_EMBD, rng) for _ in range(N_LAYER)]
        self.fc2 = [make_matrix(N_EMBD, MLP_DIM, rng) for _ in range(N_LAYER)]

    def gpt_step(self, token_id, pos_id, keys, values):
        base_tok = token_id * N_EMBD
        base_pos = pos_id * N_EMBD
        x = [self.wte[base_tok + i] + self.wpe[base_pos + i] for i in range(N_EMBD)]
        x = rmsnorm(x)

        for li in range(N_LAYER):
            x_res = x
            x_norm = rmsnorm(x)
            q = linear(x_norm, self.wq[li], N_EMBD, N_EMBD)
            k = linear(x_norm, self.wk[li], N_EMBD, N_EMBD)
            v = linear(x_norm, self.wv[li], N_EMBD, N_EMBD)
            keys[li].append(k)
            values[li].append(v)

            x_attn = [0.0] * N_EMBD
            tlen = len(keys[li])
            for h in range(N_HEAD):
                hs = h * HEAD_DIM
                logits = [0.0] * tlen
                for t in range(tlen):
                    dot = 0.0
                    kt = keys[li][t]
                    for j in range(HEAD_DIM):
                        dot += q[hs + j] * kt[hs + j]
                    logits[t] = dot / math.sqrt(HEAD_DIM)
                weights = softmax(logits)

                for j in range(HEAD_DIM):
                    s = 0.0
                    idx = hs + j
                    for t in range(tlen):
                        s += weights[t] * values[li][t][idx]
                    x_attn[idx] = s

            x_proj = linear(x_attn, self.wo[li], N_EMBD, N_EMBD)
            x = [x_proj[i] + x_res[i] for i in range(N_EMBD)]

            x_res = x
            x_norm = rmsnorm(x)
            x_mlp = linear(x_norm, self.fc1[li], MLP_DIM, N_EMBD)
            x_mlp = [0.0 if v < 0.0 else v for v in x_mlp]
            x_mlp = linear(x_mlp, self.fc2[li], N_EMBD, MLP_DIM)
            x = [x_mlp[i] + x_res[i] for i in range(N_EMBD)]

        logits = linear(x, self.lm_head, VOCAB_SIZE, N_EMBD)
        return logits


def load_small_dataset(dataset_path: str):
    docs = []
    path = Path(dataset_path)
    for line in path.read_text().splitlines():
        line = "".join(ch for ch in line.strip().lower() if "a" <= ch <= "z")
        if line:
            docs.append(line)
    if not docs:
        raise RuntimeError(f"No valid docs in dataset: {dataset_path}")
    return docs


def run_benchmark(steps: int, seed: int, mode: str, dataset_path: str):
    model = Model(seed)
    checksum = 0.0
    start = time.perf_counter()

    if mode == "synthetic":
        token = seed % VOCAB_SIZE
        for step in range(steps):
            keys = [[] for _ in range(N_LAYER)]
            values = [[] for _ in range(N_LAYER)]
            for pos in range(BLOCK_SIZE):
                logits = model.gpt_step(token, pos, keys, values)
                probs = softmax(logits)

                target = (token + step + pos + 1) % VOCAB_SIZE
                p = max(probs[target], 1e-12)
                checksum += -math.log(p)

                best_idx = 0
                best_val = logits[0]
                for i in range(1, VOCAB_SIZE):
                    if logits[i] > best_val:
                        best_val = logits[i]
                        best_idx = i
                token = best_idx
                checksum += best_val * 1e-3
    elif mode == "dataset":
        docs = load_small_dataset(dataset_path)
        for step in range(steps):
            doc = docs[step % len(docs)]
            tokens = [BOS_DATASET] + [ord(ch) - ord("a") for ch in doc] + [BOS_DATASET]
            n = min(BLOCK_SIZE, len(tokens) - 1)

            keys = [[] for _ in range(N_LAYER)]
            values = [[] for _ in range(N_LAYER)]
            for pos in range(n):
                token = tokens[pos]
                target = tokens[pos + 1]
                logits = model.gpt_step(token, pos, keys, values)
                probs = softmax(logits)
                p = max(probs[target], 1e-12)
                checksum += -math.log(p)
                checksum += logits[target] * 1e-3
    else:
        raise RuntimeError(f"Unknown mode: {mode}")

    elapsed = time.perf_counter() - start
    print(f"lang=python steps={steps} elapsed_sec={elapsed:.6f} checksum={checksum:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["synthetic", "dataset"], default="synthetic")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(__file__).resolve().parent / "small_names.txt"),
    )
    args = parser.parse_args()
    run_benchmark(args.steps, args.seed, args.mode, args.dataset)


if __name__ == "__main__":
    main()
