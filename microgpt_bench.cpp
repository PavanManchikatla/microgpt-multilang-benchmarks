#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

namespace {

constexpr int N_EMBD = 32;
constexpr int N_HEAD = 4;
constexpr int N_LAYER = 2;
constexpr int BLOCK_SIZE = 16;
constexpr int VOCAB_SIZE = 64;
constexpr int BOS_DATASET = 26;
constexpr int HEAD_DIM = N_EMBD / N_HEAD;
constexpr int MLP_DIM = 4 * N_EMBD;

struct RNG {
  uint32_t state;
  bool has_spare;
  double spare;

  explicit RNG(uint32_t seed) : state(seed), has_spare(false), spare(0.0) {}

  uint32_t next_u32() {
    uint32_t x = state;
    x ^= (x << 13);
    x ^= (x >> 17);
    x ^= (x << 5);
    state = x;
    return state;
  }

  double next_f64() { return (static_cast<double>(next_u32()) + 1.0) / 4294967297.0; }

  double next_norm(double std = 0.08) {
    if (has_spare) {
      has_spare = false;
      return spare * std;
    }
    double u1 = std::max(next_f64(), 1e-12);
    double u2 = next_f64();
    double r = std::sqrt(-2.0 * std::log(u1));
    double theta = 2.0 * M_PI * u2;
    double z0 = r * std::cos(theta);
    double z1 = r * std::sin(theta);
    spare = z1;
    has_spare = true;
    return z0 * std;
  }
};

std::vector<double> make_matrix(int rows, int cols, RNG &rng) {
  std::vector<double> out(rows * cols);
  for (double &v : out) v = rng.next_norm();
  return out;
}

std::vector<double> linear(const std::vector<double> &x, const std::vector<double> &w, int out_dim,
                           int in_dim) {
  std::vector<double> out(out_dim, 0.0);
  for (int o = 0; o < out_dim; ++o) {
    int base = o * in_dim;
    double s = 0.0;
    for (int i = 0; i < in_dim; ++i) s += w[base + i] * x[i];
    out[o] = s;
  }
  return out;
}

std::vector<double> softmax(const std::vector<double> &logits) {
  double m = logits[0];
  for (double v : logits) m = std::max(m, v);
  std::vector<double> exps(logits.size());
  double total = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    exps[i] = std::exp(logits[i] - m);
    total += exps[i];
  }
  double inv = 1.0 / total;
  for (double &v : exps) v *= inv;
  return exps;
}

std::vector<double> rmsnorm(const std::vector<double> &x) {
  double ms = 0.0;
  for (double v : x) ms += v * v;
  ms /= static_cast<double>(x.size());
  double scale = 1.0 / std::sqrt(ms + 1e-5);
  std::vector<double> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * scale;
  return out;
}

struct Model {
  std::vector<double> wte;
  std::vector<double> wpe;
  std::vector<double> lm_head;
  std::vector<std::vector<double>> wq;
  std::vector<std::vector<double>> wk;
  std::vector<std::vector<double>> wv;
  std::vector<std::vector<double>> wo;
  std::vector<std::vector<double>> fc1;
  std::vector<std::vector<double>> fc2;

  explicit Model(uint32_t seed)
      : wq(N_LAYER), wk(N_LAYER), wv(N_LAYER), wo(N_LAYER), fc1(N_LAYER), fc2(N_LAYER) {
    RNG rng(seed);
    wte = make_matrix(VOCAB_SIZE, N_EMBD, rng);
    wpe = make_matrix(BLOCK_SIZE, N_EMBD, rng);
    lm_head = make_matrix(VOCAB_SIZE, N_EMBD, rng);
    for (int li = 0; li < N_LAYER; ++li) {
      wq[li] = make_matrix(N_EMBD, N_EMBD, rng);
      wk[li] = make_matrix(N_EMBD, N_EMBD, rng);
      wv[li] = make_matrix(N_EMBD, N_EMBD, rng);
      wo[li] = make_matrix(N_EMBD, N_EMBD, rng);
      fc1[li] = make_matrix(MLP_DIM, N_EMBD, rng);
      fc2[li] = make_matrix(N_EMBD, MLP_DIM, rng);
    }
  }

  std::vector<double> gpt_step(
      int token_id, int pos_id,
      std::vector<std::vector<std::vector<double>>> &keys,
      std::vector<std::vector<std::vector<double>>> &values) const {
    int base_tok = token_id * N_EMBD;
    int base_pos = pos_id * N_EMBD;
    std::vector<double> x(N_EMBD);
    for (int i = 0; i < N_EMBD; ++i) x[i] = wte[base_tok + i] + wpe[base_pos + i];
    x = rmsnorm(x);

    for (int li = 0; li < N_LAYER; ++li) {
      std::vector<double> x_res = x;
      std::vector<double> x_norm = rmsnorm(x);
      std::vector<double> q = linear(x_norm, wq[li], N_EMBD, N_EMBD);
      std::vector<double> k = linear(x_norm, wk[li], N_EMBD, N_EMBD);
      std::vector<double> v = linear(x_norm, wv[li], N_EMBD, N_EMBD);
      keys[li].push_back(k);
      values[li].push_back(v);

      std::vector<double> x_attn(N_EMBD, 0.0);
      int tlen = static_cast<int>(keys[li].size());
      for (int h = 0; h < N_HEAD; ++h) {
        int hs = h * HEAD_DIM;
        std::vector<double> logits(tlen, 0.0);
        for (int t = 0; t < tlen; ++t) {
          double dot = 0.0;
          for (int j = 0; j < HEAD_DIM; ++j) dot += q[hs + j] * keys[li][t][hs + j];
          logits[t] = dot / std::sqrt(static_cast<double>(HEAD_DIM));
        }
        std::vector<double> weights = softmax(logits);
        for (int j = 0; j < HEAD_DIM; ++j) {
          int idx = hs + j;
          double s = 0.0;
          for (int t = 0; t < tlen; ++t) s += weights[t] * values[li][t][idx];
          x_attn[idx] = s;
        }
      }

      std::vector<double> x_proj = linear(x_attn, wo[li], N_EMBD, N_EMBD);
      for (int i = 0; i < N_EMBD; ++i) x[i] = x_proj[i] + x_res[i];

      x_res = x;
      x_norm = rmsnorm(x);
      std::vector<double> x_mlp = linear(x_norm, fc1[li], MLP_DIM, N_EMBD);
      for (double &vv : x_mlp)
        if (vv < 0.0) vv = 0.0;
      x_mlp = linear(x_mlp, fc2[li], N_EMBD, MLP_DIM);
      for (int i = 0; i < N_EMBD; ++i) x[i] = x_mlp[i] + x_res[i];
    }

    return linear(x, lm_head, VOCAB_SIZE, N_EMBD);
  }
};

int parse_int_arg(const char *arg, const std::string &prefix, int default_value) {
  std::string s(arg);
  if (s.rfind(prefix, 0) == 0) {
    return std::stoi(s.substr(prefix.size()));
  }
  return default_value;
}

std::vector<std::string> load_small_dataset(const std::string &dataset_path) {
  std::ifstream in(dataset_path);
  if (!in) {
    throw std::runtime_error("Failed to open dataset: " + dataset_path);
  }
  std::vector<std::string> docs;
  std::string line;
  while (std::getline(in, line)) {
    std::string clean;
    clean.reserve(line.size());
    for (unsigned char ch : line) {
      if (std::isalpha(ch)) {
        char lc = static_cast<char>(std::tolower(ch));
        if (lc >= 'a' && lc <= 'z') clean.push_back(lc);
      }
    }
    if (!clean.empty()) docs.push_back(clean);
  }
  if (docs.empty()) {
    throw std::runtime_error("No valid docs in dataset: " + dataset_path);
  }
  return docs;
}

}  // namespace

int main(int argc, char **argv) {
  int steps = 120;
  int seed = 42;
  std::string mode = "synthetic";
  std::string dataset_path = "small_names.txt";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--steps=", 0) == 0) steps = std::stoi(a.substr(8));
    if (a.rfind("--seed=", 0) == 0) seed = std::stoi(a.substr(7));
    if (a.rfind("--mode=", 0) == 0) mode = a.substr(7);
    if (a.rfind("--dataset=", 0) == 0) dataset_path = a.substr(10);
  }

  Model model(static_cast<uint32_t>(seed));
  double checksum = 0.0;

  auto t0 = std::chrono::steady_clock::now();
  if (mode == "synthetic") {
    int token = seed % VOCAB_SIZE;
    for (int step = 0; step < steps; ++step) {
      std::vector<std::vector<std::vector<double>>> keys(N_LAYER);
      std::vector<std::vector<std::vector<double>>> values(N_LAYER);
      for (int pos = 0; pos < BLOCK_SIZE; ++pos) {
        std::vector<double> logits = model.gpt_step(token, pos, keys, values);
        std::vector<double> probs = softmax(logits);

        int target = (token + step + pos + 1) % VOCAB_SIZE;
        double p = std::max(probs[target], 1e-12);
        checksum += -std::log(p);

        int best_idx = 0;
        double best_val = logits[0];
        for (int i = 1; i < VOCAB_SIZE; ++i) {
          if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
          }
        }
        token = best_idx;
        checksum += best_val * 1e-3;
      }
    }
  } else if (mode == "dataset") {
    const std::vector<std::string> docs = load_small_dataset(dataset_path);
    for (int step = 0; step < steps; ++step) {
      const std::string &doc = docs[step % docs.size()];
      std::vector<int> tokens;
      tokens.reserve(doc.size() + 2);
      tokens.push_back(BOS_DATASET);
      for (char c : doc) tokens.push_back(static_cast<int>(c - 'a'));
      tokens.push_back(BOS_DATASET);
      int n = std::min(BLOCK_SIZE, static_cast<int>(tokens.size()) - 1);

      std::vector<std::vector<std::vector<double>>> keys(N_LAYER);
      std::vector<std::vector<std::vector<double>>> values(N_LAYER);
      for (int pos = 0; pos < n; ++pos) {
        int token = tokens[pos];
        int target = tokens[pos + 1];
        std::vector<double> logits = model.gpt_step(token, pos, keys, values);
        std::vector<double> probs = softmax(logits);
        double p = std::max(probs[target], 1e-12);
        checksum += -std::log(p);
        checksum += logits[target] * 1e-3;
      }
    }
  } else {
    throw std::runtime_error("Unknown mode: " + mode);
  }
  auto t1 = std::chrono::steady_clock::now();
  std::chrono::duration<double> dt = t1 - t0;

  std::cout << "lang=cpp steps=" << steps << " elapsed_sec=" << dt.count() << " checksum=" << checksum
            << "\n";
  return 0;
}
