#include <math.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_EMBD 32
#define N_HEAD 4
#define N_LAYER 2
#define BLOCK_SIZE 16
#define VOCAB_SIZE 64
#define BOS_DATASET 26
#define HEAD_DIM (N_EMBD / N_HEAD)
#define MLP_DIM (4 * N_EMBD)

typedef struct {
    uint32_t state;
    int has_spare;
    double spare;
} RNG;

typedef struct {
    double *wte;
    double *wpe;
    double *lm_head;
    double *wq[N_LAYER];
    double *wk[N_LAYER];
    double *wv[N_LAYER];
    double *wo[N_LAYER];
    double *fc1[N_LAYER];
    double *fc2[N_LAYER];
} Model;

typedef struct {
    char **docs;
    int count;
} Dataset;

static uint32_t rng_next_u32(RNG *rng) {
    uint32_t x = rng->state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng->state = x;
    return x;
}

static double rng_next_f64(RNG *rng) {
    return ((double)rng_next_u32(rng) + 1.0) / 4294967297.0;
}

static double rng_next_norm(RNG *rng, double std) {
    if (rng->has_spare) {
        rng->has_spare = 0;
        return rng->spare * std;
    }
    double u1 = rng_next_f64(rng);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_next_f64(rng);
    double r = sqrt(-2.0 * log(u1));
    double theta = 2.0 * M_PI * u2;
    double z0 = r * cos(theta);
    double z1 = r * sin(theta);
    rng->spare = z1;
    rng->has_spare = 1;
    return z0 * std;
}

static double *make_matrix(int rows, int cols, RNG *rng) {
    size_t n = (size_t)rows * (size_t)cols;
    double *out = (double *)malloc(n * sizeof(double));
    if (!out) {
        fprintf(stderr, "allocation failed\n");
        exit(1);
    }
    for (size_t i = 0; i < n; i++) out[i] = rng_next_norm(rng, 0.08);
    return out;
}

static void linear(const double *x, const double *w, int out_dim, int in_dim, double *out) {
    for (int o = 0; o < out_dim; o++) {
        int base = o * in_dim;
        double s = 0.0;
        for (int i = 0; i < in_dim; i++) s += w[base + i] * x[i];
        out[o] = s;
    }
}

static void softmax(const double *logits, int n, double *out) {
    double m = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > m) m = logits[i];
    }
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        out[i] = exp(logits[i] - m);
        total += out[i];
    }
    double inv = 1.0 / total;
    for (int i = 0; i < n; i++) out[i] *= inv;
}

static void rmsnorm(const double *x, int n, double *out) {
    double ms = 0.0;
    for (int i = 0; i < n; i++) ms += x[i] * x[i];
    ms /= (double)n;
    double scale = 1.0 / sqrt(ms + 1e-5);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

static size_t kv_index(int li, int t, int j) {
    return ((size_t)li * BLOCK_SIZE + (size_t)t) * N_EMBD + (size_t)j;
}

static void init_model(Model *m, uint32_t seed) {
    RNG rng = {seed, 0, 0.0};
    m->wte = make_matrix(VOCAB_SIZE, N_EMBD, &rng);
    m->wpe = make_matrix(BLOCK_SIZE, N_EMBD, &rng);
    m->lm_head = make_matrix(VOCAB_SIZE, N_EMBD, &rng);
    for (int li = 0; li < N_LAYER; li++) {
        m->wq[li] = make_matrix(N_EMBD, N_EMBD, &rng);
        m->wk[li] = make_matrix(N_EMBD, N_EMBD, &rng);
        m->wv[li] = make_matrix(N_EMBD, N_EMBD, &rng);
        m->wo[li] = make_matrix(N_EMBD, N_EMBD, &rng);
        m->fc1[li] = make_matrix(MLP_DIM, N_EMBD, &rng);
        m->fc2[li] = make_matrix(N_EMBD, MLP_DIM, &rng);
    }
}

static void free_model(Model *m) {
    free(m->wte);
    free(m->wpe);
    free(m->lm_head);
    for (int li = 0; li < N_LAYER; li++) {
        free(m->wq[li]);
        free(m->wk[li]);
        free(m->wv[li]);
        free(m->wo[li]);
        free(m->fc1[li]);
        free(m->fc2[li]);
    }
}

static void gpt_step(const Model *m, int token_id, int pos_id, double *keys, double *values, int tlen,
                     double *logits_out) {
    double x[N_EMBD], x_norm[N_EMBD], x_res[N_EMBD];
    int base_tok = token_id * N_EMBD;
    int base_pos = pos_id * N_EMBD;
    for (int i = 0; i < N_EMBD; i++) x[i] = m->wte[base_tok + i] + m->wpe[base_pos + i];
    rmsnorm(x, N_EMBD, x);

    for (int li = 0; li < N_LAYER; li++) {
        double q[N_EMBD], k[N_EMBD], v[N_EMBD], x_attn[N_EMBD], x_proj[N_EMBD];
        double x_mlp[MLP_DIM], x_mlp_out[N_EMBD];

        memcpy(x_res, x, sizeof(double) * N_EMBD);
        rmsnorm(x, N_EMBD, x_norm);
        linear(x_norm, m->wq[li], N_EMBD, N_EMBD, q);
        linear(x_norm, m->wk[li], N_EMBD, N_EMBD, k);
        linear(x_norm, m->wv[li], N_EMBD, N_EMBD, v);

        int t = tlen - 1;
        for (int j = 0; j < N_EMBD; j++) {
            keys[kv_index(li, t, j)] = k[j];
            values[kv_index(li, t, j)] = v[j];
        }

        for (int i = 0; i < N_EMBD; i++) x_attn[i] = 0.0;

        for (int h = 0; h < N_HEAD; h++) {
            int hs = h * HEAD_DIM;
            double attn_logits[BLOCK_SIZE], attn_weights[BLOCK_SIZE];
            for (int tt = 0; tt < tlen; tt++) {
                double dot = 0.0;
                for (int j = 0; j < HEAD_DIM; j++) {
                    dot += q[hs + j] * keys[kv_index(li, tt, hs + j)];
                }
                attn_logits[tt] = dot / sqrt((double)HEAD_DIM);
            }
            softmax(attn_logits, tlen, attn_weights);
            for (int j = 0; j < HEAD_DIM; j++) {
                int idx = hs + j;
                double s = 0.0;
                for (int tt = 0; tt < tlen; tt++) {
                    s += attn_weights[tt] * values[kv_index(li, tt, idx)];
                }
                x_attn[idx] = s;
            }
        }

        linear(x_attn, m->wo[li], N_EMBD, N_EMBD, x_proj);
        for (int i = 0; i < N_EMBD; i++) x[i] = x_proj[i] + x_res[i];

        memcpy(x_res, x, sizeof(double) * N_EMBD);
        rmsnorm(x, N_EMBD, x_norm);
        linear(x_norm, m->fc1[li], MLP_DIM, N_EMBD, x_mlp);
        for (int i = 0; i < MLP_DIM; i++) {
            if (x_mlp[i] < 0.0) x_mlp[i] = 0.0;
        }
        linear(x_mlp, m->fc2[li], N_EMBD, MLP_DIM, x_mlp_out);
        for (int i = 0; i < N_EMBD; i++) x[i] = x_mlp_out[i] + x_res[i];
    }

    linear(x, m->lm_head, VOCAB_SIZE, N_EMBD, logits_out);
}

static int parse_arg(int argc, char **argv, const char *prefix, int default_value) {
    size_t plen = strlen(prefix);
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], prefix, plen) == 0) return atoi(argv[i] + plen);
    }
    return default_value;
}

static const char *parse_str_arg(int argc, char **argv, const char *prefix, const char *default_value) {
    size_t plen = strlen(prefix);
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], prefix, plen) == 0) return argv[i] + plen;
    }
    return default_value;
}

static void free_dataset(Dataset *dataset) {
    if (!dataset->docs) return;
    for (int i = 0; i < dataset->count; i++) free(dataset->docs[i]);
    free(dataset->docs);
    dataset->docs = NULL;
    dataset->count = 0;
}

static int load_small_dataset(const char *dataset_path, Dataset *dataset) {
    FILE *f = fopen(dataset_path, "r");
    if (!f) return 0;

    int cap = 64;
    dataset->docs = (char **)malloc((size_t)cap * sizeof(char *));
    dataset->count = 0;
    if (!dataset->docs) {
        fclose(f);
        return 0;
    }

    char line[256];
    while (fgets(line, sizeof(line), f)) {
        char clean[256];
        int n = 0;
        for (int i = 0; line[i] != '\0'; i++) {
            unsigned char ch = (unsigned char)line[i];
            if (isalpha(ch)) {
                char lc = (char)tolower(ch);
                if (lc >= 'a' && lc <= 'z') clean[n++] = lc;
            }
        }
        if (n == 0) continue;
        clean[n] = '\0';

        if (dataset->count == cap) {
            cap *= 2;
            char **next = (char **)realloc(dataset->docs, (size_t)cap * sizeof(char *));
            if (!next) {
                fclose(f);
                free_dataset(dataset);
                return 0;
            }
            dataset->docs = next;
        }
        dataset->docs[dataset->count] = strdup(clean);
        if (!dataset->docs[dataset->count]) {
            fclose(f);
            free_dataset(dataset);
            return 0;
        }
        dataset->count += 1;
    }
    fclose(f);
    return dataset->count > 0;
}

int main(int argc, char **argv) {
    int steps = parse_arg(argc, argv, "--steps=", 120);
    int seed = parse_arg(argc, argv, "--seed=", 42);
    const char *mode = parse_str_arg(argc, argv, "--mode=", "synthetic");
    const char *dataset_path = parse_str_arg(argc, argv, "--dataset=", "small_names.txt");

    Model model;
    init_model(&model, (uint32_t)seed);

    double checksum = 0.0;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    if (strcmp(mode, "synthetic") == 0) {
        int token = seed % VOCAB_SIZE;
        for (int step = 0; step < steps; step++) {
            double keys[N_LAYER * BLOCK_SIZE * N_EMBD];
            double values[N_LAYER * BLOCK_SIZE * N_EMBD];
            memset(keys, 0, sizeof(keys));
            memset(values, 0, sizeof(values));

            for (int pos = 0; pos < BLOCK_SIZE; pos++) {
                double logits[VOCAB_SIZE], probs[VOCAB_SIZE];
                gpt_step(&model, token, pos, keys, values, pos + 1, logits);
                softmax(logits, VOCAB_SIZE, probs);

                int target = (token + step + pos + 1) % VOCAB_SIZE;
                double p = probs[target];
                if (p < 1e-12) p = 1e-12;
                checksum += -log(p);

                int best_idx = 0;
                double best_val = logits[0];
                for (int i = 1; i < VOCAB_SIZE; i++) {
                    if (logits[i] > best_val) {
                        best_val = logits[i];
                        best_idx = i;
                    }
                }
                token = best_idx;
                checksum += best_val * 1e-3;
            }
        }
    } else if (strcmp(mode, "dataset") == 0) {
        Dataset dataset = {0};
        if (!load_small_dataset(dataset_path, &dataset)) {
            fprintf(stderr, "failed to load dataset: %s\n", dataset_path);
            free_model(&model);
            return 1;
        }

        for (int step = 0; step < steps; step++) {
            const char *doc = dataset.docs[step % dataset.count];
            int doc_len = (int)strlen(doc);
            int tokens[258];
            int token_len = 0;
            tokens[token_len++] = BOS_DATASET;
            for (int i = 0; i < doc_len && token_len < 257; i++) {
                tokens[token_len++] = (int)(doc[i] - 'a');
            }
            tokens[token_len++] = BOS_DATASET;
            int n = token_len - 1;
            if (n > BLOCK_SIZE) n = BLOCK_SIZE;

            double keys[N_LAYER * BLOCK_SIZE * N_EMBD];
            double values[N_LAYER * BLOCK_SIZE * N_EMBD];
            memset(keys, 0, sizeof(keys));
            memset(values, 0, sizeof(values));

            for (int pos = 0; pos < n; pos++) {
                int token = tokens[pos];
                int target = tokens[pos + 1];
                double logits[VOCAB_SIZE], probs[VOCAB_SIZE];
                gpt_step(&model, token, pos, keys, values, pos + 1, logits);
                softmax(logits, VOCAB_SIZE, probs);
                double p = probs[target];
                if (p < 1e-12) p = 1e-12;
                checksum += -log(p);
                checksum += logits[target] * 1e-3;
            }
        }

        free_dataset(&dataset);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        free_model(&model);
        return 1;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    printf("lang=c steps=%d elapsed_sec=%.6f checksum=%.6f\n", steps, elapsed, checksum);

    free_model(&model);
    return 0;
}
