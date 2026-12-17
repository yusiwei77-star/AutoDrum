/* Native C11 accelerator for bardecoder (macOS / Linux / Windows). */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define BAR_EXPORT __declspec(dllexport)
#define BAR_RESTRICT __restrict
#elif defined(_WIN32)
#define BAR_EXPORT __declspec(dllexport)
#define BAR_RESTRICT __restrict__
#else
#define BAR_EXPORT __attribute__((visibility("default")))
#define BAR_RESTRICT restrict
#endif

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static void sort_doubles(double *arr, int n) {
    if (n <= 1) {
        return;
    }
    if (n <= 32) {
        for (int i = 1; i < n; ++i) {
            double v = arr[i];
            int j = i - 1;
            while (j >= 0 && arr[j] > v) {
                arr[j + 1] = arr[j];
                --j;
            }
            arr[j + 1] = v;
        }
        return;
    }
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
}

static void sort_floats(float *arr, int n) {
    if (n <= 1) {
        return;
    }
    if (n <= 32) {
        for (int i = 1; i < n; ++i) {
            float v = arr[i];
            int j = i - 1;
            while (j >= 0 && arr[j] > v) {
                arr[j + 1] = arr[j];
                --j;
            }
            arr[j + 1] = v;
        }
        return;
    }
    qsort(arr, (size_t)n, sizeof(float), cmp_float);
}

static double median_inplace(double *a, int n) {
    if (n <= 0) {
        return 0.0;
    }
    sort_doubles(a, n);
    if (n & 1) {
        return a[n >> 1];
    }
    return 0.5 * (a[(n >> 1) - 1] + a[n >> 1]);
}

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline int64_t py_round(double x) {
    return (int64_t)nearbyint(x);
}

static inline uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static double med23_c(const double *vals, int lo, int hi) {
    int cnt = hi - lo;
    if (cnt <= 1) {
        return vals[lo];
    }
    if (cnt == 2) {
        return 0.5 * (vals[lo] + vals[lo + 1]);
    }
    double a = vals[lo];
    double b = vals[lo + 1];
    double c = vals[lo + 2];
    if (a > b) {
        double tmp = a;
        a = b;
        b = tmp;
    }
    if (b > c) {
        double tmp = b;
        b = c;
        c = tmp;
    }
    if (a > b) {
        double tmp = a;
        a = b;
        b = tmp;
    }
    return b;
}

static int repair_phase_excursions_c(double *out, int m) {
    if (m < 7) {
        return 0;
    }
    int n_durs = m - 1;
    double *durs = (double *)malloc((size_t)n_durs * sizeof(double));
    if (!durs) {
        return -1;
    }
    for (int idx = 0; idx < n_durs; ++idx) {
        durs[idx] = out[idx + 1] - out[idx];
    }

    int a = 2;
    while (a + 4 <= n_durs) {
        int l_lo = a >= 3 ? (a - 3) : 0;
        double t_left = med23_c(durs, l_lo, a);
        if (t_left <= 0.0 ||
            fabs(durs[a - 1] - t_left) > 0.04 * t_left ||
            fabs(durs[a - 2] - t_left) > 0.04 * t_left) {
            ++a;
            continue;
        }

        int repaired = 0;
        for (int k = 2; k <= 6; ++k) {
            int b = a + k;
            if (b + 2 > n_durs) {
                break;
            }
            int r_hi = (b + 3 <= n_durs) ? (b + 3) : n_durs;
            double t_right = med23_c(durs, b, r_hi);
            if (t_right <= 0.0 ||
                fabs(durs[b] - t_right) > 0.04 * t_right ||
                fabs(durs[b + 1] - t_right) > 0.04 * t_right) {
                continue;
            }
            double t_ref = 0.5 * (t_left + t_right);
            if (fabs(t_left - t_right) > 0.03 * t_ref) {
                continue;
            }
            double span = out[b] - out[a];
            double cum_tol = 0.025 * t_ref;
            if (cum_tol > 0.035) {
                cum_tol = 0.035;
            }
            if (fabs(span - (double)k * t_ref) > cum_tol) {
                continue;
            }
            if (fabs(durs[a] - t_ref) <= 0.02 * t_ref ||
                fabs(durs[b - 1] - t_ref) <= 0.02 * t_ref) {
                continue;
            }

            double step = span / (double)k;
            double t0 = out[a];
            double max_dev = 0.0;
            for (int idx_m = 1; idx_m < k; ++idx_m) {
                double dev = fabs(out[a + idx_m] - (t0 + (double)idx_m * step));
                if (dev > max_dev) {
                    max_dev = dev;
                }
            }
            double dev_thr = 0.075 * t_ref;
            if (dev_thr < 0.080) {
                dev_thr = 0.080;
            }
            if (max_dev < dev_thr) {
                continue;
            }

            for (int idx_m = 1; idx_m < k; ++idx_m) {
                out[a + idx_m] = t0 + (double)idx_m * step;
            }
            for (int idx = a; idx < b; ++idx) {
                durs[idx] = out[idx + 1] - out[idx];
            }
            a = b;
            repaired = 1;
            break;
        }
        if (!repaired) {
            ++a;
        }
    }

    free(durs);
    return 0;
}

/* ==================================================================
 * Stage 1: Exact 2nd-order Viterbi DP
 * Return >= 0: count written to out_dbs; -1: invalid/OOM; -2: max_out too small.
 * ================================================================== */
BAR_EXPORT int decode_downbeats_dp_c(
    const double *raw_beats_in, int n_beats,
    const double *raw_dbs_in, int n_dbs,
    const double *db_logits, int n_logits,
    double fps, double total_seconds,
    double node_bias, double lam_tempo, double jump_cap, double lam_anchor,
    double *out_dbs, int max_out
) {
    if (n_beats < 0 || n_dbs < 0 || n_logits < 0 || max_out < 0 || fps <= 0.0) {
        return -1;
    }
    if ((n_beats > 0 && raw_beats_in == NULL) ||
        (n_dbs > 0 && raw_dbs_in == NULL) ||
        (n_logits > 0 && db_logits == NULL) ||
        (max_out > 0 && out_dbs == NULL)) {
        return -1;
    }

    double cutoff = total_seconds - 0.05;
    double *raw_beats = (double *)malloc((size_t)(n_beats > 0 ? n_beats : 1) * sizeof(double));
    double *raw_dbs = (double *)malloc((size_t)(n_dbs > 0 ? n_dbs : 1) * sizeof(double));
    double *valid_dbs = (double *)malloc((size_t)(n_dbs > 0 ? n_dbs : 1) * sizeof(double));
    if (!raw_beats || !raw_dbs || !valid_dbs) {
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return -1;
    }
    if (n_beats > 0) {
        memcpy(raw_beats, raw_beats_in, (size_t)n_beats * sizeof(double));
    }
    if (n_dbs > 0) {
        memcpy(raw_dbs, raw_dbs_in, (size_t)n_dbs * sizeof(double));
    }
    sort_doubles(raw_beats, n_beats);
    sort_doubles(raw_dbs, n_dbs);

    int n_vd = 0;
    for (int i = 0; i < n_dbs; ++i) {
        if (raw_dbs[i] >= 0.0 && raw_dbs[i] < cutoff) {
            valid_dbs[n_vd++] = raw_dbs[i];
        }
    }
    if (n_vd < 2) {
        int status = n_vd;
        if (n_vd > max_out) {
            status = -2;
        } else if (n_vd > 0) {
            memcpy(out_dbs, valid_dbs, (size_t)n_vd * sizeof(double));
        }
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return status;
    }

    double *valid_d = (double *)malloc((size_t)n_vd * sizeof(double));
    double *tmp_d = (double *)malloc((size_t)n_vd * sizeof(double));
    if (!valid_d || !tmp_d) {
        free(valid_d);
        free(tmp_d);
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return -1;
    }
    int n_d = 0;
    for (int i = 1; i < n_vd; ++i) {
        double d = valid_dbs[i] - valid_dbs[i - 1];
        if (d >= 0.5 && d <= 6.0) {
            valid_d[n_d++] = d;
        }
    }
    if (n_d == 0) {
        int status = n_vd;
        if (n_vd > max_out) {
            status = -2;
        } else {
            memcpy(out_dbs, valid_dbs, (size_t)n_vd * sizeof(double));
        }
        free(valid_d);
        free(tmp_d);
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return status;
    }

    memcpy(tmp_d, valid_d, (size_t)n_d * sizeof(double));
    double t_bar = median_inplace(tmp_d, n_d);
    int n_near = 0;
    for (int i = 0; i < n_d; ++i) {
        if (valid_d[i] >= 0.7 * t_bar && valid_d[i] <= 1.3 * t_bar) {
            tmp_d[n_near++] = valid_d[i];
        }
    }
    if (n_near >= 3) {
        t_bar = median_inplace(tmp_d, n_near);
    }
    free(tmp_d);
    free(valid_d);

    int n_all_cap = n_beats + n_dbs;
    double *cands = (double *)malloc((size_t)(n_all_cap > 0 ? n_all_cap : 1) * sizeof(double));
    double *probs = (double *)malloc((size_t)(n_all_cap > 0 ? n_all_cap : 1) * sizeof(double));
    if (!cands || !probs) {
        free(cands);
        free(probs);
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return -1;
    }

    int n = 0;
    int ib = 0;
    int id = 0;
    int db_scan = 0;
    int n_all = 0;
    while (ib < n_beats || id < n_dbs) {
        double t;
        if (id >= n_dbs || (ib < n_beats && raw_beats[ib] <= raw_dbs[id])) {
            t = raw_beats[ib++];
        } else {
            t = raw_dbs[id++];
        }
        if (t < 0.0 || t >= cutoff) {
            continue;
        }
        ++n_all;

        double prob;
        if (n_logits == 0) {
            while (db_scan < n_dbs && raw_dbs[db_scan] < t - 0.025) {
                ++db_scan;
            }
            int hit = (db_scan < n_dbs && fabs(raw_dbs[db_scan] - t) <= 0.025);
            prob = hit ? 0.8 : 0.05;
        } else {
            int64_t idx = py_round(t * fps);
            int64_t cidx = idx < 0 ? 0 : (idx >= n_logits ? n_logits - 1 : idx);
            int64_t lo = cidx - 1;
            if (lo < 0) {
                lo = 0;
            }
            int64_t hi = idx + 2;
            if (hi < lo + 1) {
                hi = lo + 1;
            }
            if (hi > n_logits) {
                hi = n_logits;
            }
            double logit = db_logits[lo];
            for (int64_t k = lo + 1; k < hi; ++k) {
                double v = db_logits[k];
                if (v > logit) {
                    logit = v;
                }
            }
            logit = clamp_d(logit, -20.0, 20.0);
            prob = 1.0 / (1.0 + exp(-logit));
        }

        if (n > 0 && (t - cands[n - 1]) < 0.08) {
            if (prob > probs[n - 1]) {
                cands[n - 1] = t;
                probs[n - 1] = prob;
            }
        } else {
            cands[n] = t;
            probs[n] = prob;
            ++n;
        }
    }

    if (n_all < 2) {
        int status = n_vd;
        if (n_vd > max_out) {
            status = -2;
        } else {
            memcpy(out_dbs, valid_dbs, (size_t)n_vd * sizeof(double));
        }
        free(cands);
        free(probs);
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return status;
    }
    if (n < 2) {
        int status = n;
        if (n > max_out) {
            status = -2;
        } else if (n > 0) {
            memcpy(out_dbs, cands, (size_t)n * sizeof(double));
        }
        free(cands);
        free(probs);
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return status;
    }

    double *node_w = (double *)malloc((size_t)n * sizeof(double));
    int cap = n * 24 + 64;
    int *e_src = (int *)malloc((size_t)cap * sizeof(int));
    int *e_dst = (int *)malloc((size_t)cap * sizeof(int));
    double *e_dt = (double *)malloc((size_t)cap * sizeof(double));
    int *e_nb = (int *)malloc((size_t)cap * sizeof(int));
    double *log_dt = (double *)malloc((size_t)cap * sizeof(double));
    double *dp = (double *)malloc((size_t)cap * sizeof(double));
    int *parent_e = (int *)malloc((size_t)cap * sizeof(int));
    int *in_start = (int *)calloc((size_t)(n + 1), sizeof(int));
    int *in_end = (int *)calloc((size_t)(n + 1), sizeof(int));
    if (!node_w || !e_src || !e_dst || !e_dt || !e_nb || !log_dt || !dp || !parent_e || !in_start || !in_end) {
        free(node_w);
        free(e_src);
        free(e_dst);
        free(e_dt);
        free(e_nb);
        free(log_dt);
        free(dp);
        free(parent_e);
        free(in_start);
        free(in_end);
        free(cands);
        free(probs);
        free(raw_beats);
        free(raw_dbs);
        free(valid_dbs);
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        node_w[i] = probs[i] - node_bias;
    }

    double min_bar = fmax(0.55, 0.45 * t_bar);
    double max_bar = fmin(5.0, fmax(3.5, 2.2 * t_bar));
    double min_bridge = 1.75 * t_bar;
    double max_gap = fmax(12.0, 5.0 * t_bar);
    double log_tbar = log(t_bar);
    double inv_tbar = 1.0 / t_bar;

    int m = 0;
    double global_best = -1e300;
    int best_e = -1;

    for (int j = 1; j < n; ++j) {
        double tj = cands[j];
        double nwj = node_w[j];
        int pj_strong = probs[j] >= 0.5;
        int has_single = 0;
        in_start[j] = m;

        for (int i = j - 1; i >= 0; --i) {
            double dt = tj - cands[i];
            if (dt < min_bar) {
                continue;
            }
            if (dt > max_gap) {
                break;
            }
            for (int pass_kind = 0; pass_kind < 2; ++pass_kind) {
                int nb_cur = 1;
                double edge_dt = 0.0;
                double extra_pen = 0.0;
                if (pass_kind == 0) {
                    if (dt > max_bar) {
                        continue;
                    }
                    has_single = 1;
                    nb_cur = 1;
                    edge_dt = dt;
                } else {
                    if (dt < min_bridge) {
                        continue;
                    }
                    int64_t nb64 = py_round(dt * inv_tbar);
                    if (nb64 < 2) {
                        nb64 = 2;
                    }
                    nb_cur = (int)nb64;
                    if (!((!has_single) ||
                          (pj_strong && probs[i] >= 0.5) ||
                          (nb_cur == 2 && probs[i] >= 0.35 && probs[j] >= 0.35))) {
                        continue;
                    }
                    edge_dt = dt / (double)nb_cur;
                    extra_pen = 0.60 * (double)(nb_cur - 1);
                }

                if (m >= cap) {
                    int new_cap = cap * 2;
                    int *ns = (int *)realloc(e_src, (size_t)new_cap * sizeof(int));
                    int *nd = (int *)realloc(e_dst, (size_t)new_cap * sizeof(int));
                    double *nedt = (double *)realloc(e_dt, (size_t)new_cap * sizeof(double));
                    int *nenb = (int *)realloc(e_nb, (size_t)new_cap * sizeof(int));
                    double *nl = (double *)realloc(log_dt, (size_t)new_cap * sizeof(double));
                    double *ndp = (double *)realloc(dp, (size_t)new_cap * sizeof(double));
                    int *np = (int *)realloc(parent_e, (size_t)new_cap * sizeof(int));
                    if (!ns || !nd || !nedt || !nenb || !nl || !ndp || !np) {
                        free(ns ? ns : e_src);
                        free(nd ? nd : e_dst);
                        free(nedt ? nedt : e_dt);
                        free(nenb ? nenb : e_nb);
                        free(nl ? nl : log_dt);
                        free(ndp ? ndp : dp);
                        free(np ? np : parent_e);
                        free(in_start);
                        free(in_end);
                        free(node_w);
                        free(cands);
                        free(probs);
                        free(raw_beats);
                        free(raw_dbs);
                        free(valid_dbs);
                        return -1;
                    }
                    e_src = ns;
                    e_dst = nd;
                    e_dt = nedt;
                    e_nb = nenb;
                    log_dt = nl;
                    dp = ndp;
                    parent_e = np;
                    cap = new_cap;
                }

                double ldt = log(edge_dt);
                double ld = ldt - log_tbar;
                double ld2 = ld * ld;
                double ap = lam_anchor * ld2;
                double base_pen = extra_pen + (ap < 0.35 ? ap : 0.35);
                double sp = lam_tempo * ld2;
                if (sp > jump_cap) {
                    sp = jump_cap;
                }

                double add_j = nwj - base_pen;
                double best;
                int best_pe = -1;
                int ps = in_start[i];
                int pe = in_end[i];
                if (nb_cur > 1) {
                    double span = (double)nb_cur * edge_dt;
                    best = -1e18;
                    if (ps < pe) {
                        for (int k = ps; k < pe; ++k) {
                            double pdt = e_dt[k];
                            if (fabs(span - (double)nb_cur * pdt) > 0.12 * pdt) {
                                continue;
                            }
                            double diff = ldt - log_dt[k];
                            double tp = lam_tempo * diff * diff;
                            if (tp > jump_cap) {
                                tp = jump_cap;
                            }
                            double val = dp[k] + add_j - tp;
                            if (val > best) {
                                best = val;
                                best_pe = k;
                            }
                        }
                    } else if (fabs(span - (double)nb_cur * t_bar) <= 0.12 * t_bar) {
                        best = node_w[i] + add_j - sp;
                    }
                } else {
                    best = node_w[i] + add_j - sp;
                    for (int k = ps; k < pe; ++k) {
                        double diff = ldt - log_dt[k];
                        double tp = lam_tempo * diff * diff;
                        if (tp > jump_cap) {
                            tp = jump_cap;
                        }
                        double val = dp[k] + add_j - tp;
                        if (val > best) {
                            best = val;
                            best_pe = k;
                        }
                    }
                }

                e_src[m] = i;
                e_dst[m] = j;
                e_dt[m] = edge_dt;
                e_nb[m] = nb_cur;
                log_dt[m] = ldt;
                dp[m] = best;
                parent_e[m] = best_pe;
                if (best > global_best) {
                    global_best = best;
                    best_e = m;
                }
                ++m;
            }
        }
        in_end[j] = m;
    }

    int out_n = 0;
    if (m == 0 || best_e < 0 || global_best <= -1e17) {
        if (n_vd > max_out) {
            out_n = -2;
        } else {
            out_n = n_vd;
            memcpy(out_dbs, valid_dbs, (size_t)out_n * sizeof(double));
        }
    } else {
        int *rev = (int *)malloc((size_t)(n + 2) * sizeof(int));
        if (!rev) {
            out_n = -1;
        } else {
            int rlen = 0;
            rev[rlen++] = e_dst[best_e];
            int cur = best_e;
            while (cur >= 0) {
                rev[rlen++] = e_src[cur];
                cur = parent_e[cur];
            }
            if (rlen > max_out) {
                out_n = -2;
            } else {
                out_n = rlen;
                for (int k = 0; k < rlen; ++k) {
                    out_dbs[k] = cands[rev[rlen - 1 - k]];
                }
                if (repair_phase_excursions_c(out_dbs, out_n) < 0) {
                    out_n = -1;
                }
            }
            free(rev);
        }
    }

    free(e_src);
    free(e_dst);
    free(e_dt);
    free(e_nb);
    free(log_dt);
    free(dp);
    free(parent_e);
    free(in_start);
    free(in_end);
    free(node_w);
    free(cands);
    free(probs);
    free(raw_beats);
    free(raw_dbs);
    free(valid_dbs);
    return out_n;
}

/* ==================================================================
 * Stage 2: Exact Full-Song Spectral Flux & Fused 1024-Bin Histogram
 * ================================================================== */
#define FLUX_BLK 1024
#define HIST_BINS 1024
#define HALF_BITS 0x3f000000u

typedef struct {
    int n_le;
    int n_gt;
    float max_le;
    float min_gt;
    float max_all;
    int hist[HIST_BINS];
} FluxStats;

static inline int hist_bin_gt05(float v) {
    uint32_t u = f32_bits(v);
    uint32_t b = (u - HALF_BITS) >> 16;
    return (b < (uint32_t)(HIST_BINS - 1)) ? (int)b : (HIST_BINS - 1);
}

static void flux_range_worker(
    const float * BAR_RESTRICT mel, int F, int T, int t_begin, int t_end,
    double * BAR_RESTRICT out_f64, float * BAR_RESTRICT out_f32, FluxStats *st
) {
    float acc[FLUX_BLK];
    float inv_F = 1.0f / (float)F;
    int n_le = 0;
    int n_gt = 0;
    float max_le = 0.0f;
    float min_gt = 1e30f;
    float max_all = 0.0f;

    if (t_begin == 0) {
        if (out_f64 != NULL) {
            out_f64[0] = 0.0;
        }
        if (out_f32 != NULL) {
            out_f32[0] = 0.0f;
        }
        t_begin = 1;
    }

    for (int t0 = t_begin; t0 < t_end; t0 += FLUX_BLK) {
        int len = t_end - t0;
        if (len > FLUX_BLK) {
            len = FLUX_BLK;
        }
        memset(acc, 0, (size_t)len * sizeof(float));

        int f = 0;
        for (; f + 3 < F; f += 4) {
            const float * BAR_RESTRICT r0 = mel + (size_t)(f + 0) * (size_t)T + t0;
            const float * BAR_RESTRICT r1 = mel + (size_t)(f + 1) * (size_t)T + t0;
            const float * BAR_RESTRICT r2 = mel + (size_t)(f + 2) * (size_t)T + t0;
            const float * BAR_RESTRICT r3 = mel + (size_t)(f + 3) * (size_t)T + t0;
            for (int k = 0; k < len; ++k) {
                float d0 = r0[k] - r0[k - 1];
                float d1 = r1[k] - r1[k - 1];
                float d2 = r2[k] - r2[k - 1];
                float d3 = r3[k] - r3[k - 1];
                acc[k] += (d0 > 0.0f ? d0 : 0.0f)
                        + (d1 > 0.0f ? d1 : 0.0f)
                        + (d2 > 0.0f ? d2 : 0.0f)
                        + (d3 > 0.0f ? d3 : 0.0f);
            }
        }
        for (; f < F; ++f) {
            const float * BAR_RESTRICT r0 = mel + (size_t)f * (size_t)T + t0;
            for (int k = 0; k < len; ++k) {
                float d0 = r0[k] - r0[k - 1];
                acc[k] += (d0 > 0.0f ? d0 : 0.0f);
            }
        }

        if (out_f64 != NULL && st == NULL) {
            for (int k = 0; k < len; ++k) {
                out_f64[t0 + k] = (double)(acc[k] * inv_F);
            }
        } else if (st != NULL) {
            for (int k = 0; k < len; ++k) {
                float v = acc[k] * inv_F;
                out_f32[t0 + k] = v;
                if (v > max_all) {
                    max_all = v;
                }
                if (v > 0.0f) {
                    if (v <= 0.5f) {
                        ++n_le;
                        if (v > max_le) {
                            max_le = v;
                        }
                    } else {
                        ++n_gt;
                        if (v < min_gt) {
                            min_gt = v;
                        }
                        st->hist[hist_bin_gt05(v)]++;
                    }
                }
            }
        } else {
            for (int k = 0; k < len; ++k) {
                out_f32[t0 + k] = acc[k] * inv_F;
            }
        }
    }

    if (st != NULL) {
        st->n_le = n_le;
        st->n_gt = n_gt;
        st->max_le = max_le;
        st->min_gt = min_gt;
        st->max_all = max_all;
    }
}

#ifndef __APPLE__
typedef struct {
    const float *mel;
    int F;
    int T;
    int s;
    int e;
    double *out_f64;
    float *out_f32;
    FluxStats *st;
} FluxThreadArg;

#if defined(_WIN32)
static VOID CALLBACK flux_win_work_cb(
    PTP_CALLBACK_INSTANCE instance, PVOID context, PTP_WORK work
) {
    (void)instance;
    (void)work;
    FluxThreadArg *p = (FluxThreadArg *)context;
    flux_range_worker(p->mel, p->F, p->T, p->s, p->e, p->out_f64, p->out_f32, p->st);
}
#else
static void *flux_pthread_entry(void *arg) {
    FluxThreadArg *p = (FluxThreadArg *)arg;
    flux_range_worker(p->mel, p->F, p->T, p->s, p->e, p->out_f64, p->out_f32, p->st);
    return NULL;
}
#endif
#endif

static void run_flux_parallel(
    const float *mel, int F, int T, int n_threads,
    double *out_f64, float *out_f32, FluxStats *parts, int *nb_out
) {
    int nt = n_threads < 1 ? 1 : (n_threads > 4 ? 4 : n_threads);
#ifdef __APPLE__
    int min_mt_frames = 4096;
#elif defined(_WIN32)
    int min_mt_frames = 8192;
#else
    int min_mt_frames = 16384;
#endif
    if (nt <= 1 || T < min_mt_frames) {
        *nb_out = 1;
        flux_range_worker(mel, F, T, 0, T, out_f64, out_f32, parts ? &parts[0] : NULL);
        return;
    }

    int chunk = (T + nt - 1) / nt;
    chunk = (chunk + 31) & ~31;
    int nb = (T + chunk - 1) / chunk;
    if (nb > 4) {
        nb = 4;
    }
    *nb_out = nb;

#ifdef __APPLE__
    dispatch_apply(
        (size_t)nb,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t b) {
            int s = (int)b * chunk;
            int e = ((int)b == nb - 1) ? T : (s + chunk);
            if (e > T) {
                e = T;
            }
            if (s < e) {
                flux_range_worker(mel, F, T, s, e, out_f64, out_f32, parts ? &parts[b] : NULL);
            }
        }
    );
#elif defined(_WIN32)
    PTP_WORK works[4] = {NULL, NULL, NULL, NULL};
    FluxThreadArg args[4];
    for (int b = 1; b < nb; ++b) {
        int s = b * chunk;
        int e = (b == nb - 1) ? T : (s + chunk);
        if (e > T) {
            e = T;
        }
        if (s >= e) {
            continue;
        }
        args[b].mel = mel;
        args[b].F = F;
        args[b].T = T;
        args[b].s = s;
        args[b].e = e;
        args[b].out_f64 = out_f64;
        args[b].out_f32 = out_f32;
        args[b].st = parts ? &parts[b] : NULL;
        works[b] = CreateThreadpoolWork(flux_win_work_cb, &args[b], NULL);
        if (works[b] != NULL) {
            SubmitThreadpoolWork(works[b]);
        } else {
            flux_range_worker(mel, F, T, s, e, out_f64, out_f32, parts ? &parts[b] : NULL);
        }
    }
    int e0 = (nb == 1) ? T : chunk;
    if (e0 > T) {
        e0 = T;
    }
    flux_range_worker(mel, F, T, 0, e0, out_f64, out_f32, parts ? &parts[0] : NULL);
    for (int b = 1; b < nb; ++b) {
        if (works[b] != NULL) {
            WaitForThreadpoolWorkCallbacks(works[b], FALSE);
            CloseThreadpoolWork(works[b]);
        }
    }
#else
    pthread_t tids[4];
    FluxThreadArg args[4];
    int launched = 0;
    for (int b = 1; b < nb; ++b) {
        int s = b * chunk;
        int e = (b == nb - 1) ? T : (s + chunk);
        if (e > T) {
            e = T;
        }
        args[b].mel = mel;
        args[b].F = F;
        args[b].T = T;
        args[b].s = s;
        args[b].e = e;
        args[b].out_f64 = out_f64;
        args[b].out_f32 = out_f32;
        args[b].st = parts ? &parts[b] : NULL;
        if (s < e && pthread_create(&tids[b], NULL, flux_pthread_entry, &args[b]) == 0) {
            launched |= (1 << b);
        } else if (s < e) {
            flux_range_worker(mel, F, T, s, e, out_f64, out_f32, parts ? &parts[b] : NULL);
        }
    }
    int e0 = (nb == 1) ? T : chunk;
    if (e0 > T) {
        e0 = T;
    }
    flux_range_worker(mel, F, T, 0, e0, out_f64, out_f32, parts ? &parts[0] : NULL);
    for (int b = 1; b < nb; ++b) {
        if (launched & (1 << b)) {
            pthread_join(tids[b], NULL);
        }
    }
#endif
}

BAR_EXPORT void drum_spectral_flux_mt_f64(
    const float *mel, int F, int T, double *out, int n_threads
) {
    if (F <= 0 || T <= 0 || mel == NULL || out == NULL) {
        return;
    }
    if (T == 1) {
        out[0] = 0.0;
        return;
    }
    int nb = 1;
    run_flux_parallel(mel, F, T, n_threads, out, NULL, NULL, &nb);
}

static inline double parabolic_peak_f32(const float *flux, int pk, double lead_frames, double fps) {
    double y0 = (double)flux[pk - 1];
    double y1 = (double)flux[pk];
    double y2 = (double)flux[pk + 1];
    double denom = y0 - 2.0 * y1 + y2;
    double delta = fabs(denom) > 1e-9 ? clamp_d(0.5 * (y0 - y2) / denom, -0.5, 0.5) : 0.0;
    double t = ((double)pk + delta - lead_frames) / fps;
    return t > 0.0 ? t : 0.0;
}

static double exact_thr_from_hist(const float *flux, int T, const FluxStats *tot) {
    int n_pos = tot->n_le + tot->n_gt;
    if (n_pos <= 20) {
        return 0.5;
    }
    double idx = 0.75 * (double)(n_pos - 1);
    int lo = (int)floor(idx);
    int hi = (int)ceil(idx);
    double frac = idx - (double)lo;
    if (hi < tot->n_le) {
        return 0.5;
    }
    if (lo < tot->n_le && hi == tot->n_le) {
        double val = (double)tot->max_le + frac * ((double)tot->min_gt - (double)tot->max_le);
        return val > 0.5 ? val : 0.5;
    }

    int target_lo = lo - tot->n_le;
    int target_hi = hi - tot->n_le;
    int cum = 0;
    int b_lo = -1;
    int b_hi = -1;
    int cum_lo = 0;
    for (int b = 0; b < HIST_BINS; ++b) {
        int c = tot->hist[b];
        if (b_lo < 0 && cum + c > target_lo) {
            b_lo = b;
            cum_lo = cum;
        }
        if (b_hi < 0 && cum + c > target_hi) {
            b_hi = b;
            break;
        }
        cum += c;
    }
    if (b_lo < 0 || b_hi < 0) {
        return 0.5;
    }
    if (b_lo == b_hi) {
        int cnt = tot->hist[b_lo];
        if (cnt <= 0) {
            return 0.5;
        }
        float *buf = (float *)malloc((size_t)cnt * sizeof(float));
        if (!buf) {
            return -1.0;
        }
        int j = 0;
        for (int t = 1; t < T; ++t) {
            float v = flux[t];
            if (v > 0.5f && hist_bin_gt05(v) == b_lo && j < cnt) {
                buf[j++] = v;
            }
        }
        if (j <= target_hi - cum_lo) {
            free(buf);
            return 0.5;
        }
        sort_floats(buf, j);
        double vlo = (double)buf[target_lo - cum_lo];
        double vhi = (double)buf[target_hi - cum_lo];
        free(buf);
        double val = vlo + frac * (vhi - vlo);
        return val > 0.5 ? val : 0.5;
    }

    float vlo = -1.0f;
    float vhi = 1e30f;
    for (int t = 1; t < T; ++t) {
        float v = flux[t];
        if (v > 0.5f) {
            int b = hist_bin_gt05(v);
            if (b == b_lo && v > vlo) {
                vlo = v;
            } else if (b == b_hi && v < vhi) {
                vhi = v;
            }
        }
    }
    double val = (double)vlo + frac * ((double)vhi - (double)vlo);
    return val > 0.5 ? val : 0.5;
}

static int align_downbeats_with_stats_c(
    const double *dbs, int n_dbs,
    const float *flux, int T, const FluxStats *tot,
    double fps, double sigma_ms, double rad_ms, double lead_frames,
    double *out_mono, double *out_meta
) {
    double thr = exact_thr_from_hist(flux, T, tot);
    if (thr < 0.0) {
        return -1;
    }

    int win_l = (int)py_round(0.060 * fps);
    int win_r = (int)py_round(0.040 * fps);
    if (win_l < 0) {
        win_l = 0;
    }
    if (win_r < 0) {
        win_r = 0;
    }
    double *lags = (double *)malloc((size_t)n_dbs * sizeof(double));
    double *aligned = (double *)malloc((size_t)n_dbs * sizeof(double));
    int rad = (int)py_round((rad_ms / 1000.0) * fps);
    if (rad < 0) {
        rad = 0;
    }
    int max_slen = 2 * rad + 4;
    if (max_slen > T) {
        max_slen = T;
    }
    if (max_slen < 1) {
        max_slen = 1;
    }
    double *seg_buf = (double *)malloc((size_t)max_slen * sizeof(double));
    if (!lags || !aligned || !seg_buf) {
        free(lags);
        free(aligned);
        free(seg_buf);
        return -1;
    }

    int n_lags = 0;
    for (int i = 0; i < n_dbs; ++i) {
        double d = dbs[i];
        int fi = (int)py_round(d * fps);
        int lo = fi - win_l;
        if (lo < 1) {
            lo = 1;
        }
        int hi = fi + win_r + 1;
        if (hi > T - 1) {
            hi = T - 1;
        }
        if (hi <= lo) {
            continue;
        }
        int best_k = lo;
        float best_v = flux[lo];
        for (int k = lo + 1; k < hi; ++k) {
            if (flux[k] > best_v) {
                best_v = flux[k];
                best_k = k;
            }
        }
        if ((double)best_v >= thr) {
            lags[n_lags++] = parabolic_peak_f32(flux, best_k, lead_frames, fps) - d;
        }
    }

    double global_lag;
    if (n_lags >= 3) {
        global_lag = clamp_d(median_inplace(lags, n_lags), -0.055, 0.035);
    } else if ((double)tot->max_all < thr) {
        global_lag = 0.0;
    } else {
        global_lag = -0.015;
    }
    free(lags);

    double sigma_f = (sigma_ms / 1000.0) * fps;
    if (sigma_f < 1e-3) {
        sigma_f = 1e-3;
    }
    double inv_2sig2 = -0.5 / (sigma_f * sigma_f);

    int snapped = 0;
    for (int i = 0; i < n_dbs; ++i) {
        double v_sh = dbs[i] + global_lag;
        aligned[i] = v_sh > 0.0 ? v_sh : 0.0;
    }

    if ((double)tot->max_all >= thr) {
        double *shifted = (double *)malloc((size_t)n_dbs * sizeof(double));
        int n_int = n_dbs >= 2 ? (n_dbs - 1) : 1;
        double *local_durs = (double *)malloc((size_t)n_int * sizeof(double));
        double *raw_diffs = (double *)malloc((size_t)n_int * sizeof(double));
        double *tmp_durs = (double *)malloc((size_t)n_int * sizeof(double));
        int pk_cap = 4 * rad + 8;
        int *pk_idx = (int *)malloc((size_t)pk_cap * sizeof(int));
        double *pk_u = (double *)malloc((size_t)pk_cap * sizeof(double));
        double *c_times = (double *)malloc((size_t)(n_dbs * 7) * sizeof(double));
        double *c_unary = (double *)malloc((size_t)(n_dbs * 7) * sizeof(double));
        int *c_is_peak = (int *)malloc((size_t)(n_dbs * 7) * sizeof(int));
        int *c_cnt = (int *)malloc((size_t)n_dbs * sizeof(int));
        double *dp_mat = (double *)malloc((size_t)(n_dbs * 7) * sizeof(double));
        int *bp_mat = (int *)malloc((size_t)(n_dbs * 7) * sizeof(int));
        int *chosen = (int *)malloc((size_t)n_dbs * sizeof(int));

        if (!shifted || !local_durs || !raw_diffs || !tmp_durs ||
            !pk_idx || !pk_u || !c_times || !c_unary || !c_is_peak ||
            !c_cnt || !dp_mat || !bp_mat || !chosen) {
            free(shifted);
            free(local_durs);
            free(raw_diffs);
            free(tmp_durs);
            free(pk_idx);
            free(pk_u);
            free(c_times);
            free(c_unary);
            free(c_is_peak);
            free(c_cnt);
            free(dp_mat);
            free(bp_mat);
            free(chosen);
            free(seg_buf);
            free(aligned);
            return -1;
        }

        memcpy(shifted, aligned, (size_t)n_dbs * sizeof(double));
        memset(c_is_peak, 0, (size_t)(n_dbs * 7) * sizeof(int));
        memset(bp_mat, 0, (size_t)(n_dbs * 7) * sizeof(int));

        if (n_dbs >= 2) {
            int n_pos_raw = 0;
            for (int i = 0; i < n_dbs - 1; ++i) {
                double rd = shifted[i + 1] - shifted[i];
                raw_diffs[i] = rd;
                if (rd > 0.25) {
                    tmp_durs[n_pos_raw++] = rd;
                }
            }
            double global_dur = n_pos_raw > 0 ? median_inplace(tmp_durs, n_pos_raw) : 2.0;
            for (int idx_i = 0; idx_i < n_dbs - 1; ++idx_i) {
                double ri = raw_diffs[idx_i];
                int w_lo = idx_i - 3;
                if (w_lo < 0) {
                    w_lo = 0;
                }
                int w_hi = idx_i + 4;
                if (w_hi > n_dbs - 1) {
                    w_hi = n_dbs - 1;
                }
                int cnt_w = 0;
                for (int j = w_lo; j < w_hi; ++j) {
                    if (raw_diffs[j] > 0.25) {
                        tmp_durs[cnt_w++] = raw_diffs[j];
                    }
                }
                double loc = cnt_w > 0 ? median_inplace(tmp_durs, cnt_w) : global_dur;
                if (ri <= 0.25 || fabs(ri - loc) <= 0.08 * loc) {
                    local_durs[idx_i] = loc;
                } else {
                    local_durs[idx_i] = ri;
                }
            }
        }

        int fail = 0;
        for (int i = 0; i < n_dbs; ++i) {
            double d_est = shifted[i];
            double centers[2];
            centers[0] = d_est;
            int n_centers = 1;
            int has_mid = 0;
            double mid = d_est;
            if (i > 0 && i < n_dbs - 1) {
                double ref_i = 0.5 * (local_durs[i - 1] + local_durs[i]);
                double span2 = shifted[i + 1] - shifted[i - 1];
                if (ref_i > 0.25 && fabs(span2 - 2.0 * ref_i) <= 0.15 * ref_i) {
                    mid = 0.5 * (shifted[i - 1] + shifted[i + 1]);
                    if (mid < 0.0) {
                        mid = 0.0;
                    }
                    if (fabs(mid - d_est) > 0.5 / fps) {
                        centers[1] = mid;
                        n_centers = 2;
                        has_mid = 1;
                    }
                }
            }

            int n_pk = 0;
            for (int c_c = 0; c_c < n_centers; ++c_c) {
                double center = centers[c_c];
                int fi = (int)py_round(center * fps);
                int lo = fi - rad;
                if (lo < 1) {
                    lo = 1;
                }
                int hi = fi + rad + 1;
                if (hi > T - 1) {
                    hi = T - 1;
                }
                if (hi <= lo) {
                    continue;
                }
                int slen = hi - lo;
                if (slen > max_slen) {
                    fail = 1;
                    break;
                }
                for (int k = lo; k < hi; ++k) {
                    seg_buf[k - lo] = (double)flux[k];
                }
                double med_seg = median_inplace(seg_buf, slen);
                double lt = med_seg * 3.0;
                if (thr > lt) {
                    lt = thr;
                }
                double lt_denom = lt > 1e-6 ? lt : 1e-6;
                double c_f = center * fps;
                for (int k = lo; k < hi; ++k) {
                    double v = (double)flux[k];
                    if (v < lt) {
                        continue;
                    }
                    if (v > (double)flux[k - 1] && v >= (double)flux[k + 1]) {
                        double off = (double)k - c_f;
                        double gauss = exp(inv_2sig2 * off * off);
                        double amp = 0.5 + 0.5 * log(v / lt_denom);
                        if (amp > 1.5) {
                            amp = 1.5;
                        }
                        double u = amp * gauss;
                        int found = -1;
                        for (int q = 0; q < n_pk; ++q) {
                            if (pk_idx[q] == k) {
                                found = q;
                                break;
                            }
                        }
                        if (found >= 0) {
                            if (u > pk_u[found]) {
                                pk_u[found] = u;
                            }
                        } else if (n_pk < pk_cap) {
                            pk_idx[n_pk] = k;
                            pk_u[n_pk] = u;
                            ++n_pk;
                        }
                    }
                }
            }
            if (fail) {
                break;
            }

            for (int p = 1; p < n_pk; ++p) {
                double ui = pk_u[p];
                int ki = pk_idx[p];
                int q = p - 1;
                while (q >= 0 && (pk_u[q] < ui || (pk_u[q] == ui && pk_idx[q] > ki))) {
                    pk_u[q + 1] = pk_u[q];
                    pk_idx[q + 1] = pk_idx[q];
                    --q;
                }
                pk_u[q + 1] = ui;
                pk_idx[q + 1] = ki;
            }

            int base = i * 7;
            int cnt = 0;
            c_times[base + cnt] = d_est;
            c_unary[base + cnt] = 0.0;
            c_is_peak[base + cnt] = 0;
            ++cnt;

            int keep_n = n_pk < 5 ? n_pk : 5;
            for (int p = 0; p < keep_n; ++p) {
                c_times[base + cnt] = parabolic_peak_f32(flux, pk_idx[p], lead_frames, fps);
                c_unary[base + cnt] = pk_u[p];
                c_is_peak[base + cnt] = 1;
                ++cnt;
            }
            if (has_mid) {
                c_times[base + cnt] = mid;
                c_unary[base + cnt] = -0.02;
                c_is_peak[base + cnt] = 0;
                ++cnt;
            }
            c_cnt[i] = cnt;
        }

        if (fail) {
            free(shifted);
            free(local_durs);
            free(raw_diffs);
            free(tmp_durs);
            free(pk_idx);
            free(pk_u);
            free(c_times);
            free(c_unary);
            free(c_is_peak);
            free(c_cnt);
            free(dp_mat);
            free(bp_mat);
            free(chosen);
            free(seg_buf);
            free(aligned);
            return -1;
        }

        for (int c_idx = 0; c_idx < c_cnt[0]; ++c_idx) {
            dp_mat[c_idx] = c_unary[c_idx];
        }
        const double deadzone = 0.024;
        const double inv_scale = 1.0 / 0.010;
        for (int i = 1; i < n_dbs; ++i) {
            int prev_base = (i - 1) * 7;
            int cur_base = i * 7;
            int n_prev = c_cnt[i - 1];
            int n_cur = c_cnt[i];
            double ref_d = local_durs[i - 1];
            for (int c_idx = 0; c_idx < n_cur; ++c_idx) {
                double ct = c_times[cur_base + c_idx];
                double cu = c_unary[cur_base + c_idx];
                double best_val = -1e18;
                int best_p = 0;
                for (int p_idx = 0; p_idx < n_prev; ++p_idx) {
                    double err = fabs((ct - c_times[prev_base + p_idx]) - ref_d);
                    double trans = 0.0;
                    if (err > deadzone) {
                        double exc = (err - deadzone) * inv_scale;
                        trans = 0.80 * exc * exc;
                    }
                    double val = dp_mat[prev_base + p_idx] + cu - trans;
                    if (val > best_val) {
                        best_val = val;
                        best_p = p_idx;
                    }
                }
                dp_mat[cur_base + c_idx] = best_val;
                bp_mat[cur_base + c_idx] = best_p;
            }
        }

        int last_base = (n_dbs - 1) * 7;
        int best_c = 0;
        double best_last = dp_mat[last_base];
        for (int c_idx = 1; c_idx < c_cnt[n_dbs - 1]; ++c_idx) {
            if (dp_mat[last_base + c_idx] > best_last) {
                best_last = dp_mat[last_base + c_idx];
                best_c = c_idx;
            }
        }
        chosen[n_dbs - 1] = best_c;
        int cur_c = best_c;
        for (int i = n_dbs - 1; i >= 1; --i) {
            cur_c = bp_mat[i * 7 + cur_c];
            chosen[i - 1] = cur_c;
        }
        for (int i = 0; i < n_dbs; ++i) {
            int idx_chosen = i * 7 + chosen[i];
            aligned[i] = c_times[idx_chosen];
            if (c_is_peak[idx_chosen] != 0) {
                ++snapped;
            }
        }

        free(shifted);
        free(local_durs);
        free(raw_diffs);
        free(tmp_durs);
        free(pk_idx);
        free(pk_u);
        free(c_times);
        free(c_unary);
        free(c_is_peak);
        free(c_cnt);
        free(dp_mat);
        free(bp_mat);
        free(chosen);
    }
    free(seg_buf);

    sort_doubles(aligned, n_dbs);
    int n_mono = 0;
    for (int i = 0; i < n_dbs; ++i) {
        if (n_mono == 0 || (aligned[i] - out_mono[n_mono - 1]) >= 0.25) {
            out_mono[n_mono++] = aligned[i];
        }
    }
    free(aligned);
    out_meta[0] = global_lag * 1000.0;
    out_meta[1] = (double)snapped;
    out_meta[2] = thr;
    return n_mono;
}

BAR_EXPORT int align_downbeats_from_flux_c(
    const double *dbs, int n_dbs,
    const float *flux, int T,
    double fps, double sigma_ms, double rad_ms, double lead_frames,
    double *out_mono, double *out_meta
) {
    if (out_meta == NULL) {
        return -1;
    }
    if (n_dbs <= 0 || T < 3 || fps <= 0.0) {
        int cnt = n_dbs > 0 ? n_dbs : 0;
        if (cnt > 0 && dbs != NULL && out_mono != NULL) {
            memcpy(out_mono, dbs, (size_t)cnt * sizeof(double));
        }
        out_meta[0] = 0.0;
        out_meta[1] = 0.0;
        out_meta[2] = 0.5;
        return cnt;
    }
    if (dbs == NULL || flux == NULL || out_mono == NULL) {
        return -1;
    }

    FluxStats tot;
    memset(&tot, 0, sizeof(tot));
    tot.min_gt = 1e30f;
    for (int t = 1; t < T; ++t) {
        float v = flux[t];
        if (v > tot.max_all) {
            tot.max_all = v;
        }
        if (v > 0.0f) {
            if (v <= 0.5f) {
                ++tot.n_le;
                if (v > tot.max_le) {
                    tot.max_le = v;
                }
            } else {
                ++tot.n_gt;
                if (v < tot.min_gt) {
                    tot.min_gt = v;
                }
                tot.hist[hist_bin_gt05(v)]++;
            }
        }
    }
    return align_downbeats_with_stats_c(
        dbs, n_dbs, flux, T, &tot, fps, sigma_ms, rad_ms, lead_frames, out_mono, out_meta
    );
}

BAR_EXPORT int align_downbeats_exact_c(
    const double *dbs, int n_dbs,
    const float *mel, int F, int T,
    double fps, double sigma_ms, double rad_ms, double lead_frames,
    int n_threads,
    double *out_mono, double *out_meta
) {
    if (out_meta == NULL) {
        return -1;
    }
    if (n_dbs <= 0 || F <= 0 || T < 3 || fps <= 0.0) {
        int cnt = n_dbs > 0 ? n_dbs : 0;
        if (cnt > 0 && dbs != NULL && out_mono != NULL) {
            memcpy(out_mono, dbs, (size_t)cnt * sizeof(double));
        }
        out_meta[0] = 0.0;
        out_meta[1] = 0.0;
        out_meta[2] = 0.5;
        return cnt;
    }
    if (dbs == NULL || mel == NULL || out_mono == NULL) {
        return -1;
    }

    float *flux = (float *)malloc((size_t)T * sizeof(float));
    if (!flux) {
        return -1;
    }

    FluxStats parts[4];
    memset(parts, 0, sizeof(parts));
    for (int b = 0; b < 4; ++b) {
        parts[b].min_gt = 1e30f;
    }
    int nb = 1;
    run_flux_parallel(mel, F, T, n_threads, NULL, flux, parts, &nb);

    FluxStats tot;
    memset(&tot, 0, sizeof(tot));
    tot.min_gt = 1e30f;
    for (int b = 0; b < nb; ++b) {
        tot.n_le += parts[b].n_le;
        tot.n_gt += parts[b].n_gt;
        if (parts[b].max_le > tot.max_le) {
            tot.max_le = parts[b].max_le;
        }
        if (parts[b].min_gt < tot.min_gt) {
            tot.min_gt = parts[b].min_gt;
        }
        if (parts[b].max_all > tot.max_all) {
            tot.max_all = parts[b].max_all;
        }
        for (int h = 0; h < HIST_BINS; ++h) {
            tot.hist[h] += parts[b].hist[h];
        }
    }

    int rc = align_downbeats_with_stats_c(
        dbs, n_dbs, flux, T, &tot, fps, sigma_ms, rad_ms, lead_frames, out_mono, out_meta
    );
    free(flux);
    return rc;
}

/* ==================================================================
 * Stage 3: Exact downbeats_to_bars -> boundary timestamps
 * Return >= 0: count of boundary timestamps; -1: error/OOM; -2: max_out too small.
 * ================================================================== */
BAR_EXPORT int downbeats_to_bar_bounds_c(
    const double *downbeats, int n_in,
    double total_seconds, double max_mult, double max_bar_seconds,
    double *out_bounds, int max_out
) {
    if (n_in < 0 || max_out < 0 || max_bar_seconds <= 0.0) {
        return -1;
    }
    if ((n_in > 0 && downbeats == NULL) || (max_out > 0 && out_bounds == NULL)) {
        return -1;
    }

    double total_sec = total_seconds > 0.25 ? total_seconds : 0.25;
    double cutoff = total_sec - 0.05;
    double *tmp = (double *)malloc((size_t)(n_in > 0 ? n_in : 1) * sizeof(double));
    double *dbs = (double *)malloc((size_t)(n_in > 0 ? n_in : 1) * sizeof(double));
    if (!tmp || !dbs) {
        free(tmp);
        free(dbs);
        return -1;
    }
    if (n_in > 0) {
        memcpy(tmp, downbeats, (size_t)n_in * sizeof(double));
    }
    sort_doubles(tmp, n_in);

    int n_dbs = 0;
    for (int i = 0; i < n_in; ++i) {
        double t = tmp[i];
        if (t >= 0.0 && t < cutoff) {
            if (n_dbs == 0 || (t - dbs[n_dbs - 1]) >= 0.1) {
                dbs[n_dbs++] = t;
            }
        }
    }
    free(tmp);

    if (n_dbs < 2) {
        free(dbs);
        double step = max_bar_seconds < 2.0 ? max_bar_seconds : 2.0;
        int n = (int)ceil(total_sec / step);
        if (n < 1) {
            n = 1;
        }
        int nb = n + 1;
        if (nb > max_out) {
            return -2;
        }
        for (int k = 0; k < nb; ++k) {
            out_bounds[k] = total_sec * (double)k / (double)n;
        }
        return nb;
    }

    int n_int = n_dbs - 1;
    double *diffs = (double *)malloc((size_t)n_int * sizeof(double));
    double *valid = (double *)malloc((size_t)n_int * sizeof(double));
    if (!diffs || !valid) {
        free(diffs);
        free(valid);
        free(dbs);
        return -1;
    }
    int n_v = 0;
    for (int k = 0; k < n_int; ++k) {
        double d = dbs[k + 1] - dbs[k];
        diffs[k] = d;
        if (d >= 0.4 && d <= max_bar_seconds) {
            valid[n_v++] = d;
        }
    }
    double med = n_v > 0 ? median_inplace(valid, n_v) : 2.0;
    free(valid);

    double first_dur = clamp_d(
        diffs[0] <= max_bar_seconds ? diffs[0] : med,
        0.5,
        max_bar_seconds * 0.8
    );
    double head_cap = fmin(max_bar_seconds, fmax(2.0, first_dur * max_mult));
    int est_head = (int)ceil(dbs[0] / first_dur) + 8;
    int head_alloc = est_head > 256 ? est_head : 256;
    double *head_rev = (double *)malloc((size_t)head_alloc * sizeof(double));
    if (!head_rev) {
        free(diffs);
        free(dbs);
        return -1;
    }

    int nh = 0;
    head_rev[nh++] = dbs[0];
    while (head_rev[nh - 1] > head_cap) {
        if (nh + 2 >= head_alloc) {
            int new_alloc = head_alloc * 2;
            double *nr = (double *)realloc(head_rev, (size_t)new_alloc * sizeof(double));
            if (!nr) {
                free(head_rev);
                free(diffs);
                free(dbs);
                return -1;
            }
            head_rev = nr;
            head_alloc = new_alloc;
        }
        double nxt = head_rev[nh - 1] - first_dur;
        head_rev[nh++] = nxt > 0.0 ? nxt : 0.0;
    }
    if (head_rev[nh - 1] >= 0.1) {
        head_rev[nh++] = 0.0;
    } else if (head_rev[nh - 1] > 0.0 && n_dbs >= 2 && dbs[1] <= max_bar_seconds) {
        head_rev[nh - 1] = 0.0;
    }

    if (nh > max_out) {
        free(head_rev);
        free(diffs);
        free(dbs);
        return -2;
    }
    int n_out = 0;
    for (int k = nh - 1; k >= 0; --k) {
        out_bounds[n_out++] = head_rev[k];
    }
    free(head_rev);

    for (int k = 0; k < n_int; ++k) {
        double a = dbs[k];
        double b = dbs[k + 1];
        double gap = b - a;
        int has_prev = (k > 0 && diffs[k - 1] >= 0.4 && diffs[k - 1] <= max_bar_seconds);
        int has_next = (k + 1 < n_int && diffs[k + 1] >= 0.4 && diffs[k + 1] <= max_bar_seconds);
        double local_ref = med;
        double ref_step = med;
        if (has_prev && has_next) {
            local_ref = diffs[k - 1] > diffs[k + 1] ? diffs[k - 1] : diffs[k + 1];
            ref_step = diffs[k - 1] < diffs[k + 1] ? diffs[k - 1] : diffs[k + 1];
        } else if (has_prev) {
            local_ref = ref_step = diffs[k - 1];
        } else if (has_next) {
            local_ref = ref_step = diffs[k + 1];
        }
        double local_cap = fmin(max_bar_seconds, fmax(2.0, local_ref * max_mult));
        if (gap > local_cap) {
            int n1 = (int)py_round(gap / (ref_step > 0.5 ? ref_step : 0.5));
            int n2 = (int)ceil(gap / max_bar_seconds);
            int n_sub = 2;
            if (n1 > n_sub) {
                n_sub = n1;
            }
            if (n2 > n_sub) {
                n_sub = n2;
            }
            for (int m_idx = 1; m_idx < n_sub; ++m_idx) {
                if (n_out >= max_out) {
                    free(diffs);
                    free(dbs);
                    return -2;
                }
                out_bounds[n_out++] = a + gap * (double)m_idx / (double)n_sub;
            }
        }
        if (b - out_bounds[n_out - 1] >= 0.1) {
            if (n_out >= max_out) {
                free(diffs);
                free(dbs);
                return -2;
            }
            out_bounds[n_out++] = b;
        }
    }

    double last_dur = clamp_d(
        diffs[n_int - 1] <= max_bar_seconds ? diffs[n_int - 1] : med,
        0.5,
        max_bar_seconds * 0.8
    );
    double tail_cap = fmin(max_bar_seconds, fmax(2.0, last_dur * max_mult));
    while (total_sec - out_bounds[n_out - 1] > tail_cap) {
        if (n_out >= max_out) {
            free(diffs);
            free(dbs);
            return -2;
        }
        out_bounds[n_out] = out_bounds[n_out - 1] + last_dur;
        ++n_out;
    }
    double rem = total_sec - out_bounds[n_out - 1];
    if (rem >= 0.1) {
        if (n_out >= max_out) {
            free(diffs);
            free(dbs);
            return -2;
        }
        out_bounds[n_out++] = total_sec;
    } else if (rem > 0.0 && n_out >= 2 && total_sec - out_bounds[n_out - 2] <= max_bar_seconds) {
        out_bounds[n_out - 1] = total_sec;
    }

    free(diffs);
    free(dbs);
    return n_out;
}
