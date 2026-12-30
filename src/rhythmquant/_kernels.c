/* Portable strict C11 kernel for physics-aware symbolic rhythm quantization (`rhythmquant`). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define RQ_EXPORT __declspec(dllexport)
#else
#define RQ_EXPORT
#endif

#define RQ_TPQ 480
#define RQ_MAX_PTS 32
#define RQ_N_STATES 12

/* State IDs matching Python template names */
enum {
    ST_S16 = 0,
    ST_T8 = 1,
    ST_S32 = 2,
    ST_T16 = 3,
    ST_SW16 = 4,
    ST_E16 = 5,
    ST_E32 = 6,
    ST_E8T = 7,
    ST_C16 = 8,
    ST_C32 = 9,
    ST_C8T = 10,
    ST_SW8 = 11
};

/* Meter groups */
enum {
    GRP_Q4 = 0,
    GRP_E8 = 1,
    GRP_C8 = 2
};

typedef struct {
    int state_id;
    int n_pts;
    int pb_pts[RQ_MAX_PTS];
    int sc_pts[RQ_MAX_PTS];
    double met_ms[RQ_MAX_PTS];
    int min_step_ticks;
    double base_penalty;
} RqTemplate;

typedef struct {
    int bar_idx;
    int tick_offset;
    int b_len;
    int unit;
    int meter_group;
    int n_states;
    RqTemplate states[5];
} RqBeatMeta;

typedef struct {
    int bar_idx;
    double raw_tick;
    double time_seconds;
    int ev_idx;
    int label_id;
    double conf;
} RqMappedItem;

typedef struct {
    int bar_idx;
    double raw_tick;
    double weight;
    int ev_start;
    int ev_count;
    uint64_t label_mask;
    uint64_t flam_elig_mask;
} RqCluster;

typedef struct {
    int bar_idx;
    int bar_tick;
    int label_id;
    int orig_ev_idx;
} RqOutRaw;

static int rq_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static double rq_median(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), rq_cmp_double);
    if (n % 2 == 1) {
        return arr[n / 2];
    }
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

static int rq_cmp_mapped(const void *a, const void *b) {
    const RqMappedItem *ma = (const RqMappedItem *)a;
    const RqMappedItem *mb = (const RqMappedItem *)b;
    if (ma->bar_idx != mb->bar_idx) {
        return (ma->bar_idx < mb->bar_idx) ? -1 : 1;
    }
    if (ma->raw_tick != mb->raw_tick) {
        return (ma->raw_tick < mb->raw_tick) ? -1 : 1;
    }
    if (ma->time_seconds != mb->time_seconds) {
        return (ma->time_seconds < mb->time_seconds) ? -1 : 1;
    }
    return (ma->ev_idx < mb->ev_idx) ? -1 : (ma->ev_idx > mb->ev_idx);
}

static int rq_cmp_out_raw(const void *a, const void *b) {
    const RqOutRaw *oa = (const RqOutRaw *)a;
    const RqOutRaw *ob = (const RqOutRaw *)b;
    if (oa->bar_idx != ob->bar_idx) return (oa->bar_idx < ob->bar_idx) ? -1 : 1;
    if (oa->bar_tick != ob->bar_tick) return (oa->bar_tick < ob->bar_tick) ? -1 : 1;
    if (oa->label_id != ob->label_id) return (oa->label_id < ob->label_id) ? -1 : 1;
    return (oa->orig_ev_idx < ob->orig_ev_idx) ? -1 : (oa->orig_ev_idx > ob->orig_ev_idx);
}

static int rq_is_fine_state(int st_id) {
    return (st_id == ST_S32 || st_id == ST_T16 || st_id == ST_E32 ||
            st_id == ST_E8T || st_id == ST_C32 || st_id == ST_C8T);
}

static int rq_is_primary_empty_state(int st_id, int mgrp, int sw_mode) {
    if (mgrp == GRP_Q4 && sw_mode == 1) return st_id == ST_SW16;
    if (mgrp == GRP_Q4 && sw_mode == 2) return st_id == ST_SW8;
    if (mgrp == GRP_Q4 && sw_mode == 3) return st_id == ST_T8;
    return (st_id == ST_S16 || st_id == ST_E16 || st_id == ST_C16);
}

static double rq_metrical_ms(int grid_tick, int unit) {
    if (unit == 720) {
        if (grid_tick % 720 == 0) return 0.0;
        if (grid_tick % 240 == 0) return 1.5;
        if (grid_tick % 120 == 0) return 3.0;
        return 5.0;
    }
    if (grid_tick % 480 == 0) return 0.0;
    if (grid_tick % 240 == 0) return 1.5;
    if (grid_tick % 120 == 0 || grid_tick % 160 == 0) return 3.0;
    return 5.0;
}

static double rq_phys_step_penalty(double step_ms) {
    double x = 90.0 - step_ms;
    if (x <= 0.0) return 0.0;
    return 0.10 * pow(x / 35.0, 1.5);
}

static int rq_bar_unit_and_group(int num, int den, int *out_unit, int *out_grp) {
    if (den == 8 && (num % 3 == 0)) {
        *out_unit = 720;
        *out_grp = GRP_C8;
    } else if (den == 8) {
        *out_unit = 240;
        *out_grp = GRP_E8;
    } else {
        *out_unit = 480;
        *out_grp = GRP_Q4;
    }
    return 0;
}

static void rq_fill_template_pts(RqTemplate *tpl, int state_id, int mgrp, int b_len, int unit, int sw_mode, int sw16_tk, int sw8_tk) {
    tpl->state_id = state_id;
    if (mgrp == GRP_C8) {
        int step = (state_id == ST_C16) ? 120 : ((state_id == ST_C32) ? 60 : 80);
        int n = 0;
        for (int v = 0; v <= b_len && n < RQ_MAX_PTS; v += step) {
            tpl->pb_pts[n] = v;
            tpl->sc_pts[n] = v;
            tpl->met_ms[n] = rq_metrical_ms(v, unit);
            ++n;
        }
        tpl->n_pts = n;
        tpl->min_step_ticks = step;
        tpl->base_penalty = (state_id == ST_C16) ? 0.0 : ((state_id == ST_C32) ? 0.075 : 0.115);
    } else if (mgrp == GRP_E8) {
        if (state_id == ST_E16 || state_id == ST_E32) {
            int step = (state_id == ST_E16) ? 120 : 60;
            int n = 0;
            for (int v = 0; v <= b_len && n < RQ_MAX_PTS; v += step) {
                tpl->pb_pts[n] = v;
                tpl->sc_pts[n] = v;
                tpl->met_ms[n] = rq_metrical_ms(v, unit);
                ++n;
            }
            tpl->n_pts = n;
            tpl->min_step_ticks = step;
            tpl->base_penalty = (state_id == ST_E16) ? 0.0 : 0.075;
        } else {
            /* E8T: sorted unique {0, 80, 160, b_len} capped by b_len */
            int raw[4] = {0, 80, 160, b_len};
            int n = 0;
            for (int r = 0; r < 4; ++r) {
                int v = raw[r];
                if (v < 0 || v > b_len) continue;
                int dup = 0;
                for (int u = 0; u < n; ++u) {
                    if (tpl->pb_pts[u] == v) { dup = 1; break; }
                }
                if (!dup) {
                    tpl->pb_pts[n++] = v;
                }
            }
            for (int i = 1; i < n; ++i) {
                int key = tpl->pb_pts[i];
                int j = i - 1;
                while (j >= 0 && tpl->pb_pts[j] > key) {
                    tpl->pb_pts[j + 1] = tpl->pb_pts[j];
                    --j;
                }
                tpl->pb_pts[j + 1] = key;
            }
            for (int i = 0; i < n; ++i) {
                tpl->sc_pts[i] = tpl->pb_pts[i];
                tpl->met_ms[i] = rq_metrical_ms(tpl->sc_pts[i], unit);
            }
            tpl->n_pts = n;
            tpl->min_step_ticks = 80;
            tpl->base_penalty = 0.115;
        }
    } else {
        static const int s16[5] = {0, 120, 240, 360, 480};
        static const int t8[4] = {0, 160, 320, 480};
        static const int s32[9] = {0, 60, 120, 180, 240, 300, 360, 420, 480};
        static const int t16[7] = {0, 80, 160, 240, 320, 400, 480};
        if (state_id == ST_S16) {
            tpl->n_pts = 5;
            memcpy(tpl->pb_pts, s16, sizeof(s16));
            memcpy(tpl->sc_pts, s16, sizeof(s16));
            tpl->min_step_ticks = 120;
            tpl->base_penalty = (sw_mode == 1 || sw_mode == 2 || sw_mode == 3) ? 0.015 : 0.0;
        } else if (state_id == ST_T8) {
            tpl->n_pts = 4;
            memcpy(tpl->pb_pts, t8, sizeof(t8));
            memcpy(tpl->sc_pts, t8, sizeof(t8));
            tpl->min_step_ticks = 160;
            tpl->base_penalty = (sw_mode == 3) ? 0.0 : 0.020;
        } else if (state_id == ST_S32) {
            tpl->n_pts = 9;
            memcpy(tpl->pb_pts, s32, sizeof(s32));
            memcpy(tpl->sc_pts, s32, sizeof(s32));
            tpl->min_step_ticks = 60;
            tpl->base_penalty = 0.075 + ((sw_mode == 1) ? 0.06 : 0.0);
        } else if (state_id == ST_T16) {
            tpl->n_pts = 7;
            memcpy(tpl->pb_pts, t16, sizeof(t16));
            memcpy(tpl->sc_pts, t16, sizeof(t16));
            tpl->min_step_ticks = 80;
            tpl->base_penalty = 0.115 + ((sw_mode == 1) ? 0.06 : 0.0);
        } else if (state_id == ST_SW16) {
            int swp[5] = {0, sw16_tk, 240, 240 + sw16_tk, 480};
            tpl->n_pts = 5;
            memcpy(tpl->pb_pts, swp, sizeof(swp));
            memcpy(tpl->sc_pts, s16, sizeof(s16));
            int d2 = 240 - sw16_tk;
            tpl->min_step_ticks = sw16_tk < d2 ? sw16_tk : d2;
            tpl->base_penalty = 0.0;
        } else {
            int swp8[3] = {0, sw8_tk, 480};
            int sc8[3] = {0, 240, 480};
            tpl->n_pts = 3;
            memcpy(tpl->pb_pts, swp8, sizeof(swp8));
            memcpy(tpl->sc_pts, sc8, sizeof(sc8));
            int d2 = 480 - sw8_tk;
            tpl->min_step_ticks = sw8_tk < d2 ? sw8_tk : d2;
            tpl->base_penalty = 0.0;
        }
        for (int i = 0; i < tpl->n_pts; ++i) {
            tpl->met_ms[i] = rq_metrical_ms(tpl->sc_pts[i], unit);
        }
    }
}

static int rq_clusters_share_label(
    const RqCluster *a,
    const RqCluster *b,
    const int *cluster_evs,
    const int *ev_labels,
    int n_labels
) {
    if (n_labels <= 64) {
        return (a->label_mask & b->label_mask) != 0ULL;
    }
    for (int i = 0; i < a->ev_count; ++i) {
        int la = ev_labels[cluster_evs[a->ev_start + i]];
        for (int j = 0; j < b->ev_count; ++j) {
            if (la == ev_labels[cluster_evs[b->ev_start + j]]) {
                return 1;
            }
        }
    }
    return 0;
}

static int rq_shared_has_flam_eligible(
    const RqCluster *a,
    const RqCluster *b,
    const int *cluster_evs,
    const int *ev_labels,
    const uint8_t *label_flam_eligible,
    int n_labels
) {
    if (n_labels <= 64) {
        return (a->flam_elig_mask & b->flam_elig_mask) != 0ULL;
    }
    for (int i = 0; i < a->ev_count; ++i) {
        int la = ev_labels[cluster_evs[a->ev_start + i]];
        if (!label_flam_eligible[la]) continue;
        for (int j = 0; j < b->ev_count; ++j) {
            if (la == ev_labels[cluster_evs[b->ev_start + j]]) {
                return 1;
            }
        }
    }
    return 0;
}

static int rq_cluster_intersects_shared(
    const RqCluster *o,
    const RqCluster *a,
    const RqCluster *b,
    const int *cluster_evs,
    const int *ev_labels,
    int n_labels
) {
    if (n_labels <= 64) {
        return (o->label_mask & a->label_mask & b->label_mask) != 0ULL;
    }
    for (int i = 0; i < a->ev_count; ++i) {
        int la = ev_labels[cluster_evs[a->ev_start + i]];
        int in_b = 0;
        for (int j = 0; j < b->ev_count; ++j) {
            if (la == ev_labels[cluster_evs[b->ev_start + j]]) { in_b = 1; break; }
        }
        if (!in_b) continue;
        for (int k = 0; k < o->ev_count; ++k) {
            if (la == ev_labels[cluster_evs[o->ev_start + k]]) return 1;
        }
    }
    return 0;
}

static void rq_estimate_debias(
    const RqCluster *clusters,
    int n_clusters,
    const int *bar_dens,
    const double *bar_mpt,
    int n_bars,
    double max_debias_ms,
    double max_debias_ticks,
    double *out_shift_ticks,
    double *out_shift_ms
) {
    double *res_ticks = n_clusters > 0 ? (double *)malloc((size_t)n_clusters * sizeof(double)) : NULL;
    double *mpts = (double *)malloc((size_t)n_bars * sizeof(double));
    if ((n_clusters > 0 && !res_ticks) || !mpts) {
        free(res_ticks); free(mpts);
        *out_shift_ticks = 0.0;
        *out_shift_ms = 0.0;
        return;
    }

    int n_mpt = 0;
    for (int bi = 0; bi < n_bars; ++bi) {
        if (bar_dens[bi] == 4) {
            mpts[n_mpt++] = bar_mpt[bi];
        }
    }
    int n_res = 0;
    for (int ci = 0; ci < n_clusters; ++ci) {
        if (bar_dens[clusters[ci].bar_idx] != 4) continue;
        double rem = fmod(clusters[ci].raw_tick, (double)RQ_TPQ);
        double dt = (rem > (double)RQ_TPQ / 2.0) ? (rem - (double)RQ_TPQ) : rem;
        if (fabs(dt) <= 45.0) {
            res_ticks[n_res++] = dt;
        }
    }
    if (n_res < 20 || n_mpt == 0) {
        free(res_ticks); free(mpts);
        *out_shift_ticks = 0.0;
        *out_shift_ms = 0.0;
        return;
    }

    double med_tick = rq_median(res_ticks, n_res);
    double med_ms_pt = rq_median(mpts, n_mpt);
    double den_mpt = med_ms_pt > 1e-6 ? med_ms_pt : 1e-6;
    double max_ticks_by_ms = max_debias_ms / den_mpt;
    double lim = max_debias_ticks < max_ticks_by_ms ? max_debias_ticks : max_ticks_by_ms;
    double shift = med_tick < -lim ? -lim : (med_tick > lim ? lim : med_tick);
    *out_shift_ticks = shift;
    *out_shift_ms = shift * med_ms_pt;

    free(res_ticks);
    free(mpts);
}

static void rq_detect_swing(
    const RqCluster *clusters,
    int n_clusters,
    const int *bar_dens,
    const int *bar_durs,
    const double *bar_mpt,
    int n_bars,
    int detect_swing8,
    int detect_swing16,
    double max_debias_ms,
    double max_debias_ticks,
    int *out_sw_mode,
    double *out_pb_ratio,
    double *out_sw8_ratio,
    int *out_n_off,
    double *out_er,
    double *out_e50
) {
    *out_sw_mode = 0;
    *out_pb_ratio = -1.0;
    *out_sw8_ratio = -1.0;
    *out_n_off = 0;
    *out_er = -1.0;
    *out_e50 = -1.0;
    if (n_clusters <= 0 || (!detect_swing8 && !detect_swing16)) {
        return;
    }

    double shift_ticks = 0.0, shift_ms = 0.0;
    rq_estimate_debias(clusters, n_clusters, bar_dens, bar_mpt, n_bars, max_debias_ms, max_debias_ticks, &shift_ticks, &shift_ms);

    double *off8 = (double *)malloc((size_t)n_clusters * sizeof(double));
    double *eighth_mid = (double *)malloc((size_t)n_clusters * sizeof(double));
    double *off16 = (double *)malloc((size_t)n_clusters * sizeof(double));
    double *tmp_a = (double *)malloc((size_t)n_clusters * sizeof(double));
    double *tmp_b = (double *)malloc((size_t)n_clusters * sizeof(double));
    double *tmp_c = (double *)malloc((size_t)n_clusters * sizeof(double));
    if (!off8 || !eighth_mid || !off16 || !tmp_a || !tmp_b || !tmp_c) {
        free(off8); free(eighth_mid); free(off16); free(tmp_a); free(tmp_b); free(tmp_c);
        return;
    }

    int n_off8 = 0, n_mid = 0, n_off16 = 0;
    int first16 = 0, trip1 = 0, off16_hi = 0;
    int do_shift = fabs(shift_ticks) >= 1e-6;

    for (int ci = 0; ci < n_clusters; ++ci) {
        int dst = clusters[ci].bar_idx;
        double rt = clusters[ci].raw_tick;
        if (do_shift) {
            double bd = (double)bar_durs[dst];
            rt -= shift_ticks;
            if (rt < 0.0) {
                if (dst > 0) {
                    dst = dst - 1;
                    rt = (double)bar_durs[dst] + rt;
                } else {
                    rt = 0.0;
                }
            } else if (rt >= bd) {
                if (dst + 1 < n_bars) {
                    dst = dst + 1;
                    rt = rt - bd;
                } else {
                    rt = bd;
                }
            }
            if (rt < 0.0) rt = 0.0;
        }
        if (bar_dens[dst] != 4) continue;
        double u4 = fmod(rt, (double)RQ_TPQ) / (double)RQ_TPQ;
        if (u4 >= 0.38 && u4 <= 0.78) {
            off8[n_off8++] = u4;
            if (u4 <= 0.62) eighth_mid[n_mid++] = u4;
        }
        if (u4 >= 0.18 && u4 <= 0.32) ++first16;
        if (u4 >= 0.28 && u4 <= 0.38) ++trip1;

        double u8 = fmod(rt, 240.0) / 240.0;
        if (u8 >= 0.35 && u8 <= 0.80) {
            off16[n_off16++] = u8;
            if (u4 >= 0.68) ++off16_hi;
        }
    }

    int detected = 0;
    if (detect_swing8 && n_off8 >= 40 && (double)first16 <= 0.20 * (double)n_off8) {
        memcpy(tmp_a, off8, (size_t)n_off8 * sizeof(double));
        double r_hat = rq_median(tmp_a, n_off8);
        int n_inl = 0, inl50_cnt = 0;
        for (int i = 0; i < n_off8; ++i) {
            double d_r = fabs(off8[i] - r_hat);
            double d_50 = fabs(off8[i] - 0.50);
            tmp_a[i] = d_r;
            tmp_b[i] = d_50;
            if (d_r <= 0.06) tmp_c[n_inl++] = off8[i];
            if (d_50 <= 0.06) ++inl50_cnt;
        }
        double mad8 = rq_median(tmp_a, n_off8);
        double e50_8 = rq_median(tmp_b, n_off8);
        double inl8 = (double)n_inl / (double)n_off8;
        double inl50 = (double)inl50_cnt / (double)n_off8;
        if (0.57 <= r_hat && r_hat <= 0.74 && mad8 <= 0.040 && mad8 + 0.035 < e50_8 && inl8 >= 0.60 && inl8 > inl50 + 0.25) {
            if ((double)trip1 <= 0.22 * (double)n_off8) {
                double r8_ref = rq_median(tmp_c, n_inl);
                if (r8_ref < 0.57) r8_ref = 0.57;
                if (r8_ref > 0.74) r8_ref = 0.74;
                detected = 2;
                *out_sw_mode = 2;
                *out_pb_ratio = r8_ref;
                *out_sw8_ratio = r8_ref;
                *out_n_off = n_off8;
                *out_er = mad8;
                *out_e50 = e50_8;
            } else if (0.61 <= r_hat && r_hat <= 0.74) {
                detected = 3;
                *out_sw_mode = 3;
            }
        }
    }

    if (detected == 0 && detect_swing16 && n_mid >= 15 && (double)n_mid >= 0.45 * (double)n_off8) {
        double med_mid = rq_median(eighth_mid, n_mid);
        if (fabs(med_mid - 0.50) <= 0.04 && n_off16 >= 40 && (double)off16_hi >= 0.20 * (double)n_off16) {
            memcpy(tmp_a, off16, (size_t)n_off16 * sizeof(double));
            double r_hat16 = rq_median(tmp_a, n_off16);
            int n_inl16 = 0, inl50_cnt16 = 0;
            for (int i = 0; i < n_off16; ++i) {
                double d_r = fabs(off16[i] - r_hat16);
                double d_50 = fabs(off16[i] - 0.50);
                tmp_a[i] = d_r;
                tmp_b[i] = d_50;
                if (d_r <= 0.06) tmp_c[n_inl16++] = off16[i];
                if (d_50 <= 0.06) ++inl50_cnt16;
            }
            double mad16 = rq_median(tmp_a, n_off16);
            double e50_16 = rq_median(tmp_b, n_off16);
            double inl16 = (double)n_inl16 / (double)n_off16;
            double inl50_16 = (double)inl50_cnt16 / (double)n_off16;
            if (0.58 <= r_hat16 && r_hat16 <= 0.74 && mad16 <= 0.055 && mad16 + 0.040 < e50_16 && inl16 >= 0.50 && inl16 > inl50_16 + 0.25) {
                double r16_ref = rq_median(tmp_c, n_inl16);
                if (r16_ref < 0.58) r16_ref = 0.58;
                if (r16_ref > 0.74) r16_ref = 0.74;
                *out_sw_mode = 1;
                *out_pb_ratio = r16_ref;
                *out_n_off = n_off16;
                *out_er = mad16;
                *out_e50 = e50_16;
            }
        }
    }

    free(off8);
    free(eighth_mid);
    free(off16);
    free(tmp_a);
    free(tmp_b);
    free(tmp_c);
}

static int rq_render_dedup(
    const RqOutRaw *raw_items,
    int n_raw,
    const double *ev_times,
    const double *ev_confs,
    int annotate_flam,
    double flam_window_ms,
    double flam_min_ms,
    int *out_bar_idx,
    int *out_bar_tick,
    int *out_ev_idx,
    uint8_t *out_flam,
    int *out_flam_count
) {
    if (n_raw <= 0) {
        *out_flam_count = 0;
        return 0;
    }
    RqOutRaw *sorted = (RqOutRaw *)malloc((size_t)n_raw * sizeof(RqOutRaw));
    if (!sorted) return -1;
    memcpy(sorted, raw_items, (size_t)n_raw * sizeof(RqOutRaw));
    qsort(sorted, (size_t)n_raw, sizeof(RqOutRaw), rq_cmp_out_raw);

    int out_n = 0;
    int flam_tot = 0;
    int i = 0;
    while (i < n_raw) {
        int bi = sorted[i].bar_idx;
        int tk = sorted[i].bar_tick;
        int lid = sorted[i].label_id;
        int j = i + 1;
        while (j < n_raw && sorted[j].bar_idx == bi && sorted[j].bar_tick == tk && sorted[j].label_id == lid) {
            ++j;
        }
        int best_ev = sorted[i].orig_ev_idx;
        double best_c = ev_confs[best_ev];
        double best_t = ev_times[best_ev];
        for (int k = i + 1; k < j; ++k) {
            int ek = sorted[k].orig_ev_idx;
            double ck = ev_confs[ek];
            double tk_s = ev_times[ek];
            if (ck > best_c || (ck == best_c && (-tk_s) > (-best_t))) {
                best_ev = ek;
                best_c = ck;
                best_t = tk_s;
            }
        }
        uint8_t is_flam = 0;
        if (annotate_flam && (j - i) > 1) {
            double fl_lo_ms = flam_min_ms > 1e-3 ? flam_min_ms : 1e-3;
            for (int k = i; k < j; ++k) {
                double dt_ms = fabs(ev_times[sorted[k].orig_ev_idx] - best_t) * 1000.0;
                int lo_ok = (flam_min_ms > 0.0) ? (dt_ms >= fl_lo_ms) : (dt_ms > 1e-3);
                if (lo_ok && dt_ms < flam_window_ms) {
                    is_flam = 1;
                    break;
                }
            }
        }
        if (is_flam) ++flam_tot;
        out_bar_idx[out_n] = bi;
        out_bar_tick[out_n] = tk;
        out_ev_idx[out_n] = best_ev;
        out_flam[out_n] = is_flam;
        ++out_n;
        i = j;
    }

    free(sorted);
    *out_flam_count = flam_tot;
    return out_n;
}

RQ_EXPORT int quantize_song_core_c(
    int n_bars,
    const double *bar_starts,
    const double *bar_ends,
    const int *bar_nums,
    const int *bar_dens,
    int n_events,
    const double *ev_times,
    const int *ev_label_ids,
    const double *ev_confs,
    const uint8_t *label_flam_eligible,
    int n_labels,
    int debias_quarter_offset,
    int metrical_hierarchy_prior,
    int detect_swing8,
    int detect_swing16,
    int song_subdivision_prior,
    int annotate_flam,
    double cluster_tolerance_ticks,
    double beat_anticipation_ticks,
    double collision_sep_ms,
    double collision_penalty,
    double cross_label_collision_sep_ms,
    double cross_label_collision_penalty,
    double ioi_regularization_weight,
    double flam_window_ms,
    double flam_min_ms,
    double eb_weight,
    double eb_smoothing,
    double max_debias_ms,
    double max_debias_ticks,
    int max_beats,
    int *out_beat_states,
    int *out_pb_bar_idx,
    int *out_pb_bar_tick,
    int *out_pb_ev_idx,
    uint8_t *out_pb_flam,
    int *out_sc_bar_idx,
    int *out_sc_bar_tick,
    int *out_sc_ev_idx,
    uint8_t *out_sc_flam,
    int *out_counts,
    double *out_diag
) {
    (void)max_beats;
    if (n_bars <= 0) return -1;

    int *bar_durs = (int *)malloc((size_t)n_bars * sizeof(int));
    double *bar_mpt = (double *)malloc((size_t)n_bars * sizeof(double));
    int *bar_n_beats = (int *)malloc((size_t)n_bars * sizeof(int));
    int *bar_beat_base = (int *)malloc((size_t)n_bars * sizeof(int));
    if (!bar_durs || !bar_mpt || !bar_n_beats || !bar_beat_base) {
        free(bar_durs); free(bar_mpt); free(bar_n_beats); free(bar_beat_base);
        return -1;
    }

    int total_beats = 0;
    for (int bi = 0; bi < n_bars; ++bi) {
        int num = bar_nums[bi];
        int den = bar_dens[bi];
        int bd = (int)llrint((double)num * (double)RQ_TPQ * 4.0 / (double)den);
        if (bd < 1) bd = 1;
        double dsec = bar_ends[bi] - bar_starts[bi];
        bar_durs[bi] = bd;
        bar_mpt[bi] = dsec * 1000.0 / (double)bd;
        int unit = 480, grp = GRP_Q4;
        rq_bar_unit_and_group(num, den, &unit, &grp);
        int nb = (bd + unit - 1) / unit;
        if (nb < 1) nb = 1;
        bar_n_beats[bi] = nb;
        bar_beat_base[bi] = total_beats;
        total_beats += nb;
    }

    /* Map and cluster events */
    RqMappedItem *mapped = n_events > 0 ? (RqMappedItem *)malloc((size_t)n_events * sizeof(RqMappedItem)) : NULL;
    RqCluster *clusters = n_events > 0 ? (RqCluster *)malloc((size_t)n_events * sizeof(RqCluster)) : NULL;
    int *cluster_evs = n_events > 0 ? (int *)malloc((size_t)n_events * sizeof(int)) : NULL;
    if (n_events > 0 && (!mapped || !clusters || !cluster_evs)) {
        free(bar_durs); free(bar_mpt); free(bar_n_beats); free(bar_beat_base);
        free(mapped); free(clusters); free(cluster_evs);
        return -1;
    }

    for (int ei = 0; ei < n_events; ++ei) {
        double t = ev_times[ei];
        /* bisect right - 1 */
        int lo = 0, hi = n_bars;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (bar_starts[mid] <= t) lo = mid + 1;
            else hi = mid;
        }
        int bi = lo - 1;
        if (bi < 0) bi = 0;
        if (bi >= n_bars) bi = n_bars - 1;
        double dur_s = bar_ends[bi] - bar_starts[bi];
        if (dur_s < 1e-6) dur_s = 1e-6;
        double bd = (double)bar_durs[bi];
        double rt = (t - bar_starts[bi]) / dur_s * bd;
        if (rt < 0.0) rt = 0.0;
        if (rt > bd) rt = bd;
        mapped[ei].bar_idx = bi;
        mapped[ei].raw_tick = rt;
        mapped[ei].time_seconds = t;
        mapped[ei].ev_idx = ei;
        mapped[ei].label_id = ev_label_ids[ei];
        mapped[ei].conf = ev_confs[ei];
    }

    int n_clusters = 0;
    if (n_events > 0) {
        qsort(mapped, (size_t)n_events, sizeof(RqMappedItem), rq_cmp_mapped);
        int i = 0;
        int ce_cur = 0;
        while (i < n_events) {
            int bi = mapped[i].bar_idx;
            int g_end = i + 1;
            while (g_end < n_events && mapped[g_end].bar_idx == bi) {
                double d_rt = fabs(mapped[g_end].raw_tick - mapped[g_end - 1].raw_tick);
                double d_ts = fabs(mapped[g_end].time_seconds - mapped[g_end - 1].time_seconds);
                if (d_rt <= cluster_tolerance_ticks || d_ts <= 1e-6) {
                    ++g_end;
                } else {
                    break;
                }
            }
            double w_sum = 0.0, rt_wsum = 0.0, max_c = -1e300;
            uint64_t lmask = 0ULL;
            uint64_t fmask = 0ULL;
            int start_ce = ce_cur;
            for (int k = i; k < g_end; ++k) {
                double cf = mapped[k].conf;
                double w = cf > 0.05 ? cf : 0.05;
                w_sum += w;
                rt_wsum += mapped[k].raw_tick * w;
                if (cf > max_c) max_c = cf;
                int lid = mapped[k].label_id;
                if (lid >= 0 && lid < 64) {
                    lmask |= (1ULL << (unsigned)lid);
                    if (label_flam_eligible[lid]) {
                        fmask |= (1ULL << (unsigned)lid);
                    }
                }
                cluster_evs[ce_cur++] = mapped[k].ev_idx;
            }
            clusters[n_clusters].bar_idx = bi;
            clusters[n_clusters].raw_tick = rt_wsum / w_sum;
            clusters[n_clusters].weight = max_c;
            clusters[n_clusters].ev_start = start_ce;
            clusters[n_clusters].ev_count = g_end - i;
            clusters[n_clusters].label_mask = lmask;
            clusters[n_clusters].flam_elig_mask = fmask;
            ++n_clusters;
            i = g_end;
        }
    }

    int sw_mode = 0, sw_n_off = 0;
    double sw_pb_ratio = -1.0, sw8_feel_ratio = -1.0, sw_er = -1.0, sw_e50 = -1.0;
    if (detect_swing8 || detect_swing16) {
        rq_detect_swing(clusters, n_clusters, bar_dens, bar_durs, bar_mpt, n_bars,
                        detect_swing8, detect_swing16, max_debias_ms, max_debias_ticks,
                        &sw_mode, &sw_pb_ratio, &sw8_feel_ratio, &sw_n_off, &sw_er, &sw_e50);
    }

    double debias_ticks = 0.0, debias_ms = 0.0;
    if (debias_quarter_offset && n_clusters > 0) {
        rq_estimate_debias(clusters, n_clusters, bar_dens, bar_mpt, n_bars, max_debias_ms, max_debias_ticks, &debias_ticks, &debias_ms);
        if (fabs(debias_ticks) >= 1e-6) {
            for (int ci = 0; ci < n_clusters; ++ci) {
                int dst = clusters[ci].bar_idx;
                double bd = (double)bar_durs[dst];
                double rt = clusters[ci].raw_tick - debias_ticks;
                if (rt < 0.0) {
                    if (dst > 0) {
                        dst = dst - 1;
                        rt = (double)bar_durs[dst] + rt;
                    } else {
                        rt = 0.0;
                    }
                } else if (rt >= bd) {
                    if (dst + 1 < n_bars) {
                        dst = dst + 1;
                        rt = rt - bd;
                    } else {
                        rt = bd;
                    }
                }
                if (rt < 0.0) rt = 0.0;
                clusters[ci].bar_idx = dst;
                clusters[ci].raw_tick = rt;
            }
        }
    }

    int sw16_tk = 144;
    if (sw_mode == 1 && sw_pb_ratio >= 0.0) {
        sw16_tk = (int)llrint(240.0 * sw_pb_ratio);
    }
    int sw8_tk = 320;
    if (sw_mode == 2 && sw_pb_ratio >= 0.0) {
        sw8_tk = (int)llrint(480.0 * sw_pb_ratio);
    }

    /* Build beat metadata */
    RqBeatMeta *beats = (RqBeatMeta *)malloc((size_t)total_beats * sizeof(RqBeatMeta));
    int *bucket_cnt = (int *)calloc((size_t)total_beats, sizeof(int));
    int *bucket_off = (int *)malloc((size_t)(total_beats + 1) * sizeof(int));
    double *first_in_beat = (double *)malloc((size_t)total_beats * sizeof(double));
    double *last_in_beat = (double *)malloc((size_t)total_beats * sizeof(double));
    double *assign_cost = (double *)malloc((size_t)total_beats * 5U * sizeof(double));
    int *cl_dst_beat = n_clusters > 0 ? (int *)malloc((size_t)n_clusters * sizeof(int)) : NULL;
    double *cl_rt_loc = n_clusters > 0 ? (double *)malloc((size_t)n_clusters * sizeof(double)) : NULL;
    int *bucket_cl = n_clusters > 0 ? (int *)malloc((size_t)n_clusters * sizeof(int)) : NULL;
    int *assign_sidx = n_clusters > 0 ? (int *)malloc((size_t)n_clusters * 5U * sizeof(int)) : NULL;
    int *back = (int *)malloc((size_t)total_beats * 5U * sizeof(int));
    int *choices = (int *)malloc((size_t)total_beats * sizeof(int));
    if (!beats || !bucket_cnt || !bucket_off || !first_in_beat || !last_in_beat ||
        !assign_cost || !back || !choices ||
        (n_clusters > 0 && (!cl_dst_beat || !cl_rt_loc || !bucket_cl || !assign_sidx))) {
        free(bar_durs); free(bar_mpt); free(bar_n_beats); free(bar_beat_base);
        free(mapped); free(clusters); free(cluster_evs);
        free(beats); free(bucket_cnt); free(bucket_off);
        free(first_in_beat); free(last_in_beat); free(assign_cost);
        free(cl_dst_beat); free(cl_rt_loc); free(bucket_cl); free(assign_sidx);
        free(back); free(choices);
        return -1;
    }

    for (int t = 0; t < total_beats; ++t) {
        first_in_beat[t] = -1.0;
        last_in_beat[t] = -1.0;
    }

    for (int bi = 0; bi < n_bars; ++bi) {
        int unit = 480, grp = GRP_Q4;
        rq_bar_unit_and_group(bar_nums[bi], bar_dens[bi], &unit, &grp);
        int bd = bar_durs[bi];
        int nb = bar_n_beats[bi];
        int bbase = bar_beat_base[bi];
        for (int bl = 0; bl < nb; ++bl) {
            int rem = bd - bl * unit;
            int b_len = rem < unit ? rem : unit;
            RqBeatMeta *bm = &beats[bbase + bl];
            bm->bar_idx = bi;
            bm->tick_offset = bl * unit;
            bm->b_len = b_len;
            bm->unit = unit;
            bm->meter_group = grp;
            if (grp == GRP_C8) {
                bm->n_states = 3;
                rq_fill_template_pts(&bm->states[0], ST_C16, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[1], ST_C32, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[2], ST_C8T, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
            } else if (grp == GRP_E8) {
                bm->n_states = 3;
                rq_fill_template_pts(&bm->states[0], ST_E16, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[1], ST_E32, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[2], ST_E8T, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
            } else {
                bm->n_states = (sw_mode == 1 || sw_mode == 2) ? 5 : 4;
                rq_fill_template_pts(&bm->states[0], ST_S16, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[1], ST_T8, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[2], ST_S32, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                rq_fill_template_pts(&bm->states[3], ST_T16, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                if (sw_mode == 1) {
                    rq_fill_template_pts(&bm->states[4], ST_SW16, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                } else if (sw_mode == 2) {
                    rq_fill_template_pts(&bm->states[4], ST_SW8, grp, b_len, unit, sw_mode, sw16_tk, sw8_tk);
                }
            }
        }
    }

    for (int ci = 0; ci < n_clusters; ++ci) {
        int bi = clusters[ci].bar_idx;
        int unit = 480, grp = GRP_Q4;
        rq_bar_unit_and_group(bar_nums[bi], bar_dens[bi], &unit, &grp);
        int nb = bar_n_beats[bi];
        double rt = clusters[ci].raw_tick;
        int bl = (int)floor(rt / (double)unit);
        if (bl < 0) bl = 0;
        if (bl >= nb) bl = nb - 1;
        double rt_in = rt - (double)(bl * unit);
        int t_i = bar_beat_base[bi] + bl;
        if (rt_in < 30.0 && (first_in_beat[t_i] < 0.0 || rt_in < first_in_beat[t_i])) {
            first_in_beat[t_i] = rt_in;
        }
        if (last_in_beat[t_i] < 0.0 || rt_in > last_in_beat[t_i]) {
            last_in_beat[t_i] = rt_in;
        }
    }

    for (int ci = 0; ci < n_clusters; ++ci) {
        int bi = clusters[ci].bar_idx;
        int unit = 480, grp = GRP_Q4;
        rq_bar_unit_and_group(bar_nums[bi], bar_dens[bi], &unit, &grp);
        int bd = bar_durs[bi];
        int nb = bar_n_beats[bi];
        double mpt = bar_mpt[bi];
        double rt = clusters[ci].raw_tick;
        int bl = (int)floor(rt / (double)unit);
        if (bl < 0) bl = 0;
        if (bl >= nb) bl = nb - 1;
        double rt_in = rt - (double)(bl * unit);
        int dst_beat = bar_beat_base[bi] + bl;
        double dst_loc = rt_in;
        if (rt_in >= (double)unit - beat_anticipation_ticks) {
            int nxt_ti = -1;
            double shifted = 0.0;
            if (bl + 1 < nb) {
                nxt_ti = bar_beat_base[bi] + bl + 1;
                shifted = rt_in - (double)unit;
            } else if (bi + 1 < n_bars) {
                nxt_ti = bar_beat_base[bi + 1];
                shifted = rt - (double)bd;
            }
            if (nxt_ti >= 0) {
                double lib = last_in_beat[dst_beat];
                double fib = first_in_beat[nxt_ti];
                int blk_later = (lib >= 0.0 && (lib - rt_in) * mpt >= collision_sep_ms);
                int blk_next = (fib >= 0.0 && (fib - shifted) * mpt >= collision_sep_ms);
                if (!blk_later && !blk_next) {
                    dst_beat = nxt_ti;
                    dst_loc = shifted;
                }
            }
        }
        cl_dst_beat[ci] = dst_beat;
        cl_rt_loc[ci] = dst_loc;
        bucket_cnt[dst_beat] += 1;
    }

    bucket_off[0] = 0;
    for (int t = 0; t < total_beats; ++t) {
        bucket_off[t + 1] = bucket_off[t] + bucket_cnt[t];
    }
    memset(bucket_cnt, 0, (size_t)total_beats * sizeof(int));
    for (int ci = 0; ci < n_clusters; ++ci) {
        int t = cl_dst_beat[ci];
        int pos = bucket_off[t] + bucket_cnt[t]++;
        bucket_cl[pos] = ci;
    }

    int max_cls_b = 0;
    for (int t = 0; t < total_beats; ++t) {
        int b0 = bucket_off[t];
        int b1 = bucket_off[t + 1];
        if (b1 - b0 > max_cls_b) max_cls_b = b1 - b0;
        for (int i = b0 + 1; i < b1; ++i) {
            int key = bucket_cl[i];
            double kloc = cl_rt_loc[key];
            int j = i - 1;
            while (j >= b0 && cl_rt_loc[bucket_cl[j]] > kloc) {
                bucket_cl[j + 1] = bucket_cl[j];
                --j;
            }
            bucket_cl[j + 1] = key;
        }
    }

    /* Precompute within-beat monotonic IOI-aware DP assignments */
    double *wb_node = max_cls_b > 0 ? (double *)malloc((size_t)max_cls_b * RQ_MAX_PTS * sizeof(double)) : NULL;
    double *wb_dp = max_cls_b > 0 ? (double *)malloc((size_t)max_cls_b * RQ_MAX_PTS * sizeof(double)) : NULL;
    int *wb_bp = max_cls_b > 0 ? (int *)malloc((size_t)max_cls_b * RQ_MAX_PTS * sizeof(int)) : NULL;
    if (max_cls_b > 0 && (!wb_node || !wb_dp || !wb_bp)) {
        free(wb_node); free(wb_dp); free(wb_bp);
        free(bar_durs); free(bar_mpt); free(bar_n_beats); free(bar_beat_base);
        free(mapped); free(clusters); free(cluster_evs);
        free(beats); free(bucket_cnt); free(bucket_off);
        free(first_in_beat); free(last_in_beat); free(assign_cost);
        free(cl_dst_beat); free(cl_rt_loc); free(bucket_cl); free(assign_sidx);
        free(back); free(choices);
        return -1;
    }

    for (int t = 0; t < total_beats; ++t) {
        const RqBeatMeta *bm = &beats[t];
        int b0 = bucket_off[t];
        int b1 = bucket_off[t + 1];
        int k_n = b1 - b0;
        double mpt = bar_mpt[bm->bar_idx];
        double dp_fcap = flam_window_ms;
        if (mpt > 0.0 && 0.90 * 60.0 * mpt < dp_fcap) {
            dp_fcap = 0.90 * 60.0 * mpt;
        }

        for (int si = 0; si < bm->n_states; ++si) {
            if (k_n == 0) {
                assign_cost[t * 5 + si] = 0.0;
                continue;
            }
            const RqTemplate *st = &bm->states[si];
            int m_n = st->n_pts;
            if (t == total_beats - 1 && m_n >= 2 && bm->tick_offset + st->pb_pts[m_n - 1] >= bar_durs[bm->bar_idx]) {
                m_n -= 1;
            }
            double mpt_safe = mpt > 1e-6 ? mpt : 1e-6;
            double eff_ms_scale = 0.5 * (mpt / 500.0) + 0.5 * (1.0 / 480.0);
            double hinge_t = 0.5 * (65.0 / mpt_safe) + 0.5 * 62.4;
            double excess_scale = eff_ms_scale * eff_ms_scale * 100.0;
            for (int k = 0; k < k_n; ++k) {
                int ci = bucket_cl[b0 + k];
                double rt_loc = cl_rt_loc[ci];
                double w = clusters[ci].weight;
                for (int j = 0; j < m_n; ++j) {
                    double met_ms = metrical_hierarchy_prior ? st->met_ms[j] : 0.0;
                    double raw_err_t = fabs((double)st->pb_pts[j] - rt_loc);
                    double over_t = raw_err_t - hinge_t;
                    double excess = over_t > 0.0 ? (over_t * over_t) * excess_scale : 0.0;
                    double c = (raw_err_t * eff_ms_scale + met_ms / 500.0 + excess) * w;
                    if (j == m_n - 1 && st->pb_pts[j] == bm->unit && t + 1 < total_beats) {
                        int nb0 = bucket_off[t + 1];
                        int nb1 = bucket_off[t + 2];
                        int add_same = 0;
                        int add_cross = 0;
                        for (int n_pos = nb0; n_pos < nb1; ++n_pos) {
                            int nci = bucket_cl[n_pos];
                            double n_loc = cl_rt_loc[nci];
                            if (n_loc > 75.0) break;
                            double dt_b_ms = ((double)bm->unit + n_loc - rt_loc) * mpt;
                            if (rq_clusters_share_label(&clusters[ci], &clusters[nci], cluster_evs, ev_label_ids, n_labels)) {
                                if (dt_b_ms >= collision_sep_ms) {
                                    int iso_bnd = (k == k_n - 1) && (n_pos == nb0);
                                    if (iso_bnd) {
                                        for (int o = 0; o < k; ++o) {
                                            int co = bucket_cl[b0 + o];
                                            if (rq_cluster_intersects_shared(&clusters[co], &clusters[ci], &clusters[nci], cluster_evs, ev_label_ids, n_labels)) {
                                                if ((rt_loc - cl_rt_loc[co]) <= 160.0) {
                                                    iso_bnd = 0;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    int is_fl = annotate_flam && iso_bnd && (dt_b_ms <= dp_fcap) &&
                                                (dt_b_ms >= flam_min_ms) &&
                                                rq_shared_has_flam_eligible(&clusters[ci], &clusters[nci], cluster_evs, ev_label_ids, label_flam_eligible, n_labels);
                                    if (!is_fl) add_same = 1;
                                }
                            } else if (dt_b_ms >= cross_label_collision_sep_ms) {
                                add_cross = 1;
                            }
                        }
                        if (add_same) c += collision_penalty;
                        else if (add_cross) c += cross_label_collision_penalty;
                    }
                    wb_node[k * RQ_MAX_PTS + j] = c;
                }
            }
            for (int j = 0; j < m_n; ++j) {
                wb_dp[j] = wb_node[j];
                wb_bp[j] = 0;
            }
            for (int k = 1; k < k_n; ++k) {
                int cp = bucket_cl[b0 + k - 1];
                int cc = bucket_cl[b0 + k];
                double rt_p = cl_rt_loc[cp];
                double rt_c = cl_rt_loc[cc];
                double dt_raw = rt_c - rt_p;
                double dt_ms = fabs(dt_raw) * mpt;
                int shared = rq_clusters_share_label(&clusters[cp], &clusters[cc], cluster_evs, ev_label_ids, n_labels);
                int shared_elig = shared ? rq_shared_has_flam_eligible(&clusters[cp], &clusters[cc], cluster_evs, ev_label_ids, label_flam_eligible, n_labels) : 0;
                int iso_pair = shared;
                if (iso_pair) {
                    for (int o = 0; o < k_n; ++o) {
                        if (o == k - 1 || o == k) continue;
                        int co = bucket_cl[b0 + o];
                        if (rq_cluster_intersects_shared(&clusters[co], &clusters[cp], &clusters[cc], cluster_evs, ev_label_ids, n_labels)) {
                            if (fabs(cl_rt_loc[co] - rt_p) <= 160.0 || fabs(cl_rt_loc[co] - rt_c) <= 160.0) {
                                iso_pair = 0;
                                break;
                            }
                        }
                    }
                }
                double w_pair = clusters[cp].weight < clusters[cc].weight ? clusters[cp].weight : clusters[cc].weight;
                for (int j = 0; j < m_n; ++j) {
                    double best_val = 1e300;
                    int best_jp = 0;
                    double node_kj = wb_node[k * RQ_MAX_PTS + j];
                    for (int jp = 0; jp <= j; ++jp) {
                        double val = wb_dp[(k - 1) * RQ_MAX_PTS + jp] + node_kj;
                        if (jp == j) {
                            if (shared) {
                                if (dt_ms >= collision_sep_ms) {
                                    int is_fl = annotate_flam && iso_pair && ((st->sc_pts[j] % 240) == 0) &&
                                                (dt_ms <= dp_fcap) && (dt_ms >= flam_min_ms) && shared_elig;
                                    if (!is_fl) val += collision_penalty;
                                }
                            } else if (dt_ms >= cross_label_collision_sep_ms) {
                                val += cross_label_collision_penalty;
                            }
                        } else if (ioi_regularization_weight > 0.0) {
                            val += ioi_regularization_weight * fabs((double)(st->pb_pts[j] - st->pb_pts[jp]) - dt_raw) * eff_ms_scale * w_pair;
                        }
                        if (val < best_val) {
                            best_val = val;
                            best_jp = jp;
                        }
                    }
                    wb_dp[k * RQ_MAX_PTS + j] = best_val;
                    wb_bp[k * RQ_MAX_PTS + j] = best_jp;
                }
            }
            int best_end = 0;
            double best_end_val = wb_dp[(k_n - 1) * RQ_MAX_PTS];
            for (int j = 1; j < m_n; ++j) {
                double v = wb_dp[(k_n - 1) * RQ_MAX_PTS + j];
                if (v < best_end_val) {
                    best_end_val = v;
                    best_end = j;
                }
            }
            assign_cost[t * 5 + si] = best_end_val;
            int cur_j = best_end;
            for (int k = k_n - 1; k >= 0; --k) {
                assign_sidx[(b0 + k) * 5 + si] = cur_j;
                cur_j = wb_bp[k * RQ_MAX_PTS + cur_j];
            }
            if (bm->meter_group == GRP_Q4 && (st->state_id == ST_S32 || st->state_id == ST_T16 || st->state_id == ST_T8)) {
                int has_prv = (t > 0 && bucket_off[t] > bucket_off[t - 1]);
                double prv_last_loc = has_prv ? (cl_rt_loc[bucket_cl[bucket_off[t] - 1]] - (double)beats[t - 1].unit) : 0.0;
                int has_nxt = (t + 1 < total_beats && bucket_off[t + 2] > bucket_off[t + 1]);
                double nxt_first_loc = has_nxt ? ((double)bm->unit + cl_rt_loc[bucket_cl[bucket_off[t + 1]]]) : 0.0;
                if (st->state_id == ST_S32) {
                    double pen = (sw_mode == 3) ? 0.25 : ((k_n == 1) ? 0.22 : 0.12);
                    for (int k = 0; k < k_n; ++k) {
                        int j = assign_sidx[(b0 + k) * 5 + si];
                        if ((st->sc_pts[j] % 120) == 60) {
                            int ci = bucket_cl[b0 + k];
                            double rt_loc = cl_rt_loc[ci];
                            double d_prev = (k > 0) ? (rt_loc - cl_rt_loc[bucket_cl[b0 + k - 1]])
                                                    : (has_prv ? (rt_loc - prv_last_loc) : 1e9);
                            double d_next = (k + 1 < k_n) ? (cl_rt_loc[bucket_cl[b0 + k + 1]] - rt_loc)
                                                          : (has_nxt ? (nxt_first_loc - rt_loc) : 1e9);
                            double d_min = d_prev < d_next ? d_prev : d_next;
                            if (d_min > 105.0) {
                                best_end_val += pen * clusters[ci].weight;
                            }
                        }
                    }
                } else if (st->state_id == ST_T16) {
                    for (int k = 0; k < k_n; ++k) {
                        int j = assign_sidx[(b0 + k) * 5 + si];
                        if ((st->sc_pts[j] % 240) != 0) {
                            int ci = bucket_cl[b0 + k];
                            double rt_loc = cl_rt_loc[ci];
                            double d_prev = (k > 0) ? (rt_loc - cl_rt_loc[bucket_cl[b0 + k - 1]])
                                                    : (has_prv ? (rt_loc - prv_last_loc) : 1e9);
                            double d_next = (k + 1 < k_n) ? (cl_rt_loc[bucket_cl[b0 + k + 1]] - rt_loc)
                                                          : (has_nxt ? (nxt_first_loc - rt_loc) : 1e9);
                            double d_min = d_prev < d_next ? d_prev : d_next;
                            if (d_min > 105.0) {
                                best_end_val += 0.12 * clusters[ci].weight;
                            }
                        }
                    }
                } else if (sw_mode != 2 && sw_mode != 3 && k_n <= 2) {
                    int has_trip = 0;
                    for (int k = 0; k < k_n; ++k) {
                        int j = assign_sidx[(b0 + k) * 5 + si];
                        int sp = st->sc_pts[j];
                        if (sp == 160 || sp == 320) {
                            has_trip = 1;
                            break;
                        }
                    }
                    if (has_trip) {
                        best_end_val += 0.04;
                    }
                }
                assign_cost[t * 5 + si] = best_end_val;
            }
        }
    }
    free(wb_node); free(wb_dp); free(wb_bp);

    double eb_bonus[3][RQ_N_STATES];
    memset(eb_bonus, 0, sizeof(eb_bonus));
    int n_passes = song_subdivision_prior ? 2 : 1;

    for (int pass = 0; pass < n_passes; ++pass) {
        double dp_prev[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int t = 0; t < total_beats; ++t) {
            const RqBeatMeta *bm = &beats[t];
            int b0 = bucket_off[t];
            int n_cls_b = bucket_off[t + 1] - b0;
            double mpt = bar_mpt[bm->bar_idx];
            double dp_cur[5];
            int bp_cur[5];

            for (int si = 0; si < bm->n_states; ++si) {
                const RqTemplate *st = &bm->states[si];
                double err_col = assign_cost[t * 5 + si];
                int eff_step = st->min_step_ticks;
                if (st->state_id == ST_S16) {
                    int uses_16th = 0;
                    for (int k = 0; k < n_cls_b; ++k) {
                        int j = assign_sidx[(b0 + k) * 5 + si];
                        if ((st->sc_pts[j] % 240) == 120) {
                            uses_16th = 1;
                            break;
                        }
                    }
                    if (!uses_16th) {
                        eff_step = 240;
                    }
                }
                double phys_pen = rq_phys_step_penalty((double)eff_step * mpt);
                double c_pen = st->base_penalty + phys_pen;
                double eb = (pass == 1) ? eb_bonus[bm->meter_group][st->state_id] : 0.0;
                double em;
                if (n_cls_b > 0) {
                    em = err_col + c_pen + eb;
                } else {
                    double base_e = rq_is_primary_empty_state(st->state_id, bm->meter_group, sw_mode) ? 0.0 : c_pen;
                    em = base_e + eb;
                }

                if (t == 0) {
                    dp_cur[si] = em;
                    bp_cur[si] = si;
                } else {
                    const RqBeatMeta *pm = &beats[t - 1];
                    double best_c = 1e300;
                    int best_p = 0;
                    for (int psi = 0; psi < pm->n_states; ++psi) {
                        int pname = pm->states[psi].state_id;
                        int name = st->state_id;
                        double trans = 0.10;
                        if (pname == name) {
                            trans = 0.0;
                        } else if (sw_mode == 3 && ((pname == ST_T8 && name == ST_S32) || (pname == ST_S32 && name == ST_T8))) {
                            trans = 0.10;
                        } else if (rq_is_fine_state(name) || rq_is_fine_state(pname)) {
                            trans = 0.04;
                        } else if (name == ST_T8 || pname == ST_T8) {
                            trans = 0.04;
                        } else if (sw_mode == 1 && ((name == ST_SW16 && pname == ST_S16) || (pname == ST_SW16 && name == ST_S16))) {
                            trans = 0.06;
                        } else if (sw_mode == 2 && ((name == ST_SW8 && pname == ST_S16) || (pname == ST_SW8 && name == ST_S16))) {
                            trans = 0.06;
                        }
                        double cand_c = dp_prev[psi] + trans + em;
                        if (cand_c < best_c) {
                            best_c = cand_c;
                            best_p = psi;
                        }
                    }
                    dp_cur[si] = best_c;
                    bp_cur[si] = best_p;
                }
            }

            for (int si = 0; si < bm->n_states; ++si) {
                dp_prev[si] = dp_cur[si];
                back[t * 5 + si] = bp_cur[si];
            }
        }

        const RqBeatMeta *last_bm = &beats[total_beats - 1];
        int cur_si = 0;
        for (int si = 1; si < last_bm->n_states; ++si) {
            if (dp_prev[si] < dp_prev[cur_si]) {
                cur_si = si;
            }
        }
        for (int t = total_beats - 1; t >= 0; --t) {
            choices[t] = cur_si;
            cur_si = back[t * 5 + cur_si];
        }

        if (pass == 0 && n_passes == 2) {
            int grp_counts[3][RQ_N_STATES];
            int grp_totals[3] = {0, 0, 0};
            int grp_nstates[3] = {0, 0, 0};
            memset(grp_counts, 0, sizeof(grp_counts));
            for (int t = 0; t < total_beats; ++t) {
                const RqBeatMeta *bm = &beats[t];
                grp_nstates[bm->meter_group] = bm->n_states;
                if (bucket_off[t + 1] > bucket_off[t]) {
                    int st_id = bm->states[choices[t]].state_id;
                    grp_counts[bm->meter_group][st_id] += 1;
                    grp_totals[bm->meter_group] += 1;
                }
            }
            for (int t = 0; t < total_beats; ++t) {
                const RqBeatMeta *bm = &beats[t];
                int mg = bm->meter_group;
                int n_tot = grp_totals[mg];
                int n_st = grp_nstates[mg];
                for (int si = 0; si < bm->n_states; ++si) {
                    int sid = bm->states[si].state_id;
                    double p_s = ((double)grp_counts[mg][sid] + eb_smoothing) /
                                 ((double)n_tot + eb_smoothing * (double)n_st);
                    eb_bonus[mg][sid] = -eb_weight * log(p_s);
                }
            }
        }
    }

    for (int t = 0; t < total_beats; ++t) {
        out_beat_states[t] = beats[t].states[choices[t]].state_id;
    }

    RqOutRaw *pb_raw = n_events > 0 ? (RqOutRaw *)malloc((size_t)n_events * sizeof(RqOutRaw)) : NULL;
    RqOutRaw *sc_raw = n_events > 0 ? (RqOutRaw *)malloc((size_t)n_events * sizeof(RqOutRaw)) : NULL;
    if (n_events > 0 && (!pb_raw || !sc_raw)) {
        free(pb_raw); free(sc_raw);
        free(bar_durs); free(bar_mpt); free(bar_n_beats); free(bar_beat_base);
        free(mapped); free(clusters); free(cluster_evs);
        free(beats); free(bucket_cnt); free(bucket_off);
        free(first_in_beat); free(last_in_beat); free(assign_cost);
        free(cl_dst_beat); free(cl_rt_loc); free(bucket_cl); free(assign_sidx);
        free(back); free(choices);
        return -1;
    }

    int raw_cur = 0;
    for (int t = 0; t < total_beats; ++t) {
        const RqBeatMeta *bm = &beats[t];
        int ch_si = choices[t];
        const RqTemplate *st = &bm->states[ch_si];
        int bi = bm->bar_idx;
        int bd = bar_durs[bi];
        int b0 = bucket_off[t];
        int b1 = bucket_off[t + 1];
        for (int c_i = b0; c_i < b1; ++c_i) {
            int ci = bucket_cl[c_i];
            int best_j = assign_sidx[c_i * 5 + ch_si];
            int pb_tk = bm->tick_offset + st->pb_pts[best_j];
            int sc_tk = bm->tick_offset + st->sc_pts[best_j];
            int dst_bi, pb_fin, sc_fin;
            if (pb_tk >= bd) {
                if (bi + 1 < n_bars) {
                    dst_bi = bi + 1; pb_fin = 0; sc_fin = 0;
                } else {
                    int prev_pb = (st->n_pts >= 2) ? st->pb_pts[st->n_pts - 2] : 0;
                    int prev_sc = (st->n_pts >= 2) ? st->sc_pts[st->n_pts - 2] : 0;
                    dst_bi = bi;
                    pb_fin = bm->tick_offset + prev_pb;
                    sc_fin = bm->tick_offset + prev_sc;
                }
            } else {
                dst_bi = bi;
                pb_fin = pb_tk > 0 ? pb_tk : 0;
                sc_fin = sc_tk > 0 ? sc_tk : 0;
            }
            const RqCluster *cl = &clusters[ci];
            for (int k = 0; k < cl->ev_count; ++k) {
                int ev_i = cluster_evs[cl->ev_start + k];
                int lid = ev_label_ids[ev_i];
                pb_raw[raw_cur].bar_idx = dst_bi;
                pb_raw[raw_cur].bar_tick = pb_fin;
                pb_raw[raw_cur].label_id = lid;
                pb_raw[raw_cur].orig_ev_idx = ev_i;
                sc_raw[raw_cur].bar_idx = dst_bi;
                sc_raw[raw_cur].bar_tick = sc_fin;
                sc_raw[raw_cur].label_id = lid;
                sc_raw[raw_cur].orig_ev_idx = ev_i;
                ++raw_cur;
            }
        }
    }

    int flam_pb = 0, flam_sc = 0;
    int n_pb = rq_render_dedup(pb_raw, raw_cur, ev_times, ev_confs, annotate_flam, flam_window_ms, flam_min_ms,
                               out_pb_bar_idx, out_pb_bar_tick, out_pb_ev_idx, out_pb_flam, &flam_pb);
    int n_sc;
    if (sw_mode == 0 || sw_mode == 3) {
        n_sc = n_pb;
        if (n_pb > 0) {
            memcpy(out_sc_bar_idx, out_pb_bar_idx, (size_t)n_pb * sizeof(int));
            memcpy(out_sc_bar_tick, out_pb_bar_tick, (size_t)n_pb * sizeof(int));
            memcpy(out_sc_ev_idx, out_pb_ev_idx, (size_t)n_pb * sizeof(int));
            memcpy(out_sc_flam, out_pb_flam, (size_t)n_pb * sizeof(uint8_t));
        }
    } else {
        n_sc = rq_render_dedup(sc_raw, raw_cur, ev_times, ev_confs, annotate_flam, flam_window_ms, flam_min_ms,
                               out_sc_bar_idx, out_sc_bar_tick, out_sc_ev_idx, out_sc_flam, &flam_sc);
    }
    (void)flam_sc;

    free(pb_raw); free(sc_raw);
    free(bar_durs); free(bar_mpt); free(bar_n_beats); free(bar_beat_base);
    free(mapped); free(clusters); free(cluster_evs);
    free(beats); free(bucket_cnt); free(bucket_off);
    free(first_in_beat); free(last_in_beat); free(assign_cost);
    free(cl_dst_beat); free(cl_rt_loc); free(bucket_cl); free(assign_sidx);
    free(back); free(choices);

    if (n_pb < 0 || n_sc < 0) return -1;

    out_counts[0] = total_beats;
    out_counts[1] = n_pb;
    out_counts[2] = n_sc;
    out_counts[3] = flam_pb;
    out_diag[0] = debias_ticks;
    out_diag[1] = debias_ms;
    out_diag[2] = (sw_mode == 3) ? 0.0 : (double)sw_mode;
    out_diag[3] = sw_pb_ratio;
    out_diag[4] = sw8_feel_ratio;
    out_diag[5] = (double)sw_n_off;
    out_diag[6] = sw_er;
    out_diag[7] = sw_e50;
    return 0;
}
