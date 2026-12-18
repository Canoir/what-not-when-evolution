#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// OMNI-WORLD: Unified Pure-Physics Planet from ZERO creatures (pop = 0)
// Evolves W1..W7 with ZERO hardcoded role/tech labels or milestone rewards inside physics!

namespace ow {

constexpr int GRID_W = 48;
constexpr int GRID_H = 48;
constexpr int N_TILES = GRID_W * GRID_H;

constexpr int N_IN = 16;
constexpr int N_HID = 12;
constexpr int N_OUT = 10;
// W_ih(12*16=192) + W_hh(12*12=144) + b_h(12) + W_ho(10*12=120) + b_o(10) = 478
constexpr int N_WEIGHTS = N_HID * N_IN + N_HID * N_HID + N_HID + N_OUT * N_HID + N_OUT;

constexpr int NUM_BINS = 8;
constexpr int NUM_CTX = 4;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline double next_double() {
        return (next64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline uint32_t uniform_int(uint32_t n) {
        return static_cast<uint32_t>((next64() >> 32) * uint64_t(n) >> 32);
    }
    inline double next_gauss(double sigma) {
        double u1 = std::max(1e-12, next_double());
        double u2 = next_double();
        return sigma * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

struct Config {
    int ticks = 22000;
    int zero_lightning_tick = 15000;
    double alpha_diff = 0.15;
    double alpha_cool = 0.085;
    double wall_thresh = 2.15;
    double wall_factor = 0.68;

    double m_cap = 2.5;
    double m_refill = 0.015;
    double p_c_spont = 0.0005;
    double d_c_spont = 0.05;
    double k_cat = 0.058;
    double decay_c = 0.028;
    double diff_c = 0.04;
    double c_crit = 2.2;
    double m_crit = 1.2;

    double f_cap = 20.0;
    double f_grow_cap = 1.95;
    double u_cap = 20.0;
    double k_grow = 0.25;
    double t_ign = 3.40;
    double k_ox = 0.11;
    double q_ox = 14.5;
    double p_spark = 0.010;

    double carry_max = 3.5;
    double init_energy = 12.0;
    double split_energy = 24.0;
    double split_heat = 0.50;
    double death_energy = 0.40;
    double mut_prob = 0.12;
    double mut_sigma = 0.12;

    double basal_cost = 0.006;
    double cold_coeff = 0.024;
    double burn_thresh = 4.5;
    double burn_coeff = 0.55;
    double step_cost = 0.012;
    double turn_cost = 0.006;
    double work_cost = 0.35;
    double work_fuel_min = 2.25;
    double dT_work = 1.24;
    double emit_cost = 0.002;

    bool no_catalysis = false;
    bool clueless = false;
    bool no_exothermic = false;
    bool no_signals = false;
    bool no_marks = false;
    int sample_interval = 250;
};

struct Creature {
    uint64_t id = 0;
    int x = 0;
    int y = 0;
    int dir = 0;
    double energy = 12.0;
    double carried_F = 0.0;
    std::array<float, N_WEIGHTS> weights{};
    std::array<double, N_HID> hid{};
    double last_emitted_val = 0.0;
    double last_energy_delta = 0.0;

    // Observer-only tracking (never read by physics)
    double gain_raw_F = 0.0;
    double gain_soft_U = 0.0;
    double gain_bite = 0.0;
    double gain_detritus = 0.0;
    int last_emitted_bin = -1;
    int age = 0;
    uint32_t lineage = 0;
};

static inline int wrap_x(int x) { return (x + GRID_W) % GRID_W; }
static inline int wrap_y(int y) { return (y + GRID_H) % GRID_H; }
static inline int tile_idx(int x, int y) { return wrap_y(y) * GRID_W + wrap_x(x); }

static inline double ambient_T(int x, int y, int t) {
    constexpr double TWO_PI = 6.2831853071795864769;
    double season = 0.5 + 0.5 * std::sin(TWO_PI * static_cast<double>(t) / 1800.0);
    double spatial = 0.12 * std::cos(TWO_PI * (static_cast<double>(x) / GRID_W - static_cast<double>(t) / 2400.0))
                   + 0.10 * std::sin(TWO_PI * static_cast<double>(y) / GRID_H);
    return std::clamp(0.12 + 0.72 * season + spatial, 0.0, 1.05);
}

static inline int quantize_bin(double v) {
    int b = static_cast<int>(std::floor((v + 1.0) * 4.0));
    return std::clamp(b, 0, NUM_BINS - 1);
}

static inline int classify_trophic(const Creature& c) {
    double tot = c.gain_raw_F + c.gain_soft_U + c.gain_bite;
    if (tot < 0.2) return 3;
    double bf = c.gain_bite / tot;
    double df = c.gain_detritus / tot;
    double gf = (c.gain_raw_F + std::max(0.0, c.gain_soft_U - c.gain_detritus)) / tot;
    if (bf > 0.25) return 1;      // Biter/Hunter
    if (df > 0.20) return 2;      // Detritus/Scavenger
    if (gf > 0.65) return 0;      // Primary Grazer
    return 3;                     // Mixed/Omnivore
}

template <int R, int C>
static double compute_mi(const std::array<std::array<int, C>, R>& tbl, int& tot_out) {
    int tot = 0;
    std::array<int, R> rs{};
    std::array<int, C> cs{};
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            int v = tbl[r][c];
            tot += v;
            rs[r] += v;
            cs[c] += v;
        }
    }
    tot_out = tot;
    if (tot < 40) return 0.0;
    double mi = 0.0;
    double dt = static_cast<double>(tot);
    for (int r = 0; r < R; ++r) {
        if (rs[r] == 0) continue;
        for (int c = 0; c < C; ++c) {
            int v = tbl[r][c];
            if (v == 0) continue;
            double pxy = v / dt;
            mi += pxy * std::log2(pxy / ((rs[r] / dt) * (cs[c] / dt)));
        }
    }
    return std::max(0.0, mi);
}

template <int R, int C>
static double compute_shuffled_mi(const std::array<std::array<int, C>, R>& tbl, uint64_t seed) {
    std::vector<int> rows, cols;
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
            for (int m = 0; m < tbl[r][c]; ++m) {
                rows.push_back(r);
                cols.push_back(c);
            }
        }
    }
    int tot = static_cast<int>(rows.size());
    if (tot < 40) return 0.0;
    SplitMix64 rng(seed);
    double sum = 0.0;
    constexpr int NS = 10;
    std::array<std::array<int, C>, R> shuf{};
    for (int s = 0; s < NS; ++s) {
        for (auto& r : shuf) r.fill(0);
        for (int i = tot - 1; i > 0; --i) {
            int j = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(i + 1)));
            std::swap(cols[i], cols[j]);
        }
        for (int i = 0; i < tot; ++i) shuf[rows[i]][cols[i]]++;
        int dummy = 0;
        sum += compute_mi<R, C>(shuf, dummy);
    }
    return sum / NS;
}

// Small Ridge Regression solver for W7 World-Model Gain
static double fit_ridge_r2(const std::vector<std::vector<double>>& X_tr, const std::vector<double>& y_tr,
                           const std::vector<std::vector<double>>& X_te, const std::vector<double>& y_te,
                           double lam = 2.0) {
    int n_tr = static_cast<int>(X_tr.size());
    int n_te = static_cast<int>(X_te.size());
    if (n_tr < 50 || n_te < 20) return 0.0;
    int D = static_cast<int>(X_tr[0].size()); // includes bias at D-1

    std::vector<std::vector<double>> A(D, std::vector<double>(D + 1, 0.0));
    for (int i = 0; i < n_tr; ++i) {
        for (int r = 0; r < D; ++r) {
            double xr = X_tr[i][r];
            A[r][D] += xr * y_tr[i];
            for (int c = r; c < D; ++c) {
                A[r][c] += xr * X_tr[i][c];
            }
        }
    }
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < r; ++c) A[r][c] = A[c][r];
        if (r < D - 1) A[r][r] += lam;
        else A[r][r] += 1e-6;
    }

    // Gaussian elimination with partial pivoting
    for (int col = 0; col < D; ++col) {
        int piv = col;
        for (int r = col + 1; r < D; ++r) {
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        }
        std::swap(A[col], A[piv]);
        double diag = A[col][col];
        if (std::abs(diag) < 1e-12) continue;
        for (int c = col; c <= D; ++c) A[col][c] /= diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            for (int c = col; c <= D; ++c) A[r][c] -= f * A[col][c];
        }
    }

    double ym = 0.0;
    for (double v : y_te) ym += v;
    ym /= n_te;
    double ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < n_te; ++i) {
        double pred = 0.0;
        for (int d = 0; d < D; ++d) pred += A[d][D] * X_te[i][d];
        double err = y_te[i] - pred;
        double dv = y_te[i] - ym;
        ss_res += err * err;
        ss_tot += dv * dv;
    }
    if (ss_tot < 1e-12) return 0.0;
    return std::clamp(1.0 - ss_res / ss_tot, -1.0, 1.0);
}

struct TrajPoint {
    int tick = 0;
    int pop = 0;
    int cat_tiles = 0;
    int hot_tiles = 0;
    double mean_T = 0.0;
    double total_U = 0.0;
    std::array<int, 4> roles{};
    double chase_rate = 0.0;
    double flee_rate = 0.0;
    double halo_enrich = 0.0;
    double shelter_enrich = 0.0;
    double mi_emit = 0.0;
    double mi_emit_null = 0.0;
    double mi_hear = 0.0;
    double mi_hear_null = 0.0;
    double mi_mark = 0.0;
    double mi_mark_null = 0.0;
};

struct WorldSummary {
    uint64_t seed = 0;
    bool extinct = false;
    int pop_end = 0;
    std::array<int, 4> role_counts_end{};
    int w1_tick = -1;
    int w2_tick = -1;
    int w3_tick = -1;
    int w4_tick = -1;
    int w5_tick = -1;
    int w6_tick = -1;
    int w7_tick = -1;

    int total_births = 0;
    int zl_ignitions_all = 0;
    int zl_ignitions_sustained = 0;
    double total_U_eaten = 0.0;
    double winter_halo_enrich = 0.0;
    double winter_shelter_enrich = 0.0;
    double chase_rate_end = 0.0;
    double flee_rate_end = 0.0;
    double mi_emit_end = 0.0, mi_emit_null_end = 0.0;
    double mi_hear_end = 0.0, mi_hear_null_end = 0.0;
    double mi_mark_end = 0.0, mi_mark_null_end = 0.0;
    std::array<int, NUM_CTX> dialect_pitch{-1, -1, -1, -1};
    double w7_synergy_bits = 0.0;
    double w7_r2_sensors = 0.0;
    double w7_r2_hid = 0.0;
    double w7_world_model_gain = 0.0;

    std::vector<float> champion_weights;
    std::vector<TrajPoint> trajectory;
};

class World {
public:
    Config cfg;
    SplitMix64 rng;
    int tick = 0;
    uint64_t next_id = 1;
    uint32_t next_lineage = 1;

    std::array<double, N_TILES> T{}, T_next{};
    std::array<double, N_TILES> M{};
    std::array<double, N_TILES> C{}, C_next{};
    std::array<double, N_TILES> F{};
    std::array<double, N_TILES> U{};
    std::array<double, N_TILES> S_str{}, S_val{}, S_str_n{}, S_val_n{};
    std::array<double, N_TILES> K_str{}, K_val{};
    std::array<int, N_TILES> occ{};

    std::vector<Creature> creatures;

    // Observer-only fields & counters (NEVER read by physics!)
    std::array<double, N_TILES> obs_detritus_pool{};
    std::array<uint64_t, N_TILES> obs_S_sender{};
    std::array<uint64_t, N_TILES> obs_K_sender{};
    std::array<int, N_TILES> obs_hotspot_cause{}; // 0:none, 1:spark, 2:work
    std::array<int, N_TILES> obs_hotspot_dur{};
    std::array<bool, N_TILES> obs_hotspot_counted{};

    int w1_t = -1, w2_t = -1, w3_t = -1, w4_t = -1, w5_t = -1, w6_t = -1, w7_t = -1;
    int total_births = 0;
    int zl_all = 0;
    int zl_sustained = 0;
    double total_U_eaten = 0.0;

    // Winter occupancy observer accumulators
    double winter_tiles_tot = 0.0, winter_halo_tiles = 0.0, winter_shelter_tiles = 0.0;
    double winter_org_tot = 0.0, winter_org_halo = 0.0, winter_org_shelter = 0.0;

    // Window observer buffers
    int chase_opp = 0, flee_opp = 0;
    double chase_sum = 0.0, flee_sum = 0.0;
    std::array<std::array<int, NUM_CTX>, NUM_BINS> emit_ctx{};
    std::array<std::array<int, 8>, NUM_BINS> hear_act{};
    std::array<std::array<int, 8>, NUM_BINS> mark_act{};
    std::array<std::array<int, NUM_CTX>, NUM_BINS> dialect_accum{};
    std::array<int, NUM_CTX> last_dialect{-1, -1, -1, -1};

    // W7 observer buffers (final 1000 ticks)
    std::array<std::array<int, 8>, 9> tf_act{};
    std::array<std::array<int, 8>, 3> t_act{};
    std::array<std::array<int, 8>, 3> f_act{};
    struct StepRec {
        uint64_t cid;
        int tick;
        std::array<double, N_IN> sens;
        std::array<double, N_HID> hid;
        double T_here;
        double U_here;
    };
    std::unordered_map<uint64_t, std::vector<StepRec>> w7_hist;
    std::vector<std::vector<double>> w7_X_sens, w7_X_hid;
    std::vector<double> w7_y_T, w7_y_U;

    TrajPoint last_tp;

    World(const Config& c, uint64_t seed) : cfg(c), rng(seed) {
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                T[y * GRID_W + x] = ambient_T(x, y, 0);
            }
        }
        M.fill(1.0);
        C.fill(0.0);
        F.fill(0.0);
        U.fill(0.0);
        S_str.fill(0.0);
        S_val.fill(0.0);
        K_str.fill(0.0);
        K_val.fill(0.0);
        occ.fill(-1);
        obs_detritus_pool.fill(0.0);
        obs_S_sender.fill(0);
        obs_K_sender.fill(0);
        obs_hotspot_cause.fill(0);
        obs_hotspot_dur.fill(0);
        obs_hotspot_counted.fill(false);
        last_tp = make_traj_point();
    }

    void reset_window() {
        chase_opp = flee_opp = 0;
        chase_sum = flee_sum = 0.0;
        for (auto& r : emit_ctx) r.fill(0);
        for (auto& r : hear_act) r.fill(0);
        for (auto& r : mark_act) r.fill(0);
    }

    // PURE PHYSICS TICK: Zero forbidden identifiers or milestone rewards!
    void run_tick() {
        static constexpr int dx[4] = {0, 1, 0, -1};
        static constexpr int dy[4] = {-1, 0, 1, 0};

        std::array<bool, N_TILES> spark_tile{};
        std::array<bool, N_TILES> work_tile{};
        std::array<double, N_TILES> prev_T = T;

        // 1. Natural static sparks during t < zero_lightning_tick
        if (tick < cfg.zero_lightning_tick && rng.next_double() < cfg.p_spark) {
            int ti = static_cast<int>(rng.uniform_int(N_TILES));
            if (F[ti] >= 1.2) {
                T[ti] = std::max(T[ti], cfg.t_ign + 1.2);
                spark_tile[ti] = true;
            }
        }

        // 2. Thermal diffusion, windbreak wall insulation cooling, biomass growth, thermal softening, oxidation, prebiotic soup
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                int ti = y * GRID_W + x;
                double tamb = ambient_T(x, y, tick);
                int nN = tile_idx(x, y - 1), nE = tile_idx(x + 1, y);
                int nS = tile_idx(x, y + 1), nW = tile_idx(x - 1, y);
                double t_nbr = 0.25 * (T[nN] + T[nE] + T[nS] + T[nW]);
                int dense_walls = (F[nN] >= cfg.wall_thresh) + (F[nE] >= cfg.wall_thresh)
                                + (F[nS] >= cfg.wall_thresh) + (F[nW] >= cfg.wall_thresh);
                double cool_eff = (T[ti] < cfg.t_ign && dense_walls > 0)
                                  ? (cfg.alpha_cool * std::pow(cfg.wall_factor, dense_walls)) : cfg.alpha_cool;
                double t_new = T[ti] + cfg.alpha_diff * (t_nbr - T[ti]) - cool_eff * (T[ti] - tamb);

                // Oxidation reaction when T >= t_ign
                if (!cfg.no_exothermic && T[ti] >= cfg.t_ign && F[ti] > 0.0) {
                    double ramp = std::clamp(0.55 + 0.45 * ((T[ti] - cfg.t_ign) / 1.5), 0.55, 1.0);
                    double r_ox = std::min(F[ti], cfg.k_ox * std::min(F[ti], 1.0) * ramp);
                    F[ti] -= r_ox;
                    t_new += cfg.q_ox * r_ox;
                }
                T_next[ti] = std::clamp(t_new, 0.0, 12.0);

                // Biomass growth (natural turf saturates at f_grow_cap < work_fuel_min < wall_thresh)
                if (tamb > 0.20 && F[ti] < cfg.f_grow_cap) {
                    F[ti] = std::min(cfg.f_grow_cap, F[ti] + cfg.k_grow * (tamb - 0.15) * (1.0 - F[ti] / cfg.f_grow_cap));
                }

                // Thermal bond softening F -> U (strictly T >= 1.20 > summer ambient <= 1.05!)
                if (T[ti] >= 1.20 && T[ti] <= 5.5 && F[ti] > 0.01) {
                    double conv = std::min(F[ti], 0.09 * F[ti] * std::min(1.0, (T[ti] - 1.0) / 2.0));
                    double room = cfg.u_cap - U[ti];
                    conv = std::min(conv, room);
                    F[ti] -= conv;
                    U[ti] += conv;
                } else if (T[ti] > 5.5 && U[ti] > 0.0) {
                    U[ti] *= 0.85;
                }

                // Prebiotic soup M and catalyst C
                if (M[ti] < cfg.m_cap) {
                    double sun = std::max(0.05, tamb);
                    M[ti] = std::min(cfg.m_cap, M[ti] + cfg.m_refill * sun * (1.0 - M[ti] / cfg.m_cap));
                }
                double c_nbr = 0.25 * (
                    C[tile_idx(x, y - 1)] + C[tile_idx(x + 1, y)] +
                    C[tile_idx(x, y + 1)] + C[tile_idx(x - 1, y)]
                );
                double dc = cfg.diff_c * (c_nbr - C[ti]) - cfg.decay_c * C[ti];
                if (!cfg.no_catalysis) {
                    dc += cfg.k_cat * C[ti] * M[ti] / (1.0 + C[ti]);
                }
                double c_new = std::max(0.0, C[ti] + dc);
                if (tamb >= 0.45 && M[ti] >= 0.5 && rng.next_double() < cfg.p_c_spont) {
                    c_new += cfg.d_c_spont;
                }
                C_next[ti] = std::min(8.0, c_new);
            }
        }
        T = T_next;
        C = C_next;

        // 3. Vesicle nucleation (abiogenesis from dead soup, pop=0 at t=0!)
        // Active during prebiotic window (tick < 4000, pop < 150); mitosis drives all subsequent evolution.
        if (creatures.size() < 150 && tick < 5000) {
            for (int ti = 0; ti < N_TILES; ++ti) {
                if (occ[ti] < 0 && T[ti] >= 0.55 && T[ti] <= 3.5 && C[ti] >= cfg.c_crit && M[ti] >= cfg.m_crit) {
                    C[ti] -= cfg.c_crit;
                    M[ti] -= cfg.m_crit;
                    Creature cr;
                    cr.id = next_id++;
                    cr.x = ti % GRID_W;
                    cr.y = ti / GRID_W;
                    cr.dir = static_cast<int>(rng.uniform_int(4));
                    cr.energy = cfg.init_energy;
                    cr.lineage = next_lineage++;
                    for (float& w : cr.weights) w = static_cast<float>(rng.next_gauss(0.4));
                    occ[ti] = static_cast<int>(creatures.size());
                    creatures.push_back(std::move(cr));
                    total_births++;
                    if (creatures.size() >= 150) break;
                }
            }
        }

        // 4. Signal diffusion S & durable mark decay K
        if (!cfg.no_signals) {
            for (int y = 0; y < GRID_H; ++y) {
                for (int x = 0; x < GRID_W; ++x) {
                    int ti = y * GRID_W + x;
                    double cs = S_str[ti], cv = S_val[ti];
                    double ns = 0.0, nvs = 0.0;
                    for (int oy = -1; oy <= 1; ++oy) {
                        for (int ox = -1; ox <= 1; ++ox) {
                            if (ox == 0 && oy == 0) continue;
                            int ni = tile_idx(x + ox, y + oy);
                            ns += S_str[ni];
                            nvs += S_str[ni] * S_val[ni];
                        }
                    }
                    double sn = (0.45 * cs + 0.55 * (ns / 8.0)) * 0.72;
                    if (sn < 1e-4) {
                        S_str_n[ti] = 0.0;
                        S_val_n[ti] = 0.0;
                        obs_S_sender[ti] = 0;
                    } else {
                        double ws = 0.45 * cs + (0.55 / 8.0) * ns;
                        S_str_n[ti] = std::min(1.0, sn);
                        S_val_n[ti] = ws > 1e-9 ? std::clamp((0.45 * cs * cv + (0.55 / 8.0) * nvs) / ws, -1.0, 1.0) : 0.0;
                    }
                }
            }
            S_str = S_str_n;
            S_val = S_val_n;
        }
        if (!cfg.no_marks) {
            for (int ti = 0; ti < N_TILES; ++ti) {
                K_str[ti] *= 0.993;
                if (K_str[ti] < 1e-4) { K_str[ti] = 0.0; K_val[ti] = 0.0; obs_K_sender[ti] = 0; }
            }
        }

        // 5. Creature updates in random order
        int n_cur = static_cast<int>(creatures.size());
        std::vector<int> order(n_cur);
        std::iota(order.begin(), order.end(), 0);
        for (int i = n_cur - 1; i > 0; --i) {
            int j = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(i + 1)));
            std::swap(order[i], order[j]);
        }

        std::vector<Creature> newborns;
        for (int ci : order) {
            Creature& c = creatures[ci];
            if (c.energy <= cfg.death_energy) continue;
            c.age++;
            double start_e = c.energy;

            int here = tile_idx(c.x, c.y);
            int fx = wrap_x(c.x + dx[c.dir]);
            int fy = wrap_y(c.y + dy[c.dir]);
            int front = fy * GRID_W + fx;
            int left_dir = (c.dir + 3) & 3;
            int right_dir = (c.dir + 1) & 3;
            int left_t = tile_idx(c.x + dx[left_dir], c.y + dy[left_dir]);
            int right_t = tile_idx(c.x + dx[right_dir], c.y + dy[right_dir]);

            int neigh_cnt = 0;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    if (occ[tile_idx(c.x + ox, c.y + oy)] >= 0) neigh_cnt++;
                }
            }
            int f_occ = occ[front];
            double f_rel = f_occ >= 0 ? (0.5 + 0.4 * std::tanh((creatures[f_occ].energy - c.energy) / 12.0)) : 0.0;
            double tamb = ambient_T(c.x, c.y, tick);

            std::array<double, N_IN> inp = {
                std::clamp(c.energy / cfg.split_energy, 0.0, 2.0) - 0.5,
                c.carried_F / cfg.carry_max,
                T[here] / 5.0,
                (T[front] - T[here]) / 3.0,
                (T[left_t] - T[right_t]) / 3.0,
                F[here] / 10.0,
                F[front] / 10.0,
                U[here] / 10.0,
                U[front] / 10.0,
                f_rel,
                neigh_cnt / 8.0,
                cfg.no_signals ? 0.0 : S_str[here],
                cfg.no_signals ? 0.0 : S_val[here],
                cfg.no_marks ? 0.0 : K_str[here],
                cfg.no_marks ? 0.0 : K_val[here],
                0.5 * (tamb - 0.5) + 0.5 * std::tanh(c.last_energy_delta)
            };

            std::array<double, N_HID> next_h{};
            const float* W = c.weights.data();
            constexpr int off_hh = N_HID * N_IN;
            constexpr int off_bh = off_hh + N_HID * N_HID;
            constexpr int off_ho = off_bh + N_HID;
            constexpr int off_bo = off_ho + N_OUT * N_HID;
            for (int h = 0; h < N_HID; ++h) {
                double acc = W[off_bh + h];
                const float* wi = W + h * N_IN;
                for (int k = 0; k < N_IN; ++k) acc += wi[k] * inp[k];
                const float* wh = W + off_hh + h * N_HID;
                for (int k = 0; k < N_HID; ++k) acc += wh[k] * c.hid[k];
                next_h[h] = std::tanh(acc);
            }
            c.hid = next_h;

            std::array<double, N_OUT> out{};
            for (int o = 0; o < N_OUT; ++o) {
                double acc = W[off_bo + o];
                const float* wo = W + off_ho + o * N_HID;
                for (int h = 0; h < N_HID; ++h) acc += wo[h] * next_h[h];
                out[o] = std::tanh(acc);
            }

            // Observer pre-step snapshot
            int role_now = classify_trophic(c);
            int nearest_opp_d = 99, opp_x = 0, opp_y = 0;
            for (int oy = -4; oy <= 4; ++oy) {
                for (int ox = -4; ox <= 4; ++ox) {
                    int d = std::abs(ox) + std::abs(oy);
                    if (d < 2 || d > 4) continue;
                    int oi = occ[tile_idx(c.x + ox, c.y + oy)];
                    if (oi < 0) continue;
                    int orole = classify_trophic(creatures[oi]);
                    bool is_opp = (role_now == 1) ? (orole != 1) : (orole == 1);
                    if (is_opp && d < nearest_opp_d) {
                        nearest_opp_d = d;
                        opp_x = creatures[oi].x;
                        opp_y = creatures[oi].y;
                    }
                }
            }

            // Basal + thermal metabolic burn (no artificial body-heat cooker)
            double t_h = T[here];
            double therm_cost = cfg.basal_cost;
            if (t_h < 1.0) therm_cost += cfg.cold_coeff * (1.0 - t_h);
            else if (t_h > cfg.burn_thresh) therm_cost += cfg.burn_coeff * (t_h - cfg.burn_thresh);

            // Single 8-way action argmax over out[0..7]:
            // 0:stay, 1:step_forward, 2:turn_left, 3:turn_right, 4:eat, 5:pickup_F, 6:drop_F_front, 7:work_front
            int act8 = 0;
            double best_act = out[0];
            for (int a = 1; a < 8; ++a) {
                if (out[a] > best_act) { best_act = out[a]; act8 = a; }
            }
            if (act8 == 1) therm_cost += cfg.step_cost;
            else if (act8 == 2 || act8 == 3) therm_cost += cfg.turn_cost;
            c.energy -= std::min(c.energy, therm_cost);

            int old_x = c.x, old_y = c.y;
            if (c.energy > cfg.death_energy) {
                if (act8 == 1 && occ[front] < 0) {
                    occ[here] = -1;
                    c.x = fx; c.y = fy;
                    here = front;
                    occ[here] = ci;
                    fx = wrap_x(c.x + dx[c.dir]);
                    fy = wrap_y(c.y + dy[c.dir]);
                    front = fy * GRID_W + fx;
                } else if (act8 == 2) {
                    c.dir = left_dir;
                    fx = wrap_x(c.x + dx[c.dir]);
                    fy = wrap_y(c.y + dy[c.dir]);
                    front = fy * GRID_W + fx;
                } else if (act8 == 3) {
                    c.dir = right_dir;
                    fx = wrap_x(c.x + dx[c.dir]);
                    fy = wrap_y(c.y + dy[c.dir]);
                    front = fy * GRID_W + fx;
                }
            }

            // Observer arms-race & non-self-echo hear/mark contingencies
            if (nearest_opp_d <= 4 && act8 == 1 && (c.x != old_x || c.y != old_y)) {
                int sdx = c.x - old_x; if (sdx > GRID_W / 2) sdx -= GRID_W; if (sdx < -GRID_W / 2) sdx += GRID_W;
                int sdy = c.y - old_y; if (sdy > GRID_H / 2) sdy -= GRID_H; if (sdy < -GRID_H / 2) sdy += GRID_H;
                int vx = opp_x - old_x; if (vx > GRID_W / 2) vx -= GRID_W; if (vx < -GRID_W / 2) vx += GRID_W;
                int vy = opp_y - old_y; if (vy > GRID_H / 2) vy -= GRID_H; if (vy < -GRID_H / 2) vy += GRID_H;
                double nm = std::sqrt(static_cast<double>(vx * vx + vy * vy));
                double al = nm > 1e-9 ? (sdx * vx + sdy * vy) / nm : 0.0;
                if (role_now == 1) { chase_opp++; chase_sum += al; }
                else { flee_opp++; flee_sum += (-al); }
            }
            if (!cfg.no_signals && S_str[here] > 0.05 && obs_S_sender[here] != 0 && obs_S_sender[here] != c.id) {
                hear_act[quantize_bin(S_val[here])][act8]++;
            }
            if (!cfg.no_marks && K_str[here] > 0.05 && obs_K_sender[here] != 0 && obs_K_sender[here] != c.id) {
                mark_act[quantize_bin(K_val[here])][act8]++;
            }

            // Execute chosen physical action (4..7)
            if (c.energy > cfg.death_energy) {
                if (act8 == 4) { // eat
                    if (U[here] > 0.05) {
                        double take = std::min(1.8, U[here]);
                        U[here] -= take;
                        double g = 0.90 * take;
                        c.energy += g;
                        c.gain_soft_U += g;
                        total_U_eaten += take;
                        double det_take = std::min(take, obs_detritus_pool[here]);
                        obs_detritus_pool[here] -= det_take;
                        c.gain_detritus += 0.90 * det_take;
                    } else if (F[here] > 0.05) {
                        double take = std::min(1.9, F[here]);
                        F[here] -= take;
                        double g = 0.28 * take;
                        c.energy += g;
                        c.gain_raw_F += g;
                    }
                } else if (act8 == 5) { // pickup_F
                    double space = cfg.carry_max - c.carried_F;
                    if (space > 0.05 && F[here] > 0.05) {
                        double take = std::min({1.5, space, F[here]});
                        F[here] -= take;
                        c.carried_F += take;
                    }
                } else if (act8 == 6) { // drop_F_front
                    if (c.carried_F > 0.05) {
                        double drop = std::min({1.5, c.carried_F, cfg.f_cap - F[front]});
                        c.carried_F -= drop;
                        F[front] += drop;
                        if (!cfg.no_marks) {
                            double oldk = K_str[front];
                            double nk = std::min(1.0, oldk + 0.35);
                            K_val[front] = std::clamp((oldk * K_val[front] + 0.35 * 0.5) / std::max(1e-9, oldk + 0.35), -1.0, 1.0);
                            K_str[front] = nk;
                            obs_K_sender[front] = c.id;
                        }
                    }
                } else if (act8 == 7) { // work_front
                    double paid = std::min(c.energy, cfg.work_cost);
                    c.energy -= paid;
                    int vi = occ[front];
                    if (vi >= 0 && creatures[vi].energy > cfg.death_energy) {
                        Creature& v = creatures[vi];
                        double stolen = std::min(1.8, 0.35 * v.energy);
                        v.energy -= stolen;
                        double g = 0.70 * stolen;
                        c.energy += g;
                        c.gain_bite += g;
                        double spill = 0.20 * stolen;
                        double add_u = std::min(spill, cfg.u_cap - U[front]);
                        U[front] += add_u;
                        obs_detritus_pool[front] += add_u;
                    } else if (F[front] >= cfg.work_fuel_min) {
                        T[front] = std::min(12.0, T[front] + cfg.dT_work);
                        work_tile[front] = true;
                        if (!cfg.no_marks) {
                            double oldk = K_str[front];
                            double nk = std::min(1.0, oldk + 0.40);
                            K_val[front] = std::clamp((oldk * K_val[front] - 0.40 * 0.5) / std::max(1e-9, oldk + 0.40), -1.0, 1.0);
                            K_str[front] = nk;
                            obs_K_sender[front] = c.id;
                        }
                    }
                }
            }

            // Signal & mark stamping
            if (!cfg.no_signals && out[8] > 0.1 && c.energy > cfg.death_energy + cfg.emit_cost) {
                c.energy -= cfg.emit_cost;
                double pitch = std::clamp(out[9], -1.0, 1.0);
                int pbin = quantize_bin(pitch);
                c.last_emitted_val = pitch;
                c.last_emitted_bin = pbin;

                // Observer context tagging
                int ctx = 0;
                if (c.energy < 6.0) ctx = 2;
                else if (f_occ >= 0) ctx = 1;
                else if (U[here] >= 1.5) ctx = 3;
                else ctx = 0;
                emit_ctx[pbin][ctx]++;

                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        int ni = tile_idx(c.x + ox, c.y + oy);
                        double add_s = (ox == 0 && oy == 0) ? 0.50 : 0.22;
                        double old_s = S_str[ni];
                        S_val[ni] = (old_s * S_val[ni] + add_s * pitch) / std::max(1e-9, old_s + add_s);
                        S_str[ni] = std::min(1.0, old_s + add_s);
                        obs_S_sender[ni] = c.id;
                    }
                }
                if (!cfg.no_marks) {
                    double oldk = K_str[here];
                    K_val[here] = std::clamp((oldk * K_val[here] + 0.35 * pitch) / std::max(1e-9, oldk + 0.35), -1.0, 1.0);
                    K_str[here] = std::min(1.0, oldk + 0.35);
                    obs_K_sender[here] = c.id;
                }
            } else {
                c.last_emitted_bin = -1;
            }

            c.last_energy_delta = c.energy - start_e;

            // Observer W7 sample recording in final 1000 ticks
            if (tick >= cfg.ticks - 1000) {
                int tb = (T[here] < 1.2) ? 0 : (T[here] < 3.4) ? 1 : 2;
                int fb = (F[here] < 1.0) ? 0 : (F[here] < cfg.work_fuel_min) ? 1 : 2;
                tf_act[tb * 3 + fb][act8]++;
                t_act[tb][act8]++;
                f_act[fb][act8]++;
                auto& hvec = w7_hist[c.id];
                hvec.push_back({c.id, tick, inp, c.hid, T[here], U[here]});
                if (hvec.size() > 10 && hvec[hvec.size() - 9].tick == tick - 8 && w7_X_sens.size() < 4000) {
                    const auto& prev = hvec[hvec.size() - 9];
                    std::vector<double> xs(prev.sens.begin(), prev.sens.end());
                    xs.push_back(1.0);
                    std::vector<double> xh(prev.hid.begin(), prev.hid.end());
                    xh.push_back(1.0);
                    w7_X_sens.push_back(std::move(xs));
                    w7_X_hid.push_back(std::move(xh));
                    w7_y_T.push_back(T[here]);
                    w7_y_U.push_back(U[here]);
                }
            }

            // Mitosis
            if (c.energy >= cfg.split_energy) {
                std::array<int, 8> emp{};
                int ne = 0;
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        int ni = tile_idx(c.x + ox, c.y + oy);
                        if (occ[ni] < 0) emp[ne++] = ni;
                    }
                }
                if (ne > 0) {
                    int spawn_ti = emp[rng.uniform_int(static_cast<uint32_t>(ne))];
                    c.energy -= cfg.split_heat;
                    double ce = c.energy * 0.5;
                    c.energy -= ce;
                    Creature child;
                    child.id = next_id++;
                    child.x = spawn_ti % GRID_W;
                    child.y = spawn_ti / GRID_W;
                    child.dir = static_cast<int>(rng.uniform_int(4));
                    child.energy = ce;
                    child.lineage = c.lineage;
                    child.weights = c.weights;
                    if (cfg.clueless) {
                        for (float& w : child.weights) w = static_cast<float>(rng.next_gauss(0.4));
                    } else {
                        for (float& w : child.weights) {
                            if (rng.next_double() < cfg.mut_prob) {
                                w = std::clamp(w + static_cast<float>(rng.next_gauss(cfg.mut_sigma)), -4.0f, 4.0f);
                            }
                        }
                    }
                    occ[spawn_ti] = -2;
                    newborns.push_back(std::move(child));
                    total_births++;
                }
            }
        }

        // 6. Remove dead (drop remaining energy + carried_F back to environment)
        for (size_t i = 0; i < creatures.size(); ++i) {
            if (creatures[i].energy <= cfg.death_energy) {
                int ti = tile_idx(creatures[i].x, creatures[i].y);
                double add_u = std::min(creatures[i].energy, cfg.u_cap - U[ti]);
                U[ti] += add_u;
                obs_detritus_pool[ti] += add_u;
                F[ti] = std::min(cfg.f_cap, F[ti] + creatures[i].carried_F);
                creatures[i].energy = 0.0;
                occ[ti] = -1;
            }
        }
        std::vector<Creature> alive_next;
        alive_next.reserve(creatures.size() + newborns.size());
        occ.fill(-1);
        for (auto& c : creatures) {
            if (c.energy > cfg.death_energy) {
                occ[tile_idx(c.x, c.y)] = static_cast<int>(alive_next.size());
                alive_next.push_back(std::move(c));
            }
        }
        for (auto& nb : newborns) {
            int ti = tile_idx(nb.x, nb.y);
            if (occ[ti] < 0) {
                occ[ti] = static_cast<int>(alive_next.size());
                alive_next.push_back(std::move(nb));
            }
        }
        creatures = std::move(alive_next);

        // Observer updates (outside physics step!)
        observe_step(prev_T, spark_tile, work_tile);
        tick++;

        // Fine-grained early W1/W2 check before sample_interval so waiting phase is accurate
        if (tick < 1000 && (tick % 25 == 0)) {
            if (w1_t < 0) {
                int ct = 0;
                for (double cv : C) if (cv >= 1.5) ct++;
                if (ct >= 10) w1_t = tick;
            }
            if (w2_t < 0 && static_cast<int>(creatures.size()) >= 20) w2_t = tick;
        }

        if (tick == 5000) {
            winter_tiles_tot = winter_halo_tiles = winter_shelter_tiles = 0.0;
            winter_org_tot = winter_org_halo = winter_org_shelter = 0.0;
        }
        if (tick % cfg.sample_interval == 0 || tick == cfg.ticks) {
            if (tick > cfg.ticks - 5000) {
                for (int b = 0; b < NUM_BINS; ++b) {
                    for (int c = 0; c < NUM_CTX; ++c) dialect_accum[b][c] += emit_ctx[b][c];
                }
                compute_dialect(last_dialect);
            }
            last_tp = make_traj_point();
            update_milestones(last_tp);
            reset_window();
        }
    }

    void observe_step(const std::array<double, N_TILES>& prev_T,
                      const std::array<bool, N_TILES>& spark_tile,
                      const std::array<bool, N_TILES>& work_tile) {
        // Ignition & hotspot duration tracking (Zero-Lightning era t >= zero_lightning_tick)
        for (int ti = 0; ti < N_TILES; ++ti) {
            if (prev_T[ti] < cfg.t_ign && T[ti] >= cfg.t_ign) {
                if (spark_tile[ti]) obs_hotspot_cause[ti] = 1;
                else if (work_tile[ti]) {
                    obs_hotspot_cause[ti] = 2;
                    if (tick >= cfg.zero_lightning_tick) zl_all++;
                } else obs_hotspot_cause[ti] = 3;
                obs_hotspot_dur[ti] = 1;
                obs_hotspot_counted[ti] = false;
            } else if (T[ti] > 5.0) {
                if (obs_hotspot_cause[ti] > 0) {
                    obs_hotspot_dur[ti]++;
                    if (obs_hotspot_cause[ti] == 2 && tick >= cfg.zero_lightning_tick &&
                        !obs_hotspot_counted[ti] && obs_hotspot_dur[ti] >= 8) {
                        obs_hotspot_counted[ti] = true;
                        zl_sustained++;
                    }
                }
            } else if (T[ti] < cfg.t_ign) {
                obs_hotspot_cause[ti] = 0;
                obs_hotspot_dur[ti] = 0;
                obs_hotspot_counted[ti] = false;
            }
        }

        // Winter halo & windbreak wall shelter enrichment
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                int ti = y * GRID_W + x;
                if (ambient_T(x, y, tick) < 0.45) {
                    winter_tiles_tot += 1.0;
                    bool is_halo = (T[ti] >= 1.20 && T[ti] <= 3.5);
                    int dw = (F[tile_idx(x, y - 1)] >= cfg.wall_thresh)
                           + (F[tile_idx(x + 1, y)] >= cfg.wall_thresh)
                           + (F[tile_idx(x, y + 1)] >= cfg.wall_thresh)
                           + (F[tile_idx(x - 1, y)] >= cfg.wall_thresh);
                    bool is_shlt = (dw >= 1 && T[ti] < cfg.t_ign);
                    if (is_halo) winter_halo_tiles += 1.0;
                    if (is_shlt) winter_shelter_tiles += 1.0;
                    if (occ[ti] >= 0) {
                        winter_org_tot += 1.0;
                        if (is_halo) winter_org_halo += 1.0;
                        if (is_shlt) winter_org_shelter += 1.0;
                    }
                }
            }
        }
    }

    TrajPoint make_traj_point() const {
        TrajPoint tp;
        tp.tick = tick;
        tp.pop = static_cast<int>(creatures.size());
        for (const auto& c : creatures) tp.roles[classify_trophic(c)]++;
        double st = 0.0, su = 0.0;
        for (int ti = 0; ti < N_TILES; ++ti) {
            if (C[ti] >= 1.5) tp.cat_tiles++;
            if (T[ti] >= cfg.t_ign) tp.hot_tiles++;
            st += T[ti];
            su += U[ti];
        }
        tp.mean_T = st / N_TILES;
        tp.total_U = su;
        tp.chase_rate = chase_opp >= 15 ? chase_sum / chase_opp : 0.0;
        tp.flee_rate = flee_opp >= 15 ? flee_sum / flee_opp : 0.0;
        tp.halo_enrich = (winter_org_tot > 20 && winter_halo_tiles > 10)
            ? ((winter_org_halo / winter_org_tot) / (winter_halo_tiles / winter_tiles_tot)) : 1.0;
        tp.shelter_enrich = (winter_org_tot > 20 && winter_shelter_tiles > 10)
            ? ((winter_org_shelter / winter_org_tot) / (winter_shelter_tiles / winter_tiles_tot)) : 1.0;

        int ne = 0, nh = 0, nm = 0;
        double e_obs = compute_mi<NUM_BINS, NUM_CTX>(emit_ctx, ne);
        double e_null = compute_shuffled_mi<NUM_BINS, NUM_CTX>(emit_ctx, 1111ULL + tick);
        double h_obs = compute_mi<NUM_BINS, 8>(hear_act, nh);
        double h_null = compute_shuffled_mi<NUM_BINS, 8>(hear_act, 2222ULL + tick);
        double m_obs = compute_mi<NUM_BINS, 8>(mark_act, nm);
        double m_null = compute_shuffled_mi<NUM_BINS, 8>(mark_act, 3333ULL + tick);
        tp.mi_emit = (ne >= 80) ? std::max(0.0, e_obs - e_null) : 0.0;
        tp.mi_emit_null = (ne >= 80) ? e_null : 0.0;
        tp.mi_hear = (nh >= 80) ? std::max(0.0, h_obs - h_null) : 0.0;
        tp.mi_hear_null = (nh >= 80) ? h_null : 0.0;
        tp.mi_mark = (nm >= 80) ? std::max(0.0, m_obs - m_null) : 0.0;
        tp.mi_mark_null = (nm >= 80) ? m_null : 0.0;
        return tp;
    }

    void update_milestones(const TrajPoint& tp) {
        if (w1_t < 0 && tp.cat_tiles >= 10) w1_t = tick;
        if (w2_t < 0 && tp.pop >= 20) w2_t = tick;
        if (w3_t < 0 && tp.roles[0] >= 15 && tp.roles[1] >= 10 && tp.roles[2] >= 10 &&
            tp.chase_rate > 0.03 && tp.flee_rate > 0.015) {
            w3_t = tick;
        }
        if (w4_t < 0 && tick >= cfg.zero_lightning_tick && zl_sustained >= 1 && total_U_eaten >= 200.0) {
            w4_t = tick;
        }
        if (!cfg.no_signals && w5_t < 0 && tick >= 1000 &&
            tp.mi_emit > 0.015 && tp.mi_hear > 0.015) {
            w5_t = tick;
        }
        if (!cfg.no_marks && w6_t < 0 && tick >= 5500 && tp.pop >= 30 &&
            tp.shelter_enrich > 1.05 && tp.mi_mark > 0.001) {
            w6_t = tick;
        }
    }

    void compute_dialect(std::array<int, NUM_CTX>& dom) const {
        std::array<int, NUM_BINS> rt{};
        std::array<int, NUM_CTX> ct{};
        int grand = 0;
        for (int b = 0; b < NUM_BINS; ++b) {
            for (int c = 0; c < NUM_CTX; ++c) {
                int v = dialect_accum[b][c];
                rt[b] += v; ct[c] += v; grand += v;
            }
        }
        for (int c = 0; c < NUM_CTX; ++c) {
            if (ct[c] < 10 || grand < 20) { dom[c] = -1; continue; }
            int best_b = -1;
            double best_lift = -1.0;
            for (int b = 0; b < NUM_BINS; ++b) {
                int v = dialect_accum[b][c];
                if (v < 5) continue;
                double lift = (static_cast<double>(v) / ct[c]) / ((rt[b] + 1.0) / (grand + NUM_BINS));
                if (lift > best_lift) { best_lift = lift; best_b = b; }
            }
            dom[c] = best_b;
        }
    }

    void finalize_w7(WorldSummary& ws) const {
        int n_tf = 0, n_t = 0, n_f = 0;
        double i_tf = compute_mi<9, 8>(tf_act, n_tf);
        double i_t = compute_mi<3, 8>(t_act, n_t);
        double i_f = compute_mi<3, 8>(f_act, n_f);
        ws.w7_synergy_bits = std::max(0.0, i_tf - i_t - i_f);

        int n = static_cast<int>(w7_X_sens.size());
        if (n >= 100) {
            // Interleaved 80/20 split: [sensors_t, h_t] vs [sensors_t] predicting future env(t+8)
            std::vector<std::vector<double>> xs_tr, xs_te, xh_tr, xh_te;
            std::vector<double> yt_tr, yt_te, yu_tr, yu_te;
            for (int i = 0; i < n; ++i) {
                std::vector<double> xcomb = w7_X_sens[i];
                xcomb.pop_back();
                xcomb.insert(xcomb.end(), w7_X_hid[i].begin(), w7_X_hid[i].end());
                if (i % 5 == 0) {
                    xs_te.push_back(w7_X_sens[i]);
                    xh_te.push_back(std::move(xcomb));
                    yt_te.push_back(w7_y_T[i]);
                    yu_te.push_back(w7_y_U[i]);
                } else {
                    xs_tr.push_back(w7_X_sens[i]);
                    xh_tr.push_back(std::move(xcomb));
                    yt_tr.push_back(w7_y_T[i]);
                    yu_tr.push_back(w7_y_U[i]);
                }
            }

            double r2s_t = fit_ridge_r2(xs_tr, yt_tr, xs_te, yt_te, 4.0);
            double r2h_t = fit_ridge_r2(xh_tr, yt_tr, xh_te, yt_te, 4.0);
            double r2s_u = fit_ridge_r2(xs_tr, yu_tr, xs_te, yu_te, 4.0);
            double r2h_u = fit_ridge_r2(xh_tr, yu_tr, xh_te, yu_te, 4.0);
            ws.w7_r2_sensors = 0.5 * (r2s_t + r2s_u);
            ws.w7_r2_hid = 0.5 * (r2h_t + r2h_u);
            ws.w7_world_model_gain = ws.w7_r2_hid - ws.w7_r2_sensors;
        }
        if (ws.w7_synergy_bits > 0.003 || ws.w7_world_model_gain > 0.005) {
            ws.w7_tick = cfg.ticks;
        }
    }

    WorldSummary summarize(uint64_t seed) const {
        WorldSummary ws;
        ws.seed = seed;
        ws.pop_end = static_cast<int>(creatures.size());
        ws.extinct = (ws.pop_end == 0 && w2_t >= 0);
        ws.role_counts_end = last_tp.roles;
        ws.w1_tick = w1_t;
        ws.w2_tick = w2_t;
        ws.w3_tick = w3_t;
        ws.w4_tick = w4_t;
        ws.w5_tick = w5_t;
        ws.w6_tick = w6_t;
        ws.total_births = total_births;
        ws.zl_ignitions_all = zl_all;
        ws.zl_ignitions_sustained = zl_sustained;
        ws.total_U_eaten = total_U_eaten;
        ws.winter_halo_enrich = last_tp.halo_enrich;
        ws.winter_shelter_enrich = last_tp.shelter_enrich;
        ws.chase_rate_end = last_tp.chase_rate;
        ws.flee_rate_end = last_tp.flee_rate;
        ws.mi_emit_end = last_tp.mi_emit;
        ws.mi_emit_null_end = last_tp.mi_emit_null;
        ws.mi_hear_end = last_tp.mi_hear;
        ws.mi_hear_null_end = last_tp.mi_hear_null;
        ws.mi_mark_end = last_tp.mi_mark;
        ws.mi_mark_null_end = last_tp.mi_mark_null;
        ws.dialect_pitch = last_dialect;
        finalize_w7(ws);

        if (!creatures.empty()) {
            const Creature* best = &creatures[0];
            for (const auto& c : creatures) {
                if (c.energy + 0.1 * (c.gain_raw_F + c.gain_soft_U + c.gain_bite) >
                    best->energy + 0.1 * (best->gain_raw_F + best->gain_soft_U + best->gain_bite)) {
                    best = &c;
                }
            }
            ws.champion_weights.assign(best->weights.begin(), best->weights.end());
        }
        return ws;
    }
};

static WorldSummary run_single_world(const Config& cfg, uint64_t seed) {
    World w(cfg, seed);
    std::vector<TrajPoint> traj;
    traj.push_back(w.last_tp);
    for (int t = 1; t <= cfg.ticks; ++t) {
        w.run_tick();
        if (t % cfg.sample_interval == 0 || t == cfg.ticks) {
            traj.push_back(w.last_tp);
        }
    }
    WorldSummary ws = w.summarize(seed);
    ws.trajectory = std::move(traj);
    return ws;
}

static std::vector<WorldSummary> run_parallel(const Config& cfg, uint64_t base_seed, int n_worlds, int threads) {
    std::vector<WorldSummary> out(n_worlds);
    std::atomic<int> next_i{0};
    int nt = std::max(1, std::min(threads, n_worlds));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int i = next_i.fetch_add(1);
                if (i >= n_worlds) break;
                out[i] = run_single_world(cfg, base_seed + static_cast<uint64_t>(i));
            }
        });
    }
    for (auto& th : pool) th.join();
    return out;
}

static void save_ensemble_json(const std::string& path, const Config& cfg, const std::vector<WorldSummary>& worlds) {
    std::ofstream f(path);
    f << "{\n\"config\":{\"grid_w\":" << GRID_W << ",\"grid_h\":" << GRID_H
      << ",\"ticks\":" << cfg.ticks << ",\"zero_lightning_tick\":" << cfg.zero_lightning_tick
      << ",\"no_catalysis\":" << (cfg.no_catalysis ? "true" : "false")
      << ",\"clueless\":" << (cfg.clueless ? "true" : "false")
      << ",\"no_exothermic\":" << (cfg.no_exothermic ? "true" : "false")
      << ",\"no_signals\":" << (cfg.no_signals ? "true" : "false")
      << ",\"no_marks\":" << (cfg.no_marks ? "true" : "false") << "},\n"
      << "\"worlds\":[\n";
    for (size_t i = 0; i < worlds.size(); ++i) {
        const auto& w = worlds[i];
        f << "{\"seed\":" << w.seed
          << ",\"extinct\":" << (w.extinct ? "true" : "false")
          << ",\"pop_end\":" << w.pop_end
          << ",\"role_counts_end\":[" << w.role_counts_end[0] << "," << w.role_counts_end[1] << "," << w.role_counts_end[2] << "," << w.role_counts_end[3] << "]"
          << ",\"w1_tick\":" << w.w1_tick
          << ",\"w2_tick\":" << w.w2_tick
          << ",\"w3_tick\":" << w.w3_tick
          << ",\"w4_tick\":" << w.w4_tick
          << ",\"w5_tick\":" << w.w5_tick
          << ",\"w6_tick\":" << w.w6_tick
          << ",\"w7_tick\":" << w.w7_tick
          << ",\"total_births\":" << w.total_births
          << ",\"zl_ignitions_all\":" << w.zl_ignitions_all
          << ",\"zl_ignitions_sustained\":" << w.zl_ignitions_sustained
          << ",\"total_U_eaten\":" << std::fixed << std::setprecision(2) << w.total_U_eaten
          << ",\"winter_halo_enrich\":" << std::setprecision(4) << w.winter_halo_enrich
          << ",\"winter_shelter_enrich\":" << w.winter_shelter_enrich
          << ",\"chase_rate_end\":" << w.chase_rate_end
          << ",\"flee_rate_end\":" << w.flee_rate_end
          << ",\"mi_emit_end\":" << w.mi_emit_end
          << ",\"mi_emit_null_end\":" << w.mi_emit_null_end
          << ",\"mi_hear_end\":" << w.mi_hear_end
          << ",\"mi_hear_null_end\":" << w.mi_hear_null_end
          << ",\"mi_mark_end\":" << w.mi_mark_end
          << ",\"mi_mark_null_end\":" << w.mi_mark_null_end
          << ",\"dialect_pitch\":[" << w.dialect_pitch[0] << "," << w.dialect_pitch[1] << "," << w.dialect_pitch[2] << "," << w.dialect_pitch[3] << "]"
          << ",\"w7_synergy_bits\":" << w.w7_synergy_bits
          << ",\"w7_r2_sensors\":" << w.w7_r2_sensors
          << ",\"w7_r2_hid\":" << w.w7_r2_hid
          << ",\"w7_world_model_gain\":" << w.w7_world_model_gain
          << ",\"champion_weights\":[";
        for (size_t k = 0; k < w.champion_weights.size(); ++k) {
            f << std::setprecision(5) << w.champion_weights[k] << (k + 1 < w.champion_weights.size() ? "," : "");
        }
        f << "],\"trajectory\":[";
        for (size_t k = 0; k < w.trajectory.size(); ++k) {
            const auto& tp = w.trajectory[k];
            f << "{\"tick\":" << tp.tick << ",\"pop\":" << tp.pop
              << ",\"cat_tiles\":" << tp.cat_tiles << ",\"hot_tiles\":" << tp.hot_tiles
              << ",\"roles\":[" << tp.roles[0] << "," << tp.roles[1] << "," << tp.roles[2] << "," << tp.roles[3] << "]"
              << ",\"halo_enrich\":" << std::setprecision(3) << tp.halo_enrich
              << ",\"shelter_enrich\":" << tp.shelter_enrich
              << ",\"mi_emit\":" << std::setprecision(4) << tp.mi_emit
              << ",\"mi_mark\":" << tp.mi_mark << "}" << (k + 1 < w.trajectory.size() ? "," : "");
        }
        f << "]}" << (i + 1 < worlds.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static void run_replay_full(const Config& cfg, uint64_t base_seed, const std::string& out_path, int threads) {
    auto cands = run_parallel(cfg, base_seed, 16, threads);
    uint64_t best_seed = base_seed;
    double best_sc = -1e9;
    for (const auto& c : cands) {
        if (c.extinct) continue;
        int rungs = (c.w1_tick >= 0) + (c.w2_tick >= 0) + (c.w3_tick >= 0) + (c.w4_tick >= 0)
                  + (c.w5_tick >= 0) + (c.w6_tick >= 0) + (c.w7_tick >= 0);
        double sc = rungs * 1000.0 + c.zl_ignitions_sustained * 2.0 + c.w7_world_model_gain * 50.0 + c.pop_end * 0.05;
        if (sc > best_sc) { best_sc = sc; best_seed = c.seed; }
    }

    World w(cfg, best_seed);
    struct Frame {
        int tick, pop, cat_tiles, hot_tiles;
        std::array<int, 4> roles{};
        std::array<int, 576> T24{}, F24{}, U24{}, C24{}; // 24x24 downsampled
        struct CSnap { int x, y, dir, role, bin; double e; };
        std::vector<CSnap> cs;
    };
    auto cap = [&]() {
        Frame fr;
        fr.tick = w.tick;
        fr.pop = static_cast<int>(w.creatures.size());
        fr.roles = w.last_tp.roles;
        fr.cat_tiles = w.last_tp.cat_tiles;
        fr.hot_tiles = w.last_tp.hot_tiles;
        for (int gy = 0; gy < 24; ++gy) {
            for (int gx = 0; gx < 24; ++gx) {
                double st = 0, sf = 0, su = 0, sc = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int ti = (gy * 2 + dy) * GRID_W + (gx * 2 + dx);
                        st += w.T[ti]; sf += w.F[ti]; su += w.U[ti]; sc += w.C[ti];
                    }
                }
                int i24 = gy * 24 + gx;
                fr.T24[i24] = std::clamp(static_cast<int>(std::round((st / 4.0) / 10.0 * 255.0)), 0, 255);
                fr.F24[i24] = std::clamp(static_cast<int>(std::round((sf / 4.0) / 20.0 * 255.0)), 0, 255);
                fr.U24[i24] = std::clamp(static_cast<int>(std::round((su / 4.0) / 20.0 * 255.0)), 0, 255);
                fr.C24[i24] = std::clamp(static_cast<int>(std::round((sc / 4.0) / 4.0 * 255.0)), 0, 255);
            }
        }
        for (const auto& c : w.creatures) {
            fr.cs.push_back({c.x, c.y, c.dir, classify_trophic(c), c.last_emitted_bin, c.energy});
        }
        return fr;
    };

    std::vector<Frame> frames;
    const int n_frames = 159; // 160 frames
    std::vector<int> snap_ticks;
    for (int i = 0; i <= n_frames; ++i) {
        int st = (cfg.ticks * i) / n_frames;
        if (snap_ticks.empty() || snap_ticks.back() != st) snap_ticks.push_back(st);
    }
    size_t ns = 0;
    if (ns < snap_ticks.size() && snap_ticks[ns] == 0) { frames.push_back(cap()); ns++; }
    for (int t = 1; t <= cfg.ticks; ++t) {
        w.run_tick();
        if (ns < snap_ticks.size() && t == snap_ticks[ns]) { frames.push_back(cap()); ns++; }
    }
    auto ws = w.summarize(best_seed);

    std::ofstream f(out_path);
    f << "{\n\"seed\":" << best_seed << ",\"grid_w\":" << GRID_W << ",\"grid_h\":" << GRID_H << ",\"downsampled\":24,\n"
      << "\"zero_lightning_tick\":" << cfg.zero_lightning_tick << ",\n"
      << "\"milestones\":{\"W1\":" << ws.w1_tick << ",\"W2\":" << ws.w2_tick << ",\"W3\":" << ws.w3_tick
      << ",\"W4\":" << ws.w4_tick << ",\"W5\":" << ws.w5_tick << ",\"W6\":" << ws.w6_tick << ",\"W7\":" << ws.w7_tick << "},\n"
      << "\"zl_ignitions_sustained\":" << ws.zl_ignitions_sustained << ",\"w7_synergy_bits\":" << ws.w7_synergy_bits
      << ",\"w7_world_model_gain\":" << ws.w7_world_model_gain << ",\n"
      << "\"champion_weights\":[";
    for (size_t k = 0; k < ws.champion_weights.size(); ++k) {
        f << std::fixed << std::setprecision(5) << ws.champion_weights[k] << (k + 1 < ws.champion_weights.size() ? "," : "");
    }
    f << "],\n\"frames\":[\n";
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& fr = frames[fi];
        f << "{\"tick\":" << fr.tick << ",\"pop\":" << fr.pop
          << ",\"cat_tiles\":" << fr.cat_tiles << ",\"hot_tiles\":" << fr.hot_tiles
          << ",\"roles\":[" << fr.roles[0] << "," << fr.roles[1] << "," << fr.roles[2] << "," << fr.roles[3] << "]"
          << ",\"T24\":[";
        for (int i = 0; i < 576; ++i) f << fr.T24[i] << (i + 1 < 576 ? "," : "");
        f << "],\"F24\":[";
        for (int i = 0; i < 576; ++i) f << fr.F24[i] << (i + 1 < 576 ? "," : "");
        f << "],\"U24\":[";
        for (int i = 0; i < 576; ++i) f << fr.U24[i] << (i + 1 < 576 ? "," : "");
        f << "],\"C24\":[";
        for (int i = 0; i < 576; ++i) f << fr.C24[i] << (i + 1 < 576 ? "," : "");
        f << "],\"creatures\":[";
        for (size_t ci = 0; ci < fr.cs.size(); ++ci) {
            const auto& cs = fr.cs[ci];
            f << "[" << cs.x << "," << cs.y << "," << cs.dir << "," << std::setprecision(2) << cs.e << ","
              << cs.role << "," << cs.bin << "]" << (ci + 1 < fr.cs.size() ? "," : "");
        }
        f << "]}" << (fi + 1 < frames.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

} // namespace ow

int main(int argc, char** argv) {
    using namespace ow;
    std::string mode = "pilot";
    std::string out_path = "ow_out.json";
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 8;

    Config cfg;
    uint64_t base_seed = 9000;
    int n_worlds = 10;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--worlds" && i + 1 < argc) n_worlds = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) cfg.ticks = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--no-catalysis") cfg.no_catalysis = true;
        else if (a == "--clueless") cfg.clueless = true;
        else if (a == "--no-exothermic") cfg.no_exothermic = true;
        else if (a == "--no-signals") cfg.no_signals = true;
        else if (a == "--no-marks") cfg.no_marks = true;
    }

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "verify_physics") {
        // 1. Determinism
        Config dcfg = cfg;
        dcfg.ticks = 1200;
        auto s1 = run_single_world(dcfg, 9000);
        auto s2 = run_single_world(dcfg, 9000);
        bool det_ok = (s1.pop_end == s2.pop_end && s1.w1_tick == s2.w1_tick && s1.w2_tick == s2.w2_tick &&
                       s1.champion_weights == s2.champion_weights);

        // 2. --no-catalysis over 5000 ticks -> 0 W1 and 0 creatures
        Config ncfg = cfg;
        ncfg.no_catalysis = true;
        ncfg.ticks = 5000;
        auto sn = run_single_world(ncfg, 9001);
        bool nocat_ok = (sn.w1_tick < 0 && sn.w2_tick < 0 && sn.pop_end == 0 && sn.total_births == 0);

        // 3. Empty world with zero lightning -> 0 ignitions
        Config ecfg = cfg;
        ecfg.no_catalysis = true;
        ecfg.zero_lightning_tick = 0;
        ecfg.ticks = 1000;
        World we(ecfg, 9002);
        int hot_cnt = 0;
        for (int t = 0; t < 1000; ++t) {
            we.run_tick();
            for (double tv : we.T) if (tv >= ecfg.t_ign) hot_cnt++;
        }
        bool empty_ok = (hot_cnt == 0);

        // 4. Stroke physics:
        //    (a) Wild turf (F=1.95 < work_fuel_min=2.25) -> 0 friction heat across 4 strokes
        //    (b) Piled fuel (F=2.50 >= work_fuel_min=2.25) -> 2 strokes < t_ign, 4 strokes >= t_ign
        auto sim_strokes = [&](double f_val, int k) {
            World ws(cfg, 1);
            ws.T.fill(0.2);
            ws.F.fill(f_val);
            int ci = 0;
            for (int st = 0; st < k; ++st) {
                if (ws.F[ci] >= cfg.work_fuel_min) {
                    ws.T[ci] = std::min(12.0, ws.T[ci] + cfg.dT_work);
                }
                if (ws.T[ci] >= cfg.t_ign) return ws.T[ci];
                double tn = 0.25 * (ws.T[1] + ws.T[GRID_W - 1] + ws.T[GRID_W] + ws.T[(GRID_H - 1) * GRID_W]);
                ws.T[ci] = ws.T[ci] + cfg.alpha_diff * (tn - ws.T[ci]) - cfg.alpha_cool * (ws.T[ci] - 0.2);
            }
            return ws.T[ci];
        };
        double t_wild4 = sim_strokes(1.95, 4);
        double t2_val = sim_strokes(2.50, 2);
        double t4_val = sim_strokes(2.50, 4);
        bool wild_zero_ok = (std::abs(t_wild4 - 0.2) < 1e-6);
        bool strokes_ok = (t2_val < cfg.t_ign && t4_val >= cfg.t_ign);

        std::cout << "verify_physics det=" << (det_ok ? "YES" : "NO")
                  << " nocat_zero=" << (nocat_ok ? "YES" : "NO")
                  << " empty_ign=" << hot_cnt
                  << " wild_turf_friction_zero=" << (wild_zero_ok ? "YES" : "NO")
                  << " t2=" << std::fixed << std::setprecision(4) << t2_val
                  << " t4=" << t4_val
                  << " t_ign=" << cfg.t_ign
                  << " strokes_ok=" << (strokes_ok ? "YES" : "NO")
                  << " pass=" << (det_ok && nocat_ok && empty_ok && wild_zero_ok && strokes_ok ? "YES" : "NO") << "\n";
        return (det_ok && nocat_ok && empty_ok && wild_zero_ok && strokes_ok) ? 0 : 1;
    } else if (mode == "ensemble" || mode == "pilot") {
        auto worlds = run_parallel(cfg, base_seed, n_worlds, threads);
        save_ensemble_json(out_path, cfg, worlds);
    } else if (mode == "replay") {
        run_replay_full(cfg, base_seed, out_path, threads);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "OMNI-WORLD mode=" << mode << " done in " << std::fixed << std::setprecision(2) << secs << "s -> " << out_path << "\n";
    return 0;
}
