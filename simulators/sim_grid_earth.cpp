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
#include <vector>

// Grid-Earth: Minimal 4-Pure-Physics-Rule Artificial Earth Ecosystem
// ZERO hardcoded roles ("nest", "farm", "fire", "plant", "predator", "prey") in physics!
// Roles and milestones E1..E5 are strictly post-hoc observer classifications.

namespace ge {

constexpr int GRID_W = 64;
constexpr int GRID_H = 64;
constexpr int N_TILES = GRID_W * GRID_H;

constexpr int N_IN = 12;
constexpr int N_HID = 8;
constexpr int N_OUT = 8;
// Weights layout: W_ih (8*12=96) + W_hh (8*8=64) + b_h (8) + W_ho (8*8=64) + b_o (8) = 240
constexpr int N_WEIGHTS = N_HID * N_IN + N_HID * N_HID + N_HID + N_OUT * N_HID + N_OUT;

constexpr int NUM_BINS = 8;
constexpr int NUM_CTX = 4;
constexpr int NUM_ROLES = 4; // 0:Grazer, 1:Hunter, 2:Scavenger, 3:Omnivore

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
    int ticks = 16000;
    int init_pop = 180;
    double init_energy = 12.0;
    double tile_cap = 12.0;
    double cache_cap = 40.0;
    double refill_rate = 0.085;
    double decay_rate = 0.003;
    double cache_dense_thresh = 4.0;
    double cache_dense_factor = 0.45;
    double basal_cost = 0.03;
    double turn_cost = 0.02;
    double step_cost = 0.06;
    double absorb_max = 0.60;
    double bite_try_cost = 0.45;
    double bite_max = 2.2;
    double bite_frac = 0.35;
    double bite_spill = 0.20;
    double bite_heat = 0.10;
    double gift_amt = 1.0;
    double forage_max = 2.5;
    double drop_amt = 1.5;
    double emit_cost = 0.002;
    double split_energy = 24.0;
    double split_heat = 0.50;
    double death_energy = 0.50;
    double mut_prob = 0.15;
    double mut_sigma = 0.08;
    bool no_signals = false;
    int sample_interval = 250;
};

struct Creature {
    uint64_t id = 0;
    int x = 0;
    int y = 0;
    int dir = 0; // 0:N, 1:E, 2:S, 3:W
    double energy = 12.0;
    std::array<float, N_WEIGHTS> weights{};
    std::array<double, N_HID> hid{};
    double last_emitted_val = 0.0;
    double last_energy_delta = 0.0;

    // Observer-only cumulative & window counters (NEVER read by physics!)
    double gain_sun = 0.0;
    double gain_bite = 0.0;
    double gain_cache = 0.0;
    int last_emitted_bin = -1;
    int age = 0;
    uint32_t lineage = 0;
};

static inline int wrap_x(int x) { return (x + GRID_W) & (GRID_W - 1); }
static inline int wrap_y(int y) { return (y + GRID_H) & (GRID_H - 1); }
static inline int tile_idx(int x, int y) { return wrap_y(y) * GRID_W + wrap_x(x); }

static inline double sunlight_at(int x, int y, int t) {
    constexpr double TWO_PI = 6.2831853071795864769;
    double a1 = TWO_PI * (static_cast<double>(x) / GRID_W - static_cast<double>(t) / 2200.0);
    double a2 = TWO_PI * (static_cast<double>(y) / GRID_H + static_cast<double>(t) / 1800.0);
    double a3 = TWO_PI * (static_cast<double>(x + y) / GRID_W - static_cast<double>(t) / 2900.0);
    double s = 0.44 + 0.30 * std::cos(a1) + 0.24 * std::sin(a2) + 0.18 * std::cos(a3);
    return std::clamp(s, 0.05, 1.0);
}

static inline int quantize_signal(double v) {
    int b = static_cast<int>(std::floor((v + 1.0) * 4.0));
    return std::clamp(b, 0, NUM_BINS - 1);
}

static inline int classify_role(const Creature& c) {
    double tot = c.gain_sun + c.gain_bite + c.gain_cache;
    if (tot < 0.2) return 3; // Omnivore / unclassified newborn
    double sf = c.gain_sun / tot;
    double bf = c.gain_bite / tot;
    double cf = c.gain_cache / tot;
    if (bf > 0.35) return 1;      // Hunter
    if (cf > 0.25) return 2;      // Scavenger
    if (sf > 0.70) return 0;      // Grazer
    return 3;                     // Omnivore
}

struct WindowStats {
    double win_gain_sun = 0.0;
    double win_gain_bite = 0.0;
    double win_gain_cache = 0.0;
    int win_drops = 0;
    int win_gifts = 0;
    int win_bites = 0;
    int win_emits = 0;

    // Arms race counters (2 <= Manhattan dist <= 4, unbiased dot-product alignment)
    int chase_opportunities = 0;
    double chase_align_sum = 0.0;
    int flee_opportunities = 0;
    double flee_align_sum = 0.0;

    // Language contingency tables
    std::array<std::array<int, NUM_CTX>, NUM_BINS> emit_ctx_counts{};
    std::array<std::array<int, 16>, NUM_BINS> hear_act_counts{}; // 4 move * 4 meta = 16 joint actions

    void reset() {
        win_gain_sun = win_gain_bite = win_gain_cache = 0.0;
        win_drops = win_gifts = win_bites = win_emits = 0;
        chase_opportunities = 0;
        chase_align_sum = 0.0;
        flee_opportunities = 0;
        flee_align_sum = 0.0;
        for (auto& r : emit_ctx_counts) r.fill(0);
        for (auto& r : hear_act_counts) r.fill(0);
    }
};

struct TrajPoint {
    int tick = 0;
    int pop = 0;
    std::array<int, NUM_ROLES> role_counts{};
    double sun_share = 0.0;
    double bite_share = 0.0;
    double cache_share = 0.0;
    double sun_corr = 0.0;
    double chase_rate = 0.0;
    double flee_rate = 0.0;
    double mi_emit = 0.0;
    double mi_emit_null = 0.0;
    double mi_hear = 0.0;
    double mi_hear_null = 0.0;
    double total_cache = 0.0;
    double mean_energy = 0.0;
};

struct WorldSummary {
    uint64_t seed = 0;
    bool extinct = false;
    int pop_end = 0;
    std::array<int, NUM_ROLES> role_counts_end{};
    double sun_share_end = 0.0;
    double bite_share_end = 0.0;
    double cache_share_end = 0.0;
    double sun_corr_end = 0.0;
    double chase_rate_end = 0.0;
    double flee_rate_end = 0.0;
    double mi_emit_end = 0.0;
    double mi_emit_null_end = 0.0;
    double mi_hear_end = 0.0;
    double mi_hear_null_end = 0.0;
    std::array<int, NUM_CTX> dominant_pitch_for_ctx{};
    std::array<double, NUM_CTX> ctx_pitch_purity{};
    int e1_sun_tick = -1;
    int e2_predation_tick = -1;
    int e3_scavenging_tick = -1;
    int e4_arms_race_tick = -1;
    int e5_proto_lang_tick = -1;
    double physics_err = 0.0;
    std::vector<float> champion_weights;
    int champion_role = 0;
    double champion_energy = 0.0;
    std::vector<TrajPoint> trajectory;
};

template <int K>
static double compute_mi_bits(const std::array<std::array<int, K>, NUM_BINS>& tbl, int& total_out) {
    int tot = 0;
    std::array<int, NUM_BINS> row_sum{};
    std::array<int, K> col_sum{};
    for (int r = 0; r < NUM_BINS; ++r) {
        for (int c = 0; c < K; ++c) {
            int v = tbl[r][c];
            tot += v;
            row_sum[r] += v;
            col_sum[c] += v;
        }
    }
    total_out = tot;
    if (tot < 20) return 0.0;
    double mi = 0.0;
    double d_tot = static_cast<double>(tot);
    for (int r = 0; r < NUM_BINS; ++r) {
        if (row_sum[r] == 0) continue;
        for (int c = 0; c < K; ++c) {
            int v = tbl[r][c];
            if (v == 0) continue;
            double p_xy = v / d_tot;
            double p_x = row_sum[r] / d_tot;
            double p_y = col_sum[c] / d_tot;
            mi += p_xy * std::log2(p_xy / (p_x * p_y));
        }
    }
    return std::max(0.0, mi);
}

template <int K>
static double compute_shuffled_mi_bits(const std::array<std::array<int, K>, NUM_BINS>& tbl, uint64_t seed) {
    int tot = 0;
    std::vector<int> rows;
    std::vector<int> cols;
    for (int r = 0; r < NUM_BINS; ++r) {
        for (int c = 0; c < K; ++c) {
            for (int m = 0; m < tbl[r][c]; ++m) {
                rows.push_back(r);
                cols.push_back(c);
                tot++;
            }
        }
    }
    if (tot < 20) return 0.0;
    SplitMix64 rng(seed);
    double sum_mi = 0.0;
    constexpr int N_SHUF = 12;
    std::array<std::array<int, K>, NUM_BINS> shuf_tbl{};
    for (int s = 0; s < N_SHUF; ++s) {
        for (auto& r : shuf_tbl) r.fill(0);
        for (int i = tot - 1; i > 0; --i) {
            int j = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(i + 1)));
            std::swap(cols[i], cols[j]);
        }
        for (int i = 0; i < tot; ++i) shuf_tbl[rows[i]][cols[i]]++;
        int dummy = 0;
        sum_mi += compute_mi_bits<K>(shuf_tbl, dummy);
    }
    return sum_mi / N_SHUF;
}

class World {
public:
    Config cfg;
    SplitMix64 rng;
    int tick = 0;
    uint64_t next_id = 1;
    uint32_t next_lineage = 1;

    std::array<double, N_TILES> tile_energy{};
    std::array<double, N_TILES> cached_matter{};
    std::array<double, N_TILES> sig_strength{};
    std::array<double, N_TILES> sig_val{};
    std::array<double, N_TILES> sig_strength_next{};
    std::array<double, N_TILES> sig_val_next{};
    std::array<int, N_TILES> occ{};

    std::vector<Creature> creatures;

    // Exact physical accounting
    double init_stored = 0.0;
    double total_inflow = 0.0;
    double total_dissipation = 0.0;

    // Observer-only metrics
    WindowStats win;
    std::array<std::array<int, NUM_CTX>, NUM_BINS> dialect_accum{};
    std::array<int, NUM_CTX> last_dialect_pitch{-1, -1, -1, -1};
    std::array<double, NUM_CTX> last_dialect_purity{0.0, 0.0, 0.0, 0.0};
    int e1_tick = -1, e2_tick = -1, e3_tick = -1, e4_tick = -1, e5_tick = -1;
    double base_chase_rate = -1.0;
    double base_flee_rate = -1.0;
    TrajPoint last_metrics;

    World(const Config& c, uint64_t seed) : cfg(c), rng(seed) {
        occ.fill(-1);
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                tile_energy[tile_idx(x, y)] = 6.0 * sunlight_at(x, y, 0);
            }
        }
        cached_matter.fill(0.0);
        sig_strength.fill(0.0);
        sig_val.fill(0.0);

        std::vector<int> free_tiles(N_TILES);
        std::iota(free_tiles.begin(), free_tiles.end(), 0);
        for (int i = N_TILES - 1; i > 0; --i) {
            int j = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(i + 1)));
            std::swap(free_tiles[i], free_tiles[j]);
        }

        int n_seed = std::min(cfg.init_pop, N_TILES);
        creatures.reserve(1024);
        for (int i = 0; i < n_seed; ++i) {
            int ti = free_tiles[i];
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
        }
        init_stored = current_stored_energy();
        last_metrics = compute_metrics_snapshot();
    }

    double current_stored_energy() const {
        double s = 0.0;
        for (double v : tile_energy) s += v;
        for (double v : cached_matter) s += v;
        for (const auto& c : creatures) s += c.energy;
        return s;
    }

    double physics_error() const {
        double delta = current_stored_energy() - init_stored;
        double expected = total_inflow - total_dissipation;
        return std::abs(delta - expected);
    }

    inline void deposit_cache(int ti, double amt) {
        double nv = cached_matter[ti] + amt;
        if (nv > cfg.cache_cap) {
            total_dissipation += (nv - cfg.cache_cap);
            cached_matter[ti] = cfg.cache_cap;
        } else {
            cached_matter[ti] = nv;
        }
    }

    void run_tick() {
        static constexpr int dx[4] = {0, 1, 0, -1};
        static constexpr int dy[4] = {-1, 0, 1, 0};

        // 1. Tile energy refill & cached_matter decay
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                int ti = y * GRID_W + x;
                double add = sunlight_at(x, y, tick) * cfg.refill_rate;
                total_inflow += add;
                double ne = tile_energy[ti] + add;
                if (ne > cfg.tile_cap) {
                    total_dissipation += (ne - cfg.tile_cap);
                    tile_energy[ti] = cfg.tile_cap;
                } else {
                    tile_energy[ti] = ne;
                }

                double cm = cached_matter[ti];
                if (cm > 0.0) {
                    double dr = (cm >= cfg.cache_dense_thresh) ? (cfg.decay_rate * cfg.cache_dense_factor) : cfg.decay_rate;
                    double lost = cm * dr;
                    cached_matter[ti] = cm - lost;
                    total_dissipation += lost;
                }
            }
        }

        // 2. Signal field diffusion & fade
        if (!cfg.no_signals) {
            for (int y = 0; y < GRID_H; ++y) {
                for (int x = 0; x < GRID_W; ++x) {
                    int ti = y * GRID_W + x;
                    double cs = sig_strength[ti];
                    double cv = sig_val[ti];
                    double ns_sum = 0.0;
                    double nv_wsum = 0.0;
                    for (int oy = -1; oy <= 1; ++oy) {
                        for (int ox = -1; ox <= 1; ++ox) {
                            if (ox == 0 && oy == 0) continue;
                            int ni = tile_idx(x + ox, y + oy);
                            double s = sig_strength[ni];
                            ns_sum += s;
                            nv_wsum += s * sig_val[ni];
                        }
                    }
                    double avg_ns = ns_sum / 8.0;
                    double s_new = (0.45 * cs + 0.55 * avg_ns) * 0.72;
                    if (s_new < 1e-4) {
                        sig_strength_next[ti] = 0.0;
                        sig_val_next[ti] = 0.0;
                    } else {
                        double w_sum = 0.45 * cs + (0.55 / 8.0) * ns_sum;
                        double v_new = (w_sum > 1e-9) ? ((0.45 * cs * cv + (0.55 / 8.0) * nv_wsum) / w_sum) : 0.0;
                        sig_strength_next[ti] = std::min(1.0, s_new);
                        sig_val_next[ti] = std::clamp(v_new, -1.0, 1.0);
                    }
                }
            }
            sig_strength = sig_strength_next;
            sig_val = sig_val_next;
        }

        // 3. Random update order for creatures (prevents spatial sweep bias)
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
            int front_occ = occ[front];
            double front_rel = 0.0;
            if (front_occ >= 0) {
                front_rel = 0.5 + 0.4 * std::tanh((creatures[front_occ].energy - c.energy) / cfg.init_energy);
            }
            double ss = cfg.no_signals ? 0.0 : sig_strength[here];
            double sv = cfg.no_signals ? 0.0 : sig_val[here];
            double sig_diff = (ss > 0.05 && !cfg.no_signals) ? std::abs(sv - c.last_emitted_val) : 0.0;

            std::array<double, N_IN> inp = {
                std::clamp(c.energy / cfg.split_energy, 0.0, 2.0) - 0.5,
                tile_energy[here] / cfg.tile_cap,
                (tile_energy[front] - tile_energy[here]) / cfg.tile_cap,
                (tile_energy[right_t] - tile_energy[left_t]) / cfg.tile_cap,
                cached_matter[here] / cfg.cache_cap,
                cached_matter[front] / cfg.cache_cap,
                front_rel,
                neigh_cnt / 8.0,
                ss,
                sv,
                sig_diff,
                std::tanh(c.last_energy_delta)
            };

            // Tiny RNN forward pass
            std::array<double, N_HID> next_h{};
            const float* W = c.weights.data();
            int off_hh = N_HID * N_IN;
            int off_bh = off_hh + N_HID * N_HID;
            int off_ho = off_bh + N_HID;
            int off_bo = off_ho + N_OUT * N_HID;
            for (int h = 0; h < N_HID; ++h) {
                double acc = W[off_bh + h];
                const float* w_row = W + h * N_IN;
                for (int k = 0; k < N_IN; ++k) acc += w_row[k] * inp[k];
                const float* wh_row = W + off_hh + h * N_HID;
                for (int k = 0; k < N_HID; ++k) acc += wh_row[k] * c.hid[k];
                next_h[h] = std::tanh(acc);
            }
            c.hid = next_h;

            std::array<double, N_OUT> out{};
            for (int o = 0; o < N_OUT; ++o) {
                double acc = W[off_bo + o];
                const float* wo_row = W + off_ho + o * N_HID;
                for (int h = 0; h < N_HID; ++h) acc += wo_row[h] * next_h[h];
                out[o] = std::tanh(acc);
            }

            // Observer pre-step snapshot for arms-race
            int role_now = classify_role(c);
            int nearest_opp_dist_before = 99;
            int nearest_opp_x = 0, nearest_opp_y = 0;
            bool check_arms = (role_now == 1 || role_now == 0 || role_now == 3);
            if (check_arms) {
                for (int oy = -4; oy <= 4; ++oy) {
                    for (int ox = -4; ox <= 4; ++ox) {
                        int d = std::abs(ox) + std::abs(oy);
                        if (d < 2 || d > 4) continue;
                        int oi = occ[tile_idx(c.x + ox, c.y + oy)];
                        if (oi < 0) continue;
                        int orole = classify_role(creatures[oi]);
                        bool is_opp = (role_now == 1) ? (orole != 1) : (orole == 1);
                        if (is_opp && d < nearest_opp_dist_before) {
                            nearest_opp_dist_before = d;
                            nearest_opp_x = creatures[oi].x;
                            nearest_opp_y = creatures[oi].y;
                        }
                    }
                }
            }

            // Movement decision: 0:stay, 1:step_forward, 2:turn_left, 3:turn_right
            int move_act = 0;
            double mcost = cfg.basal_cost;
            if (out[0] > 0.25) {
                move_act = 1;
                mcost += cfg.step_cost;
            } else if (out[1] < -0.33) {
                move_act = 2;
                mcost += cfg.turn_cost;
            } else if (out[1] > 0.33) {
                move_act = 3;
                mcost += cfg.turn_cost;
            }
            double paid = std::min(c.energy, mcost);
            c.energy -= paid;
            total_dissipation += paid;

            int old_cx = c.x, old_cy = c.y;
            if (c.energy > cfg.death_energy) {
                if (move_act == 1 && occ[front] < 0) {
                    occ[here] = -1;
                    c.x = fx;
                    c.y = fy;
                    here = front;
                    occ[here] = ci;
                    // Recompute front after stepping
                    fx = wrap_x(c.x + dx[c.dir]);
                    fy = wrap_y(c.y + dy[c.dir]);
                    front = fy * GRID_W + fx;
                } else if (move_act == 2) {
                    c.dir = left_dir;
                    fx = wrap_x(c.x + dx[c.dir]);
                    fy = wrap_y(c.y + dy[c.dir]);
                    front = fy * GRID_W + fx;
                } else if (move_act == 3) {
                    c.dir = right_dir;
                    fx = wrap_x(c.x + dx[c.dir]);
                    fy = wrap_y(c.y + dy[c.dir]);
                    front = fy * GRID_W + fx;
                }
            }

            // Observer unbiased alignment arms-race update when stepping toward/away from opp
            if (nearest_opp_dist_before <= 4 && move_act == 1 && (c.x != old_cx || c.y != old_cy)) {
                int step_dx = c.x - old_cx;
                if (step_dx > GRID_W / 2) step_dx -= GRID_W;
                if (step_dx < -GRID_W / 2) step_dx += GRID_W;
                int step_dy = c.y - old_cy;
                if (step_dy > GRID_H / 2) step_dy -= GRID_H;
                if (step_dy < -GRID_H / 2) step_dy += GRID_H;

                int vx = nearest_opp_x - old_cx;
                if (vx > GRID_W / 2) vx -= GRID_W;
                if (vx < -GRID_W / 2) vx += GRID_W;
                int vy = nearest_opp_y - old_cy;
                if (vy > GRID_H / 2) vy -= GRID_H;
                if (vy < -GRID_H / 2) vy += GRID_H;

                double norm = std::sqrt(static_cast<double>(vx * vx + vy * vy));
                double align = (norm > 1e-9) ? ((step_dx * vx + step_dy * vy) / norm) : 0.0;
                if (role_now == 1) {
                    win.chase_opportunities++;
                    win.chase_align_sum += align;
                } else {
                    win.flee_opportunities++;
                    win.flee_align_sum += (-align);
                }
            }

            // Metabolic/Social action: argmax of out[2..5] -> 0:absorb, 1:bite, 2:gift, 3:forage_or_drop
            int meta_act = 0;
            double best_m = out[2];
            for (int a = 1; a < 4; ++a) {
                if (out[2 + a] > best_m) {
                    best_m = out[2 + a];
                    meta_act = a;
                }
            }

            if (ss > 0.05 && !cfg.no_signals) {
                int hbin = quantize_signal(sv);
                int jact = move_act * 4 + meta_act;
                win.hear_act_counts[hbin][jact]++;
            }

            if (c.energy > cfg.death_energy) {
                if (meta_act == 0) {
                    double take = std::min(cfg.absorb_max, tile_energy[here]);
                    tile_energy[here] -= take;
                    c.energy += take;
                    c.gain_sun += take;
                    win.win_gain_sun += take;
                } else if (meta_act == 1) {
                    double try_p = std::min(c.energy, cfg.bite_try_cost);
                    c.energy -= try_p;
                    total_dissipation += try_p;
                    int vi = occ[front];
                    if (vi >= 0 && creatures[vi].energy > cfg.death_energy) {
                        Creature& v = creatures[vi];
                        double stolen = std::min(cfg.bite_max, cfg.bite_frac * v.energy);
                        double spill = cfg.bite_spill * stolen;
                        double heat = cfg.bite_heat * stolen;
                        double gained = stolen - spill - heat;
                        v.energy -= stolen;
                        c.energy += gained;
                        deposit_cache(front, spill);
                        total_dissipation += heat;
                        c.gain_bite += gained;
                        win.win_gain_bite += gained;
                        win.win_bites++;
                    }
                } else if (meta_act == 2) {
                    int vi = occ[front];
                    if (vi >= 0 && c.energy > 2.0 && creatures[vi].energy > cfg.death_energy) {
                        double amt = std::min(cfg.gift_amt, c.energy - 1.0);
                        c.energy -= amt;
                        creatures[vi].energy += amt;
                        win.win_gifts++;
                    }
                } else { // forage_or_drop
                    if (c.energy < 0.75 * cfg.split_energy && cached_matter[here] > 0.0) {
                        double take = std::min(cfg.forage_max, cached_matter[here]);
                        cached_matter[here] -= take;
                        c.energy += take;
                        c.gain_cache += take;
                        win.win_gain_cache += take;
                    } else if (c.energy >= 0.75 * cfg.split_energy && c.energy > cfg.drop_amt + 2.0) {
                        c.energy -= cfg.drop_amt;
                        deposit_cache(here, cfg.drop_amt);
                        win.win_drops++;
                    }
                }
            }

            // Signal emission
            if (!cfg.no_signals && out[6] > 0.1 && c.energy > cfg.death_energy + cfg.emit_cost) {
                c.energy -= cfg.emit_cost;
                total_dissipation += cfg.emit_cost;
                double pitch = std::clamp(out[7], -1.0, 1.0);
                int pbin = quantize_signal(pitch);
                c.last_emitted_val = pitch;
                c.last_emitted_bin = pbin;
                win.win_emits++;

                // Observer context tagging: 0:sun_rich, 1:neighbor_ahead, 2:low_energy, 3:cache_rich
                int ctx = 0;
                if (c.energy < 6.0) ctx = 2;
                else if (occ[front] >= 0) ctx = 1;
                else if (cached_matter[here] >= 3.0) ctx = 3;
                else ctx = 0;
                win.emit_ctx_counts[pbin][ctx]++;

                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        int ni = tile_idx(c.x + ox, c.y + oy);
                        double add_s = (ox == 0 && oy == 0) ? 0.50 : 0.22;
                        double old_s = sig_strength[ni];
                        double new_s = std::min(1.0, old_s + add_s);
                        sig_val[ni] = (old_s * sig_val[ni] + add_s * pitch) / std::max(1e-9, old_s + add_s);
                        sig_strength[ni] = new_s;
                    }
                }
            } else {
                c.last_emitted_bin = -1;
            }

            c.last_energy_delta = c.energy - start_e;

            // Physical Mitosis
            if (c.energy >= cfg.split_energy) {
                std::array<int, 8> empty_adj{};
                int n_emp = 0;
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        if (ox == 0 && oy == 0) continue;
                        int ni = tile_idx(c.x + ox, c.y + oy);
                        if (occ[ni] < 0) empty_adj[n_emp++] = ni;
                    }
                }
                if (n_emp > 0) {
                    int spawn_ti = empty_adj[rng.uniform_int(static_cast<uint32_t>(n_emp))];
                    c.energy -= cfg.split_heat;
                    total_dissipation += cfg.split_heat;
                    double child_e = c.energy * 0.5;
                    c.energy -= child_e;

                    Creature child;
                    child.id = next_id++;
                    child.x = spawn_ti % GRID_W;
                    child.y = spawn_ti / GRID_W;
                    child.dir = static_cast<int>(rng.uniform_int(4));
                    child.energy = child_e;
                    child.lineage = c.lineage;
                    child.weights = c.weights;
                    for (float& w : child.weights) {
                        if (rng.next_double() < cfg.mut_prob) {
                            w += static_cast<float>(rng.next_gauss(cfg.mut_sigma));
                            w = std::clamp(w, -4.0f, 4.0f);
                        }
                    }
                    occ[spawn_ti] = -2; // reserve temporarily until appended
                    newborns.push_back(std::move(child));
                }
            }
        }

        // 4. Remove dead creatures (drop 100% remaining energy to cached_matter) and compact vector
        for (size_t i = 0; i < creatures.size(); ++i) {
            if (creatures[i].energy <= cfg.death_energy) {
                int ti = tile_idx(creatures[i].x, creatures[i].y);
                deposit_cache(ti, creatures[i].energy);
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
            } else {
                // Rare collision fallback: drop energy if reserved tile somehow taken
                deposit_cache(ti, nb.energy);
            }
        }
        creatures = std::move(alive_next);
        tick++;

        if (tick % cfg.sample_interval == 0 || tick == cfg.ticks) {
            if (tick > cfg.ticks - 4000) {
                for (int b = 0; b < NUM_BINS; ++b) {
                    for (int c = 0; c < NUM_CTX; ++c) {
                        dialect_accum[b][c] += win.emit_ctx_counts[b][c];
                    }
                }
                compute_dialect(last_dialect_pitch, last_dialect_purity);
            }
            last_metrics = compute_metrics_snapshot();
            update_milestones(last_metrics);
            win.reset();
        }
    }

    TrajPoint compute_metrics_snapshot() const {
        TrajPoint tp;
        tp.tick = tick;
        tp.pop = static_cast<int>(creatures.size());
        double esum = 0.0;
        for (const auto& c : creatures) {
            tp.role_counts[classify_role(c)]++;
            esum += c.energy;
        }
        tp.mean_energy = tp.pop > 0 ? esum / tp.pop : 0.0;
        for (double cm : cached_matter) tp.total_cache += cm;

        double wg = win.win_gain_sun + win.win_gain_bite + win.win_gain_cache;
        if (wg > 1e-6) {
            tp.sun_share = win.win_gain_sun / wg;
            tp.bite_share = win.win_gain_bite / wg;
            tp.cache_share = win.win_gain_cache / wg;
        }

        // 8x8 patch correlation r(density, sunlight)
        constexpr int PW = 8;
        constexpr int NP = PW * PW; // 64 patches of 8x8 tiles
        std::array<double, NP> pdens{};
        std::array<double, NP> psun{};
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                int pi = (y / 8) * PW + (x / 8);
                psun[pi] += sunlight_at(x, y, tick) / 64.0;
                if (occ[y * GRID_W + x] >= 0) pdens[pi] += 1.0;
            }
        }
        double mx = 0, my = 0;
        for (int i = 0; i < NP; ++i) { mx += pdens[i]; my += psun[i]; }
        mx /= NP; my /= NP;
        double num = 0, vx = 0, vy = 0;
        for (int i = 0; i < NP; ++i) {
            double dx = pdens[i] - mx, dy = psun[i] - my;
            num += dx * dy; vx += dx * dx; vy += dy * dy;
        }
        tp.sun_corr = (vx > 1e-9 && vy > 1e-9) ? (num / std::sqrt(vx * vy)) : 0.0;

        tp.chase_rate = win.chase_opportunities >= 20
            ? (win.chase_align_sum / win.chase_opportunities) : 0.0;
        tp.flee_rate = win.flee_opportunities >= 20
            ? (win.flee_align_sum / win.flee_opportunities) : 0.0;

        int n_e = 0, n_h = 0;
        tp.mi_emit = compute_mi_bits<NUM_CTX>(win.emit_ctx_counts, n_e);
        tp.mi_emit_null = compute_shuffled_mi_bits<NUM_CTX>(win.emit_ctx_counts, 11111ULL + tick);
        tp.mi_hear = compute_mi_bits<16>(win.hear_act_counts, n_h);
        tp.mi_hear_null = compute_shuffled_mi_bits<16>(win.hear_act_counts, 22222ULL + tick);
        if (n_e < 120) { tp.mi_emit = 0.0; tp.mi_emit_null = 0.0; }
        if (n_h < 120) { tp.mi_hear = 0.0; tp.mi_hear_null = 0.0; }
        return tp;
    }

    void update_milestones(const TrajPoint& tp) {
        if (base_chase_rate < 0.0 && win.chase_opportunities >= 20) base_chase_rate = tp.chase_rate;
        if (base_flee_rate < 0.0 && win.flee_opportunities >= 20) base_flee_rate = tp.flee_rate;

        if (e1_tick < 0 && tp.sun_corr > 0.20) e1_tick = tick;
        if (e2_tick < 0 && tp.bite_share >= 0.10 && tp.role_counts[1] >= 10 && tp.role_counts[0] >= 20) e2_tick = tick;
        if (e3_tick < 0 && (tp.cache_share >= 0.10 || (tp.role_counts[2] >= 15 && win.win_drops >= 15))) e3_tick = tick;
        if (e4_tick < 0 && tp.role_counts[1] >= 10 && tp.role_counts[0] >= 20 &&
            tp.chase_rate > 0.045 && tp.flee_rate > 0.020) {
            e4_tick = tick;
        }
        if (!cfg.no_signals && e5_tick < 0 && tick >= 500 &&
            tp.mi_emit > tp.mi_emit_null + 0.030 && tp.mi_hear > tp.mi_hear_null + 0.030) {
            e5_tick = tick;
        }
    }

    void compute_dialect(std::array<int, NUM_CTX>& dom_pitch, std::array<double, NUM_CTX>& purity) const {
        std::array<int, NUM_BINS> row_tot{};
        std::array<int, NUM_CTX> col_tot{};
        int grand = 0;
        for (int b = 0; b < NUM_BINS; ++b) {
            for (int ctx = 0; ctx < NUM_CTX; ++ctx) {
                int v = dialect_accum[b][ctx];
                row_tot[b] += v;
                col_tot[ctx] += v;
                grand += v;
            }
        }
        for (int ctx = 0; ctx < NUM_CTX; ++ctx) {
            int tot = col_tot[ctx];
            if (tot < 10 || grand < 20) {
                dom_pitch[ctx] = -1;
                purity[ctx] = 0.0;
                continue;
            }
            int best_b = -1;
            double best_lift = -1.0;
            int best_cnt = 0;
            for (int b = 0; b < NUM_BINS; ++b) {
                int v = dialect_accum[b][ctx];
                if (v < 5) continue;
                double p_b_ctx = static_cast<double>(v) / tot;
                double p_b = static_cast<double>(row_tot[b] + 1.0) / (grand + NUM_BINS);
                double lift = p_b_ctx / p_b;
                if (lift > best_lift) {
                    best_lift = lift;
                    best_b = b;
                    best_cnt = v;
                }
            }
            dom_pitch[ctx] = best_b;
            purity[ctx] = (best_b >= 0) ? static_cast<double>(best_cnt) / tot : 0.0;
        }
    }

    WorldSummary summarize(uint64_t seed) const {
        WorldSummary ws;
        ws.seed = seed;
        ws.pop_end = static_cast<int>(creatures.size());
        ws.extinct = (ws.pop_end == 0);
        ws.role_counts_end = last_metrics.role_counts;
        ws.sun_share_end = last_metrics.sun_share;
        ws.bite_share_end = last_metrics.bite_share;
        ws.cache_share_end = last_metrics.cache_share;
        ws.sun_corr_end = last_metrics.sun_corr;
        ws.chase_rate_end = last_metrics.chase_rate;
        ws.flee_rate_end = last_metrics.flee_rate;
        ws.mi_emit_end = last_metrics.mi_emit;
        ws.mi_emit_null_end = last_metrics.mi_emit_null;
        ws.mi_hear_end = last_metrics.mi_hear;
        ws.mi_hear_null_end = last_metrics.mi_hear_null;
        ws.dominant_pitch_for_ctx = last_dialect_pitch;
        ws.ctx_pitch_purity = last_dialect_purity;
        ws.e1_sun_tick = e1_tick;
        ws.e2_predation_tick = e2_tick;
        ws.e3_scavenging_tick = e3_tick;
        ws.e4_arms_race_tick = e4_tick;
        ws.e5_proto_lang_tick = e5_tick;
        ws.physics_err = physics_error();

        if (!creatures.empty()) {
            const Creature* best = &creatures[0];
            for (const auto& c : creatures) {
                if (c.energy + 0.1 * (c.gain_sun + c.gain_bite + c.gain_cache) >
                    best->energy + 0.1 * (best->gain_sun + best->gain_bite + best->gain_cache)) {
                    best = &c;
                }
            }
            ws.champion_weights.assign(best->weights.begin(), best->weights.end());
            ws.champion_role = classify_role(*best);
            ws.champion_energy = best->energy;
        }
        return ws;
    }
};

static WorldSummary run_single_world(const Config& cfg, uint64_t seed) {
    World w(cfg, seed);
    std::vector<TrajPoint> traj;
    traj.push_back(w.last_metrics);
    for (int t = 1; t <= cfg.ticks; ++t) {
        w.run_tick();
        if (t % cfg.sample_interval == 0 || t == cfg.ticks) {
            traj.push_back(w.last_metrics);
        }
    }
    WorldSummary ws = w.summarize(seed);
    ws.trajectory = std::move(traj);
    return ws;
}

static std::vector<WorldSummary> run_parallel_worlds(const Config& cfg, uint64_t base_seed, int n_worlds, int threads) {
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

static void write_traj_json(std::ostream& os, const TrajPoint& tp) {
    os << "{\"tick\":" << tp.tick
       << ",\"pop\":" << tp.pop
       << ",\"roles\":[" << tp.role_counts[0] << "," << tp.role_counts[1] << "," << tp.role_counts[2] << "," << tp.role_counts[3] << "]"
       << ",\"sun_share\":" << std::fixed << std::setprecision(4) << tp.sun_share
       << ",\"bite_share\":" << tp.bite_share
       << ",\"cache_share\":" << tp.cache_share
       << ",\"sun_corr\":" << tp.sun_corr
       << ",\"chase_rate\":" << tp.chase_rate
       << ",\"flee_rate\":" << tp.flee_rate
       << ",\"mi_emit\":" << tp.mi_emit
       << ",\"mi_emit_null\":" << tp.mi_emit_null
       << ",\"mi_hear\":" << tp.mi_hear
       << ",\"mi_hear_null\":" << tp.mi_hear_null
       << ",\"total_cache\":" << std::setprecision(2) << tp.total_cache
       << ",\"mean_energy\":" << tp.mean_energy << "}";
}

static void write_summary_json(std::ostream& os, const WorldSummary& ws, bool include_traj, bool include_weights) {
    os << "{\"seed\":" << ws.seed
       << ",\"extinct\":" << (ws.extinct ? "true" : "false")
       << ",\"pop_end\":" << ws.pop_end
       << ",\"role_counts_end\":[" << ws.role_counts_end[0] << "," << ws.role_counts_end[1] << "," << ws.role_counts_end[2] << "," << ws.role_counts_end[3] << "]"
       << ",\"sun_share_end\":" << std::fixed << std::setprecision(4) << ws.sun_share_end
       << ",\"bite_share_end\":" << ws.bite_share_end
       << ",\"cache_share_end\":" << ws.cache_share_end
       << ",\"sun_corr_end\":" << ws.sun_corr_end
       << ",\"chase_rate_end\":" << ws.chase_rate_end
       << ",\"flee_rate_end\":" << ws.flee_rate_end
       << ",\"mi_emit_end\":" << ws.mi_emit_end
       << ",\"mi_emit_null_end\":" << ws.mi_emit_null_end
       << ",\"mi_hear_end\":" << ws.mi_hear_end
       << ",\"mi_hear_null_end\":" << ws.mi_hear_null_end
       << ",\"dominant_pitch_for_ctx\":[" << ws.dominant_pitch_for_ctx[0] << "," << ws.dominant_pitch_for_ctx[1] << "," << ws.dominant_pitch_for_ctx[2] << "," << ws.dominant_pitch_for_ctx[3] << "]"
       << ",\"ctx_pitch_purity\":[" << ws.ctx_pitch_purity[0] << "," << ws.ctx_pitch_purity[1] << "," << ws.ctx_pitch_purity[2] << "," << ws.ctx_pitch_purity[3] << "]"
       << ",\"e1_sun_tick\":" << ws.e1_sun_tick
       << ",\"e2_predation_tick\":" << ws.e2_predation_tick
       << ",\"e3_scavenging_tick\":" << ws.e3_scavenging_tick
       << ",\"e4_arms_race_tick\":" << ws.e4_arms_race_tick
       << ",\"e5_proto_lang_tick\":" << ws.e5_proto_lang_tick
       << ",\"physics_err\":" << std::scientific << std::setprecision(3) << ws.physics_err << std::fixed
       << ",\"champion_role\":" << ws.champion_role
       << ",\"champion_energy\":" << std::setprecision(2) << ws.champion_energy;
    if (include_weights) {
        os << ",\"champion_weights\":[";
        for (size_t i = 0; i < ws.champion_weights.size(); ++i) {
            os << std::setprecision(5) << ws.champion_weights[i] << (i + 1 < ws.champion_weights.size() ? "," : "");
        }
        os << "]";
    }
    if (include_traj) {
        os << ",\"trajectory\":[";
        for (size_t i = 0; i < ws.trajectory.size(); ++i) {
            write_traj_json(os, ws.trajectory[i]);
            os << (i + 1 < ws.trajectory.size() ? "," : "");
        }
        os << "]";
    }
    os << "}";
}

static void save_ensemble_json(const std::string& path, const Config& cfg, const std::vector<WorldSummary>& worlds) {
    std::ofstream f(path);
    f << "{\n\"config\":{\"grid_w\":" << GRID_W << ",\"grid_h\":" << GRID_H
      << ",\"ticks\":" << cfg.ticks << ",\"init_pop\":" << cfg.init_pop
      << ",\"refill_rate\":" << cfg.refill_rate << ",\"decay_rate\":" << cfg.decay_rate
      << ",\"no_signals\":" << (cfg.no_signals ? "true" : "false")
      << ",\"sample_interval\":" << cfg.sample_interval << "},\n"
      << "\"roles\":[\"Grazer\",\"Hunter\",\"Scavenger\",\"Omnivore\"],\n"
      << "\"contexts\":[\"sun_rich\",\"neighbor_ahead\",\"low_energy\",\"cache_rich\"],\n"
      << "\"worlds\":[\n";
    for (size_t i = 0; i < worlds.size(); ++i) {
        write_summary_json(f, worlds[i], true, true);
        f << (i + 1 < worlds.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static std::vector<std::array<float, N_WEIGHTS>> pick_alien_squad(const World& w, int k = 15) {
    std::vector<int> idx(w.creatures.size());
    std::iota(idx.begin(), idx.end(), 0);
    // Prefer evolved Hunters / high-energy creatures from Alien world
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        const auto& ca = w.creatures[a];
        const auto& cb = w.creatures[b];
        int ra = classify_role(ca), rb = classify_role(cb);
        double sa = (ra == 1 ? 50.0 : 0.0) + ca.energy + 0.1 * (ca.gain_sun + ca.gain_bite + ca.gain_cache);
        double sb = (rb == 1 ? 50.0 : 0.0) + cb.energy + 0.1 * (cb.gain_sun + cb.gain_bite + cb.gain_cache);
        return sa > sb;
    });
    std::vector<std::array<float, N_WEIGHTS>> out;
    for (int i = 0; i < k && i < static_cast<int>(idx.size()); ++i) {
        out.push_back(w.creatures[idx[i]].weights);
    }
    return out;
}

static void inject_squad(World& w, const std::vector<std::array<float, N_WEIGHTS>>& squad, uint64_t seed, uint32_t lineage_tag) {
    SplitMix64 r(seed);
    std::vector<int> empty_tiles;
    empty_tiles.reserve(N_TILES);
    for (int ti = 0; ti < N_TILES; ++ti) {
        if (w.occ[ti] < 0) empty_tiles.push_back(ti);
    }
    if (empty_tiles.empty()) return;
    int n_inj = std::min<int>(static_cast<int>(squad.size()), static_cast<int>(empty_tiles.size()));
    for (int i = 0; i < n_inj; ++i) {
        int pick = static_cast<int>(r.uniform_int(static_cast<uint32_t>(empty_tiles.size())));
        int ti = empty_tiles[pick];
        empty_tiles[pick] = empty_tiles.back();
        empty_tiles.pop_back();

        Creature cr;
        cr.id = w.next_id++;
        cr.x = ti % GRID_W;
        cr.y = ti / GRID_W;
        cr.dir = static_cast<int>(r.uniform_int(4));
        cr.energy = w.cfg.init_energy;
        cr.lineage = lineage_tag;
        cr.weights = squad[i];
        w.total_inflow += cr.energy; // explicit energy injection accounted for physics conservation
        w.occ[ti] = static_cast<int>(w.creatures.size());
        w.creatures.push_back(std::move(cr));
    }
}

struct ReplayFrame {
    int tick = 0;
    int pop = 0;
    std::array<int, NUM_ROLES> role_counts{};
    double sun_share = 0.0, bite_share = 0.0, cache_share = 0.0;
    double sun_corr = 0.0, mi_emit = 0.0, mi_hear = 0.0;
    std::array<int, 1024> sun_32{};    // quantized 0..255
    std::array<int, 1024> cache_32{};  // quantized 0..255
    struct CreatureSnap {
        int x, y, dir, role, emitted_bin;
        double energy, sun_frac, bite_frac, cache_frac;
        bool is_alien;
    };
    std::vector<CreatureSnap> creatures;
};

static ReplayFrame capture_replay_frame(const World& w, uint32_t alien_lineage_tag = 0) {
    ReplayFrame rf;
    rf.tick = w.tick;
    rf.pop = static_cast<int>(w.creatures.size());
    rf.role_counts = w.last_metrics.role_counts;
    rf.sun_share = w.last_metrics.sun_share;
    rf.bite_share = w.last_metrics.bite_share;
    rf.cache_share = w.last_metrics.cache_share;
    rf.sun_corr = w.last_metrics.sun_corr;
    rf.mi_emit = w.last_metrics.mi_emit;
    rf.mi_hear = w.last_metrics.mi_hear;

    for (int gy = 0; gy < 32; ++gy) {
        for (int gx = 0; gx < 32; ++gx) {
            double ss = 0.0, sc = 0.0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int x = gx * 2 + dx, y = gy * 2 + dy;
                    ss += sunlight_at(x, y, w.tick);
                    sc += w.cached_matter[y * GRID_W + x];
                }
            }
            rf.sun_32[gy * 32 + gx] = std::clamp(static_cast<int>(std::round((ss / 4.0) * 255.0)), 0, 255);
            rf.cache_32[gy * 32 + gx] = std::clamp(static_cast<int>(std::round((sc / (4.0 * w.cfg.cache_cap)) * 255.0)), 0, 255);
        }
    }

    rf.creatures.reserve(w.creatures.size());
    for (const auto& c : w.creatures) {
        double tot = c.gain_sun + c.gain_bite + c.gain_cache;
        double sf = tot > 1e-6 ? c.gain_sun / tot : 0.0;
        double bf = tot > 1e-6 ? c.gain_bite / tot : 0.0;
        double cf = tot > 1e-6 ? c.gain_cache / tot : 0.0;
        rf.creatures.push_back({
            c.x, c.y, c.dir, classify_role(c), c.last_emitted_bin,
            c.energy, sf, bf, cf, (alien_lineage_tag != 0 && c.lineage == alien_lineage_tag)
        });
    }
    return rf;
}

static void save_replay_json(const std::string& path, uint64_t seed, const World& fin, const std::vector<ReplayFrame>& frames,
                             const std::vector<float>* alien_champ_weights = nullptr, int split_tick = -1, uint64_t alien_seed = 0) {
    std::ofstream f(path);
    f << "{\n\"seed\":" << seed;
    if (split_tick >= 0) f << ",\"split_tick\":" << split_tick << ",\"alien_seed\":" << alien_seed;
    f << ",\n\"grid_w\":" << GRID_W << ",\"grid_h\":" << GRID_H << ",\"downsampled\":32,\n"
      << "\"roles\":[\"Grazer\",\"Hunter\",\"Scavenger\",\"Omnivore\"],\n"
      << "\"milestones\":{\"E1_sun\":" << fin.e1_tick
      << ",\"E2_predation\":" << fin.e2_tick
      << ",\"E3_scavenging\":" << fin.e3_tick
      << ",\"E4_arms_race\":" << fin.e4_tick
      << ",\"E5_proto_lang\":" << fin.e5_tick << "}";
    if (alien_champ_weights && !alien_champ_weights->empty()) {
        f << ",\n\"alien_champion_weights\":[";
        for (size_t i = 0; i < alien_champ_weights->size(); ++i) {
            f << std::fixed << std::setprecision(5) << (*alien_champ_weights)[i] << (i + 1 < alien_champ_weights->size() ? "," : "");
        }
        f << "]";
    }
    f << ",\n\"frames\":[\n";
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& rf = frames[fi];
        f << "{\"tick\":" << rf.tick
          << ",\"pop\":" << rf.pop
          << ",\"roles\":[" << rf.role_counts[0] << "," << rf.role_counts[1] << "," << rf.role_counts[2] << "," << rf.role_counts[3] << "]"
          << ",\"sun_share\":" << std::fixed << std::setprecision(4) << rf.sun_share
          << ",\"bite_share\":" << rf.bite_share
          << ",\"cache_share\":" << rf.cache_share
          << ",\"sun_corr\":" << rf.sun_corr
          << ",\"mi_emit\":" << rf.mi_emit
          << ",\"mi_hear\":" << rf.mi_hear
          << ",\"sun_32\":[";
        for (int i = 0; i < 1024; ++i) f << rf.sun_32[i] << (i + 1 < 1024 ? "," : "");
        f << "],\"cache_32\":[";
        for (int i = 0; i < 1024; ++i) f << rf.cache_32[i] << (i + 1 < 1024 ? "," : "");
        f << "],\"creatures\":[";
        for (size_t ci = 0; ci < rf.creatures.size(); ++ci) {
            const auto& cs = rf.creatures[ci];
            f << "[" << cs.x << "," << cs.y << "," << cs.dir << ","
              << std::setprecision(2) << cs.energy << ","
              << cs.role << "," << cs.emitted_bin << ","
              << std::setprecision(3) << cs.sun_frac << "," << cs.bite_frac << "," << cs.cache_frac
              << "," << (cs.is_alien ? 1 : 0) << "]"
              << (ci + 1 < rf.creatures.size() ? "," : "");
        }
        f << "]}" << (fi + 1 < frames.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static void run_transplants(const Config& cfg, const std::string& out_path, const std::string& replay_inv_path, int threads) {
    constexpr int W_POOL = 50;
    constexpr int N_PAIRS = 20;
    int t_split = (cfg.ticks * 7) / 10;
    int post_ticks = cfg.ticks - t_split;

    // 1. Run 50 worlds up to t_split
    std::vector<World> ckpts;
    ckpts.reserve(W_POOL);
    for (int i = 0; i < W_POOL; ++i) ckpts.emplace_back(cfg, 5000ULL + i);
    {
        std::atomic<int> next_i{0};
        int nt = std::max(1, std::min(threads, W_POOL));
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    int i = next_i.fetch_add(1);
                    if (i >= W_POOL) break;
                    for (int tk = 0; tk < t_split; ++tk) ckpts[i].run_tick();
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // 2. Select 20 (Earth_i, Alien_j) pairs where Alien_j has stronger predation/signals/diversity than Earth_i
    struct PairSpec { int earth_idx; int alien_idx; };
    std::vector<PairSpec> pairs;
    for (int i = 0; i < W_POOL && static_cast<int>(pairs.size()) < N_PAIRS; ++i) {
        if (ckpts[i].creatures.size() < 20) continue;
        int best_j = -1;
        double best_diff = -1e9;
        auto e_sum = ckpts[i].summarize(5000ULL + i);
        for (int k = 1; k < W_POOL; ++k) {
            int j = (i + k * 7) % W_POOL;
            if (j == i || ckpts[j].creatures.size() < 30) continue;
            auto a_sum = ckpts[j].summarize(5000ULL + j);
            double diff = (a_sum.role_counts_end[1] - e_sum.role_counts_end[1]) * 0.5
                        + (a_sum.bite_share_end - e_sum.bite_share_end) * 40.0
                        + (a_sum.mi_emit_end - e_sum.mi_emit_end) * 30.0
                        + (a_sum.role_counts_end[2] - e_sum.role_counts_end[2]) * 0.2;
            if (diff > best_diff) {
                best_diff = diff;
                best_j = j;
            }
        }
        if (best_j >= 0) pairs.push_back({i, best_j});
    }

    struct TripResult {
        int pair_id = 0;
        uint64_t earth_seed = 0, alien_seed = 0;
        WorldSummary unmod, sham, alien;
        int alien_descendants_end = 0;
        double alien_pop_frac_end = 0.0;
    };
    std::vector<TripResult> results(pairs.size());
    std::atomic<int> next_p{0};
    int nt = std::max(1, std::min(threads, static_cast<int>(pairs.size())));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int p = next_p.fetch_add(1);
                if (p >= static_cast<int>(pairs.size())) break;
                const auto& ps = pairs[p];
                auto alien_squad = pick_alien_squad(ckpts[ps.alien_idx], 15);
                SplitMix64 sham_rng(880000ULL + p);
                std::vector<std::array<float, N_WEIGHTS>> sham_squad(15);
                for (auto& sw : sham_squad) {
                    for (float& x : sw) x = static_cast<float>(sham_rng.next_gauss(0.4));
                }

                constexpr uint32_t ALIEN_TAG = 999002u;
                constexpr uint32_t SHAM_TAG = 999001u;

                World w_unmod = ckpts[ps.earth_idx];
                w_unmod.rng = SplitMix64(900000ULL + p);
                for (int tk = 0; tk < post_ticks; ++tk) w_unmod.run_tick();

                World w_sham = ckpts[ps.earth_idx];
                w_sham.rng = SplitMix64(900000ULL + p);
                inject_squad(w_sham, sham_squad, 770000ULL + p, SHAM_TAG);
                for (int tk = 0; tk < post_ticks; ++tk) w_sham.run_tick();

                World w_alien = ckpts[ps.earth_idx];
                w_alien.rng = SplitMix64(900000ULL + p);
                inject_squad(w_alien, alien_squad, 770000ULL + p, ALIEN_TAG);
                for (int tk = 0; tk < post_ticks; ++tk) w_alien.run_tick();

                TripResult tr;
                tr.pair_id = p;
                tr.earth_seed = 5000ULL + ps.earth_idx;
                tr.alien_seed = 5000ULL + ps.alien_idx;
                tr.unmod = w_unmod.summarize(tr.earth_seed);
                tr.sham = w_sham.summarize(tr.earth_seed);
                tr.alien = w_alien.summarize(tr.earth_seed);
                int adesc = 0;
                for (const auto& c : w_alien.creatures) {
                    if (c.lineage == ALIEN_TAG) adesc++;
                }
                tr.alien_descendants_end = adesc;
                tr.alien_pop_frac_end = w_alien.creatures.empty() ? 0.0 : static_cast<double>(adesc) / w_alien.creatures.size();
                results[p] = std::move(tr);
            }
        });
    }
    for (auto& th : pool) th.join();

    // Pick best surviving invasion pair for ge_replay_invasion.json (60 frames)
    if (!replay_inv_path.empty() && !results.empty()) {
        int best_p = 0;
        double best_sc = -1.0;
        for (size_t i = 0; i < results.size(); ++i) {
            double sc = results[i].alien_descendants_end * 2.0 + results[i].alien.bite_share_end * 100.0;
            if (sc > best_sc) { best_sc = sc; best_p = static_cast<int>(i); }
        }
        const auto& ps = pairs[best_p];
        constexpr uint32_t ALIEN_TAG = 999002u;
        auto alien_squad = pick_alien_squad(ckpts[ps.alien_idx], 15);
        std::vector<float> alien_champ_w(alien_squad[0].begin(), alien_squad[0].end());

        // Re-run chosen pair from t_split - 1200 .. cfg.ticks capturing 60 frames
        int pre_start = std::max(0, t_split - 1500);
        World w_inv(cfg, 5000ULL + ps.earth_idx);
        for (int tk = 0; tk < pre_start; ++tk) w_inv.run_tick();
        std::vector<ReplayFrame> inv_frames;
        int span = cfg.ticks - pre_start;
        const int n_frames = 59;
        std::vector<int> snap_ticks;
        for (int i = 0; i <= n_frames; ++i) {
            int st = pre_start + (span * i) / n_frames;
            if (snap_ticks.empty() || snap_ticks.back() != st) snap_ticks.push_back(st);
        }
        size_t ns = 0;
        bool injected = false;
        while (w_inv.tick < cfg.ticks) {
            if (!injected && w_inv.tick == t_split) {
                w_inv.rng = SplitMix64(900000ULL + best_p);
                inject_squad(w_inv, alien_squad, 770000ULL + best_p, ALIEN_TAG);
                injected = true;
            }
            if (ns < snap_ticks.size() && w_inv.tick == snap_ticks[ns]) {
                inv_frames.push_back(capture_replay_frame(w_inv, ALIEN_TAG));
                ns++;
            }
            w_inv.run_tick();
        }
        if (ns < snap_ticks.size() && w_inv.tick == snap_ticks[ns]) {
            inv_frames.push_back(capture_replay_frame(w_inv, ALIEN_TAG));
        }
        save_replay_json(replay_inv_path, 5000ULL + ps.earth_idx, w_inv, inv_frames, &alien_champ_w, t_split, 5000ULL + ps.alien_idx);
    }

    std::ofstream f(out_path);
    f << "{\n\"split_tick\":" << t_split << ",\"post_ticks\":" << post_ticks << ",\"pairs\":[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        f << "{\"pair_id\":" << r.pair_id
          << ",\"earth_seed\":" << r.earth_seed
          << ",\"alien_seed\":" << r.alien_seed
          << ",\"alien_descendants_end\":" << r.alien_descendants_end
          << ",\"alien_pop_frac_end\":" << std::fixed << std::setprecision(4) << r.alien_pop_frac_end
          << ",\"ctrl_unmodified\":";
        write_summary_json(f, r.unmod, false, false);
        f << ",\"ctrl_sham\":";
        write_summary_json(f, r.sham, false, false);
        f << ",\"treat_alien\":";
        write_summary_json(f, r.alien, false, false);
        f << "}" << (i + 1 < results.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

} // namespace ge

int main(int argc, char** argv) {
    using namespace ge;
    std::string mode = "pilot";
    std::string out_path = "ge_out.json";
    std::string replay_inv_path = "";
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 8;

    Config cfg;
    uint64_t base_seed = 5000;
    int n_worlds = 10;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--replay-inv-out" && i + 1 < argc) replay_inv_path = argv[++i];
        else if (a == "--worlds" && i + 1 < argc) n_worlds = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) cfg.ticks = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--refill" && i + 1 < argc) cfg.refill_rate = std::stod(argv[++i]);
        else if (a == "--decay" && i + 1 < argc) cfg.decay_rate = std::stod(argv[++i]);
        else if (a == "--no-signals") cfg.no_signals = true;
    }

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "verify_physics") {
        Config vcfg = cfg;
        vcfg.ticks = 2000;
        World w1(vcfg, 4242);
        World w2(vcfg, 4242);
        double max_err = 0.0;
        for (int t = 0; t < vcfg.ticks; ++t) {
            w1.run_tick();
            w2.run_tick();
            max_err = std::max(max_err, w1.physics_error());
        }
        std::ostringstream s1, s2;
        write_summary_json(s1, w1.summarize(4242), true, true);
        write_summary_json(s2, w2.summarize(4242), true, true);
        bool det_ok = (s1.str() == s2.str());
        bool phys_ok = (max_err < 1e-3);
        std::cout << "verify_physics pop=" << w1.creatures.size()
                  << " max_energy_err=" << std::scientific << std::setprecision(4) << max_err
                  << " deterministic=" << (det_ok ? "YES" : "NO")
                  << " pass=" << (det_ok && phys_ok ? "YES" : "NO") << "\n";
        return (det_ok && phys_ok) ? 0 : 1;
    } else if (mode == "ensemble" || mode == "pilot") {
        auto worlds = run_parallel_worlds(cfg, base_seed, n_worlds, threads);
        save_ensemble_json(out_path, cfg, worlds);
    } else if (mode == "transplants") {
        run_transplants(cfg, out_path, replay_inv_path, threads);
    } else if (mode == "replay") {
        // Scan 16 candidates to find a rich world with highest milestones + trophic balance
        auto cands = run_parallel_worlds(cfg, base_seed, 16, threads);
        uint64_t best_seed = base_seed;
        double best_sc = -1.0;
        for (const auto& c : cands) {
            if (c.extinct) continue;
            int m_cnt = (c.e1_sun_tick >= 0) + (c.e2_predation_tick >= 0) + (c.e3_scavenging_tick >= 0)
                      + (c.e4_arms_race_tick >= 0) + (c.e5_proto_lang_tick >= 0);
            double sc = m_cnt * 50.0 + std::min(c.role_counts_end[1], c.role_counts_end[2]) * 0.5
                      + c.mi_emit_end * 40.0 + std::min(600, c.pop_end) * 0.05;
            if (sc > best_sc) { best_sc = sc; best_seed = c.seed; }
        }
        World w(cfg, best_seed);
        std::vector<ReplayFrame> frames;
        const int n_frames = 119; // 120 frames including t=0
        std::vector<int> snap_ticks;
        for (int i = 0; i <= n_frames; ++i) {
            int st = (cfg.ticks * i) / n_frames;
            if (snap_ticks.empty() || snap_ticks.back() != st) snap_ticks.push_back(st);
        }
        size_t ns = 0;
        if (ns < snap_ticks.size() && snap_ticks[ns] == 0) {
            frames.push_back(capture_replay_frame(w));
            ns++;
        }
        for (int t = 1; t <= cfg.ticks; ++t) {
            w.run_tick();
            if (ns < snap_ticks.size() && t == snap_ticks[ns]) {
                frames.push_back(capture_replay_frame(w));
                ns++;
            }
        }
        save_replay_json(out_path, best_seed, w, frames);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Grid-Earth mode=" << mode << " done in " << std::fixed << std::setprecision(2) << secs << "s -> " << out_path << "\n";
    return 0;
}
