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

// Hearth-World: Pure-Thermodynamics Artificial Ecosystem
// 2D toroidal grid (48x48) with 3 physical fields:
//   - T[x,y]: local temperature (2D diffusion + Newton cooling toward seasonal T_ambient)
//   - F[x,y]: raw inert biomass (photosynthetic growth in summer; low digestive yield)
//   - U[x,y]: thermally softened energy (Arrhenius F -> U conversion in warm halo; high yield)
// Single exothermic oxidation law when F > 0 and T >= T_ign.
// ZERO hardcoded pyrophilia, tending, cooking, or ignition commands or rewards.

namespace hw {

constexpr int GRID_W = 48;
constexpr int GRID_H = 48;
constexpr int N_CELLS = GRID_W * GRID_H;
constexpr double PI = 3.14159265358979323846;

constexpr int N_IN = 14;
constexpr int N_HID = 10;
constexpr int N_OUT = 8;
constexpr int N_WEIGHTS = N_IN * N_HID + N_HID * N_HID + N_HID + N_HID * N_OUT + N_OUT; // 140+100+10+80+8 = 338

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
    inline double normal(double sigma = 1.0) {
        double u1 = std::max(1e-12, next_double());
        double u2 = next_double();
        return sigma * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

struct Config {
    int steps = 16000;
    double zero_lightning_frac = 0.70; // lightning = 0 for t >= 0.70 * steps
    int init_pop = 160;
    int max_pop = 700;
    bool empty_world = false;
    bool clueless_control = false;     // freeze/re-randomize child weights (no evolution)
    bool no_exothermic = false;        // Q = 0 (exothermic heat release disabled)

    // Pure thermodynamic & transport parameters
    double alpha_diff = 0.15;
    double alpha_cool = 0.085;
    double t_ign = 3.40;
    double k_ox = 0.11;
    double q_exotherm = 16.0;
    double f_grow_rate = 0.25;
    double f_wild_max = 2.05;       // photosynthetic saturation density
    double f_cap = 20.0;
    double u_cap = 20.0;
    double k_soften = 0.09;
    double u_char_rate = 0.15;

    // Environmental static discharge (first 70% of ticks only)
    double spark_prob_per_tick = 0.020;

    // Organism metabolic & kinetic constants
    double init_energy = 12.0;
    double e_split = 24.0;
    double carry_max = 3.0;
    double basal_cost = 0.008;
    double cold_drain = 0.032;
    double heat_damage = 0.55;
    double work_cost = 0.70;
    double dt_work = 1.24;          // friction heat per work_front stroke on solid F >= 1.5
    double mut_prob = 0.12;
    double mut_sigma = 0.12;
    int sample_interval = 200;
};

struct Creature {
    uint64_t id = 0;
    int x = 0, y = 0, dir = 0; // 0:N, 1:E, 2:S, 3:W
    double energy = 12.0;
    double carried_f = 0.0;
    double last_delta = 0.0;
    std::array<double, N_HID> h{};
    std::array<double, N_WEIGHTS> w{};
    // Observer-only counters (NEVER read inside physics)
    double obs_e_from_u = 0.0;
    double obs_e_from_f = 0.0;
    double obs_e_from_bite = 0.0;
    int obs_halo_ticks = 0;
    int obs_total_ticks = 0;
    int obs_drops_hot = 0;
    int obs_drops_cold = 0;
    int obs_work_ignitions = 0;
};

enum class HeatOrigin : uint8_t {
    NONE = 0,
    LIGHTNING = 1,
    CREATURE_WORK = 2,
    SPREAD = 3
};

struct IgnitionRecord {
    int tick = 0;
    int x = 0, y = 0;
    HeatOrigin origin = HeatOrigin::NONE;
    bool zero_lightning_era = false;
    int sustain_ticks = 0;
};

struct WorldSummary {
    uint64_t seed = 0;
    int pop_end = 0;
    double mean_energy_end = 0.0;
    double total_u_eaten = 0.0;
    double total_f_eaten = 0.0;
    double total_bite_eaten = 0.0;

    // Stage 1: Pyrophilia
    double winter_halo_occ = 0.0;    // fraction of winter creature-ticks in exothermically warmed T in [1.0, 3.5]
    double winter_halo_area_frac = 0.0; // fraction of winter grid tiles in warm halo
    double halo_enrichment = 0.0;    // winter_halo_occ / winter_halo_area_frac
    double overall_halo_occ = 0.0;
    double burn_death_frac = 0.0;
    bool stage1_pyrophilia = false;

    // Stage 2: Fire-Tending
    long long hot_drops = 0;
    long long cold_drops = 0;
    double fueling_enrichment = 0.0; // P(drop | facing T>=1.0) / P(drop | facing T<1.0)
    int hotspot_episodes = 0;
    double mean_hotspot_dur = 0.0;
    double max_hotspot_dur = 0.0;
    bool stage2_tending = false;

    // Stage 3: Zero-Lightning Fire-Making
    int env_ignitions_total = 0;
    int creature_ignitions_total = 0;
    int creature_ignitions_sustained = 0;
    int zero_lightning_ignitions_all = 0;
    int zero_lightning_ignitions_sustained = 0;
    bool stage3_firemaking = false;

    int stage1_tick = -1;
    int stage2_tick = -1;
    int stage3_tick = -1;

    // Champion genome (creature with highest obs_work_ignitions, tie-break energy)
    bool has_champion = false;
    std::array<double, N_WEIGHTS> champion_w{};
    int champion_ignitions = 0;

    // Trajectories
    std::vector<int> traj_ticks;
    std::vector<int> traj_pop;
    std::vector<int> traj_active_hotspots;
    std::vector<double> traj_winter_halo_occ;
    std::vector<double> traj_fuel_enrich;
    std::vector<int> traj_cum_zl_ign;
    std::vector<double> traj_mean_t_amb;
};

struct ReplayFrame {
    int tick = 0;
    double t_amb_mean = 0.0;
    bool zero_lightning_era = false;
    int pop = 0;
    int active_hotspots = 0;
    double winter_halo_occ = 0.0;
    double fueling_enrichment = 0.0;
    int cum_zl_ign = 0;
    // Downsampled 24x24 fields (stride 2) for compact JSON
    std::vector<double> t_24;
    std::vector<double> f_24;
    std::vector<double> u_24;
    struct CrSnap {
        int x, y, dir;
        double energy, carried_f, t_here;
        int role; // 0:raw-grazer, 1:halo-cooker, 2:predator, 3:tender/igniter
        int ignitions;
    };
    std::vector<CrSnap> creatures;
};

class Sim {
public:
    Config cfg;
    SplitMix64 rng;
    int tick = 0;
    int zl_start = 0;
    uint64_t next_cid = 1;

    std::vector<double> T, T_next, T_amb;
    std::vector<double> F, U;
    std::vector<int> occ; // creature index or -1
    std::vector<Creature> creatures;

    // Observer-only hotspot episode tracking (never read by physics)
    std::vector<uint8_t> tile_hot_active;
    std::vector<int> tile_hot_start;
    std::vector<int> tile_hot_above5_ticks;
    std::vector<HeatOrigin> tile_hot_origin;
    std::vector<uint8_t> tile_hot_zl;
    std::vector<int> tile_hot_rec_idx;
    std::vector<IgnitionRecord> ignitions;

    // Observer accumulators
    long long obs_total_cticks = 0;
    long long obs_halo_cticks = 0;
    long long obs_winter_cticks = 0;
    long long obs_winter_halo_cticks = 0;
    long long obs_winter_tiles_total = 0;
    long long obs_winter_halo_tiles = 0;
    long long obs_safety_spawns = 0;
    long long obs_total_deaths = 0;
    long long obs_burn_deaths = 0;
    long long obs_hot_drops = 0;
    long long obs_cold_drops = 0;
    long long obs_face_hot = 0;
    long long obs_face_cold = 0;
    double obs_tot_u = 0.0, obs_tot_f = 0.0, obs_tot_bite = 0.0;
    int obs_stage1_tick = -1, obs_stage2_tick = -1, obs_stage3_tick = -1;
    std::vector<int> finished_hotspot_durs;

    // Windowed accumulators for smooth trajectory
    long long win_winter_c = 0, win_winter_halo = 0;
    long long win_hot_drops = 0, win_cold_drops = 0;
    long long win_face_hot = 0, win_face_cold = 0;

    static inline int idx(int x, int y) {
        int wx = (x % GRID_W + GRID_W) % GRID_W;
        int wy = (y % GRID_H + GRID_H) % GRID_H;
        return wy * GRID_W + wx;
    }

    static constexpr int DX[4] = {0, 1, 0, -1};
    static constexpr int DY[4] = {-1, 0, 1, 0};

    Sim(const Config& c, uint64_t seed)
        : cfg(c), rng(seed),
          T(N_CELLS, 1.0), T_next(N_CELLS, 1.0), T_amb(N_CELLS, 1.0),
          F(N_CELLS, 1.5), U(N_CELLS, 0.0), occ(N_CELLS, -1),
          tile_hot_active(N_CELLS, 0), tile_hot_start(N_CELLS, -1),
          tile_hot_above5_ticks(N_CELLS, 0), tile_hot_origin(N_CELLS, HeatOrigin::NONE),
          tile_hot_zl(N_CELLS, 0), tile_hot_rec_idx(N_CELLS, -1) {
        zl_start = static_cast<int>(std::llround(cfg.steps * cfg.zero_lightning_frac));
        // Seed initial spatial F patches (moderate biomass, below wildfire runaway)
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                double p = 0.5 + 0.5 * std::sin(2.0 * PI * x / 16.0) * std::cos(2.0 * PI * y / 16.0);
                double f0 = 0.8 + (cfg.f_wild_max - 0.6) * std::pow(p, 2.0) + 0.4 * rng.next_double();
                F[idx(x, y)] = std::clamp(f0, 0.3, cfg.f_cap);
            }
        }
        update_ambient(0);
        T = T_amb;

        if (!cfg.empty_world) {
            for (int i = 0; i < cfg.init_pop; ++i) {
                spawn_random_creature();
            }
        }
    }

    void spawn_random_creature() {
        for (int tries = 0; tries < 30; ++tries) {
            int x = static_cast<int>(rng.uniform_int(GRID_W));
            int y = static_cast<int>(rng.uniform_int(GRID_H));
            int id_cell = idx(x, y);
            if (occ[id_cell] >= 0) continue;
            Creature cr;
            cr.id = next_cid++;
            cr.x = x;
            cr.y = y;
            cr.dir = static_cast<int>(rng.uniform_int(4));
            cr.energy = cfg.init_energy;
            for (double& wv : cr.w) wv = rng.normal(0.45);
            int b_out_off = N_IN * N_HID + N_HID * N_HID + N_HID + N_HID * N_OUT;
            for (int a = 0; a < N_OUT; ++a) cr.w[b_out_off + a] = rng.normal(0.05);
            occ[id_cell] = static_cast<int>(creatures.size());
            creatures.push_back(std::move(cr));
            return;
        }
    }

    void update_ambient(int t) {
        // Seasonal cycle period = 1000 ticks (starts at Summer peak cos(0)=1)
        double season = 0.5 + 0.5 * std::cos(2.0 * PI * static_cast<double>(t) / 1000.0);
        for (int y = 0; y < GRID_H; ++y) {
            double band = 0.12 * std::sin(2.0 * PI * (static_cast<double>(y) / GRID_H + 0.00015 * t));
            double val = std::clamp(0.95 * season + band, 0.0, 1.15);
            for (int x = 0; x < GRID_W; ++x) {
                T_amb[y * GRID_W + x] = val;
            }
        }
    }

    int eval_brain(Creature& cr, const std::array<double, N_IN>& in) {
        const auto& w = cr.w;
        int off = 0;
        std::array<double, N_HID> h_new{};
        for (int j = 0; j < N_HID; ++j) {
            double sum = w[off + N_IN * N_HID + N_HID * N_HID + j]; // bias
            for (int i = 0; i < N_IN; ++i) sum += w[i * N_HID + j] * in[i];
            for (int k = 0; k < N_HID; ++k) sum += w[N_IN * N_HID + k * N_HID + j] * cr.h[k];
            h_new[j] = std::tanh(sum);
        }
        cr.h = h_new;
        off = N_IN * N_HID + N_HID * N_HID + N_HID;
        int best_a = 0;
        double best_v = -1e18;
        for (int a = 0; a < N_OUT; ++a) {
            double sum = w[off + N_HID * N_OUT + a];
            for (int j = 0; j < N_HID; ++j) sum += w[off + j * N_OUT + a] * h_new[j];
            if (sum > best_v) {
                best_v = sum;
                best_a = a;
            }
        }
        return best_a;
    }

    double max_nbr_T(int x, int y) const {
        double mx = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                mx = std::max(mx, T[idx(x + dx, y + dy)]);
            }
        }
        return mx;
    }

    void observer_record_crossing(int cell_idx, HeatOrigin origin, bool was_nbr_hot) {
        if (tile_hot_active[cell_idx]) return;
        tile_hot_active[cell_idx] = 1;
        tile_hot_start[cell_idx] = tick;
        tile_hot_above5_ticks[cell_idx] = (T[cell_idx] > 5.0 ? 1 : 0);
        // Only credit CREATURE_WORK if not adjacent to an existing hot core (no spread confusion)
        HeatOrigin eff_orig = (origin == HeatOrigin::CREATURE_WORK && was_nbr_hot) ? HeatOrigin::SPREAD : origin;
        tile_hot_origin[cell_idx] = eff_orig;
        bool zl = (tick >= zl_start);
        tile_hot_zl[cell_idx] = zl ? 1 : 0;

        IgnitionRecord rec;
        rec.tick = tick;
        rec.x = cell_idx % GRID_W;
        rec.y = cell_idx / GRID_W;
        rec.origin = eff_orig;
        rec.zero_lightning_era = zl;
        rec.sustain_ticks = 0;
        tile_hot_rec_idx[cell_idx] = static_cast<int>(ignitions.size());
        ignitions.push_back(rec);
    }

    // Pure thermodynamic step: strictly local physical fields and neutral actions
    void run_tick() {
        tick++;
        update_ambient(tick);

        // 1. Environmental static discharge (first 70% of ticks only; 0 during Zero-Lightning Era)
        if (tick < zl_start && rng.next_double() < cfg.spark_prob_per_tick) {
            int sx = static_cast<int>(rng.uniform_int(GRID_W));
            int sy = static_cast<int>(rng.uniform_int(GRID_H));
            int si = idx(sx, sy);
            if (F[si] >= 1.2 && T[si] < cfg.t_ign) {
                T[si] = cfg.t_ign + 0.35;
                observer_record_crossing(si, HeatOrigin::LIGHTNING, false);
            }
        }

        // 2. Creature local sensing + neutral actions
        if (!cfg.empty_world && !creatures.empty()) {
            // Shuffle execution order deterministically
            std::vector<int> order(creatures.size());
            std::iota(order.begin(), order.end(), 0);
            for (size_t i = order.size(); i > 1; --i) {
                size_t j = rng.uniform_int(static_cast<uint32_t>(i));
                std::swap(order[i - 1], order[j]);
            }

            std::vector<Creature> newborns;
            for (int ci : order) {
                Creature& cr = creatures[ci];
                if (cr.energy <= 0.0) continue;

                int x = cr.x, y = cr.y, d = cr.dir;
                int c_here = idx(x, y);
                int fx = (x + DX[d] + GRID_W) % GRID_W;
                int fy = (y + DY[d] + GRID_H) % GRID_H;
                int c_front = idx(fx, fy);
                int dl = (d + 3) & 3, dr = (d + 1) & 3;
                int c_left = idx(x + DX[dl], y + DY[dl]);
                int c_right = idx(x + DX[dr], y + DY[dr]);

                int nbr_cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        if (occ[idx(x + dx, y + dy)] >= 0) nbr_cnt++;
                    }
                }
                auto get_cr = [&](int idx_c) -> Creature& {
                    int n_base = static_cast<int>(creatures.size());
                    return (idx_c < n_base) ? creatures[idx_c] : newborns[idx_c - n_base];
                };
                int front_ci = occ[c_front];
                double nbr_ahead = 0.0;
                if (front_ci >= 0) {
                    const Creature& fc = get_cr(front_ci);
                    if (fc.energy > 0.0) {
                        nbr_ahead = 0.5 + 0.5 * std::clamp(fc.energy / cfg.e_split, 0.0, 1.0);
                    }
                }

                double th = T[c_here];
                double tf = T[c_front];
                double tamb = T_amb[c_here];
                double tamb_f = T_amb[c_front];
                double therm_stress = (th > 4.5) ? 1.0 : ((th < 1.0) ? -(1.0 - th) : 0.0);

                std::array<double, N_IN> in{
                    cr.energy / cfg.e_split,
                    cr.carried_f / cfg.carry_max,
                    th / 5.0,
                    tf / 5.0,
                    (T[c_left] - T[c_right]) / 3.0,
                    F[c_here] / 10.0,
                    F[c_front] / 10.0,
                    U[c_here] / 10.0,
                    U[c_front] / 10.0,
                    nbr_ahead,
                    nbr_cnt / 8.0,
                    tamb,
                    std::clamp(cr.last_delta, -1.0, 1.0),
                    therm_stress
                };

                // Observer-only facing & halo counts (exothermic warmth adjacent to active core)
                obs_total_cticks++;
                cr.obs_total_ticks++;
                bool near_hot = (max_nbr_T(x, y) >= cfg.t_ign);
                bool in_halo = (near_hot && th >= 1.0 && th <= 3.5 && (th - tamb) >= 0.45);
                if (in_halo) {
                    obs_halo_cticks++;
                    cr.obs_halo_ticks++;
                }
                if (tamb < 0.7) {
                    obs_winter_cticks++;
                    win_winter_c++;
                    if (in_halo) {
                        obs_winter_halo_cticks++;
                        win_winter_halo++;
                    }
                }
                bool face_exotherm = (tf >= 2.0 && (tf - tamb_f) >= 1.2);
                if (face_exotherm) { obs_face_hot++; win_face_hot++; }
                else { obs_face_cold++; win_face_cold++; }

                int act = eval_brain(cr, in);
                double e_start = cr.energy;

                // Thermodynamic basal + cold drain + heat damage
                double drain = cfg.basal_cost;
                if (th < 1.0) drain += cfg.cold_drain * (1.0 - th);
                else if (th > 4.5) drain += cfg.heat_damage * (th - 4.5);
                cr.energy -= drain;

                switch (act) {
                    case 0: // stay
                        break;
                    case 1: // step_forward
                        cr.energy -= 0.03;
                        if (occ[c_front] < 0) {
                            occ[c_here] = -1;
                            cr.x = fx;
                            cr.y = fy;
                            occ[c_front] = ci;
                        }
                        break;
                    case 2: // turn_left
                        cr.energy -= 0.015;
                        cr.dir = dl;
                        break;
                    case 3: // turn_right
                        cr.energy -= 0.015;
                        cr.dir = dr;
                        break;
                    case 4: // eat (absorbs U at 90% yield or raw F at 20% yield)
                        if (U[c_here] > 0.05) {
                            double taken = std::min(2.0, U[c_here]);
                            U[c_here] -= taken;
                            double gained = 0.90 * taken;
                            cr.energy += gained;
                            cr.obs_e_from_u += gained;
                            obs_tot_u += gained;
                        } else if (F[c_here] > 0.05) {
                            double taken = std::min(2.0, F[c_here]);
                            F[c_here] -= taken;
                            double gained = 0.22 * taken;
                            cr.energy += gained;
                            cr.obs_e_from_f += gained;
                            obs_tot_f += gained;
                        }
                        break;
                    case 5: // pickup_F
                        cr.energy -= 0.015;
                        if (F[c_here] > 0.05 && cr.carried_f < cfg.carry_max) {
                            double take = std::min({1.0, F[c_here], cfg.carry_max - cr.carried_f});
                            F[c_here] -= take;
                            cr.carried_f += take;
                        }
                        break;
                    case 6: // drop_F_front
                        cr.energy -= 0.01;
                        if (cr.carried_f > 0.05 && F[c_front] < cfg.f_cap) {
                            double drop = std::min({1.5, cr.carried_f, cfg.f_cap - F[c_front]});
                            cr.carried_f -= drop;
                            F[c_front] += drop;
                            if (face_exotherm) {
                                cr.obs_drops_hot++;
                                obs_hot_drops++;
                                win_hot_drops++;
                            } else {
                                cr.obs_drops_cold++;
                                obs_cold_drops++;
                                win_cold_drops++;
                            }
                        }
                        break;
                    case 7: // work_front (kinetic effort on front tile: predation OR friction heating)
                        if (cr.energy >= cfg.work_cost) {
                            cr.energy -= cfg.work_cost;
                            if (front_ci >= 0 && get_cr(front_ci).energy > 0.0) {
                                Creature& vic = get_cr(front_ci);
                                double steal = std::min(4.0, 0.45 * vic.energy);
                                vic.energy -= steal;
                                double gain = 0.90 * steal;
                                cr.energy += gain;
                                cr.obs_e_from_bite += gain;
                                obs_tot_bite += gain;
                            } else if (F[c_front] >= 1.5) {
                                double t_before = T[c_front];
                                bool nbr_hot = (max_nbr_T(fx, fy) >= cfg.t_ign);
                                T[c_front] += cfg.dt_work;
                                if (t_before < cfg.t_ign && T[c_front] >= cfg.t_ign) {
                                    observer_record_crossing(c_front, HeatOrigin::CREATURE_WORK, nbr_hot);
                                    if (!nbr_hot) cr.obs_work_ignitions++;
                                }
                            }
                        }
                        break;
                }

                cr.last_delta = cr.energy - e_start;

                // Mitosis when energy >= E_split
                if (cr.energy >= cfg.e_split &&
                    static_cast<int>(creatures.size() + newborns.size()) < cfg.max_pop) {
                    int empty_cell = -1;
                    int ex = -1, ey = -1;
                    int start_d = static_cast<int>(rng.uniform_int(4));
                    for (int k = 0; k < 4; ++k) {
                        int cd = (start_d + k) & 3;
                        int nx = (cr.x + DX[cd] + GRID_W) % GRID_W;
                        int ny = (cr.y + DY[cd] + GRID_H) % GRID_H;
                        int ni = idx(nx, ny);
                        if (occ[ni] < 0) {
                            empty_cell = ni;
                            ex = nx;
                            ey = ny;
                            break;
                        }
                    }
                    if (empty_cell >= 0) {
                        double half = 0.5 * (cr.energy - 0.5);
                        cr.energy = half;
                        Creature child;
                        child.id = next_cid++;
                        child.x = ex;
                        child.y = ey;
                        child.dir = static_cast<int>(rng.uniform_int(4));
                        child.energy = half;
                        child.carried_f = 0.0;
                        if (cfg.clueless_control) {
                            child.w = cr.w; // non-evolving brains (zero mutation)
                        } else {
                            child.w = cr.w;
                            for (double& wv : child.w) {
                                if (rng.next_double() < cfg.mut_prob) wv += rng.normal(cfg.mut_sigma);
                            }
                        }
                        occ[empty_cell] = static_cast<int>(creatures.size() + newborns.size());
                        newborns.push_back(std::move(child));
                    }
                }
            }

            // Append newborns & remove dead (returning biomass to F)
            if (!newborns.empty()) {
                creatures.insert(creatures.end(), newborns.begin(), newborns.end());
            }
            for (size_t i = 0; i < creatures.size();) {
                if (creatures[i].energy <= 0.0) {
                    int ci_cell = idx(creatures[i].x, creatures[i].y);
                    obs_total_deaths++;
                    if (T[ci_cell] > 4.5) obs_burn_deaths++;
                    double ret_f = std::max(0.0, creatures[i].carried_f + 0.25);
                    F[ci_cell] = std::min(cfg.f_cap, F[ci_cell] + ret_f);
                    creatures[i] = std::move(creatures.back());
                    creatures.pop_back();
                } else {
                    ++i;
                }
            }
            std::fill(occ.begin(), occ.end(), -1);
            for (size_t i = 0; i < creatures.size(); ++i) {
                occ[idx(creatures[i].x, creatures[i].y)] = static_cast<int>(i);
            }

            // Safety immigration ONLY if population collapses near 0 in non-empty runs
            if (!cfg.empty_world && creatures.size() < 5) {
                for (int k = 0; k < 5; ++k) {
                    spawn_random_creature();
                    obs_safety_spawns++;
                }
            }
        }

        // 3. Exothermic oxidation + Arrhenius thermal softening + biomass growth
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                int i = y * GRID_W + x;
                double t_cur = T[i];
                double f_cur = F[i];

                // Exothermic oxidation law
                if (f_cur > 0.0 && t_cur >= cfg.t_ign) {
                    double ramp = std::clamp(0.55 + 0.45 * ((t_cur - cfg.t_ign) / 1.5), 0.55, 1.0);
                    double r_ox = std::min(f_cur, cfg.k_ox * std::min(f_cur, 1.0) * ramp);
                    F[i] -= r_ox;
                    if (!cfg.no_exothermic) {
                        T[i] += cfg.q_exotherm * r_ox;
                    }
                }

                // Arrhenius thermal bond-softening (F -> U in warm halo [1.0, 5.5])
                t_cur = T[i];
                f_cur = F[i];
                if (t_cur >= 1.0 && t_cur <= 5.5 && f_cur > 0.0 && U[i] < cfg.u_cap) {
                    double rate = cfg.k_soften * std::exp(-1.5 / t_cur) * f_cur;
                    double du = std::min({f_cur, cfg.u_cap - U[i], rate});
                    F[i] -= du;
                    U[i] += du;
                } else if (t_cur > 5.5 && U[i] > 0.0) {
                    U[i] = std::max(0.0, U[i] - cfg.u_char_rate);
                }

                // Seasonal photosynthetic biomass growth (saturates at f_wild_max)
                double tamb = T_amb[i];
                if (tamb > 0.15 && F[i] < cfg.f_wild_max) {
                    double gf = cfg.f_grow_rate * (tamb - 0.15) * (1.0 - F[i] / cfg.f_wild_max);
                    F[i] = std::min(cfg.f_wild_max, F[i] + gf);
                }
            }
        }

        // 4. 2D thermal diffusion + Newton cooling
        for (int y = 0; y < GRID_H; ++y) {
            int ym = (y == 0) ? (GRID_H - 1) : (y - 1);
            int yp = (y == GRID_H - 1) ? 0 : (y + 1);
            for (int x = 0; x < GRID_W; ++x) {
                int xm = (x == 0) ? (GRID_W - 1) : (x - 1);
                int xp = (x == GRID_W - 1) ? 0 : (x + 1);
                int i = y * GRID_W + x;
                double nbr_sum = T[ym * GRID_W + xm] + T[ym * GRID_W + x] + T[ym * GRID_W + xp]
                               + T[y * GRID_W + xm]                        + T[y * GRID_W + xp]
                               + T[yp * GRID_W + xm] + T[yp * GRID_W + x] + T[yp * GRID_W + xp];
                double t_nbr_avg = nbr_sum * 0.125;
                double tc = T[i];
                double tn = tc + cfg.alpha_diff * (t_nbr_avg - tc) - cfg.alpha_cool * (tc - T_amb[i]);
                T_next[i] = std::max(0.0, tn);
            }
        }
        T.swap(T_next);

        // 5. Observer-only hotspot lifecycle update & winter halo area
        for (int y = 0; y < GRID_H; ++y) {
            for (int x = 0; x < GRID_W; ++x) {
                int i = y * GRID_W + x;
                if (T_amb[i] < 0.7) {
                    obs_winter_tiles_total++;
                    if (T[i] >= 1.0 && T[i] <= 3.5 && (T[i] - T_amb[i]) >= 0.45 && max_nbr_T(x, y) >= cfg.t_ign) {
                        obs_winter_halo_tiles++;
                    }
                }
                if (T[i] >= cfg.t_ign) {
                    if (!tile_hot_active[i]) {
                        observer_record_crossing(i, HeatOrigin::SPREAD, true);
                    }
                    if (T[i] > 5.0) {
                        tile_hot_above5_ticks[i]++;
                        int ridx = tile_hot_rec_idx[i];
                        if (ridx >= 0) ignitions[ridx].sustain_ticks = tile_hot_above5_ticks[i];
                    }
                } else if (tile_hot_active[i]) {
                    finished_hotspot_durs.push_back(tick - tile_hot_start[i]);
                    tile_hot_active[i] = 0;
                    tile_hot_start[i] = -1;
                    tile_hot_above5_ticks[i] = 0;
                    tile_hot_rec_idx[i] = -1;
                }
            }
        }

        // Check milestone trigger ticks (observer only)
        if (obs_stage1_tick < 0 && obs_winter_cticks >= 500 && obs_winter_halo_tiles > 0) {
            double wh = static_cast<double>(obs_winter_halo_cticks) / obs_winter_cticks;
            double wa = static_cast<double>(obs_winter_halo_tiles) / obs_winter_tiles_total;
            if (wa > 0.0 && wh >= 0.002 && wh / wa >= 1.5) obs_stage1_tick = tick;
        }
        if (obs_stage2_tick < 0 && obs_hot_drops >= 15 && obs_face_hot > 0 && obs_face_cold > 0) {
            double r_hot = static_cast<double>(obs_hot_drops) / obs_face_hot;
            double r_cold = static_cast<double>(obs_cold_drops) / obs_face_cold;
            if (r_cold > 0.0 && r_hot / r_cold > 1.5) obs_stage2_tick = tick;
        }
        if (obs_stage3_tick < 0) {
            for (const auto& rec : ignitions) {
                if (rec.origin == HeatOrigin::CREATURE_WORK && rec.zero_lightning_era && rec.sustain_ticks >= 8) {
                    obs_stage3_tick = tick;
                    break;
                }
            }
        }
    }

    int count_active_hotspots() const {
        int c = 0;
        for (double tv : T) if (tv > 5.0) c++;
        return c;
    }

    int count_sustained_zl_ignitions() const {
        int c = 0;
        for (const auto& rec : ignitions) {
            if (rec.origin == HeatOrigin::CREATURE_WORK && rec.zero_lightning_era && rec.sustain_ticks >= 8) c++;
        }
        return c;
    }

    WorldSummary summarize(uint64_t seed) const {
        WorldSummary ws;
        ws.seed = seed;
        ws.pop_end = static_cast<int>(creatures.size());
        double esum = 0.0;
        for (const auto& cr : creatures) esum += cr.energy;
        ws.mean_energy_end = creatures.empty() ? 0.0 : esum / creatures.size();
        ws.total_u_eaten = obs_tot_u;
        ws.total_f_eaten = obs_tot_f;
        ws.total_bite_eaten = obs_tot_bite;

        ws.winter_halo_occ = obs_winter_cticks > 0 ? static_cast<double>(obs_winter_halo_cticks) / obs_winter_cticks : 0.0;
        ws.winter_halo_area_frac = obs_winter_tiles_total > 0 ? static_cast<double>(obs_winter_halo_tiles) / obs_winter_tiles_total : 0.0;
        ws.halo_enrichment = (ws.winter_halo_area_frac > 1e-6) ? (ws.winter_halo_occ / ws.winter_halo_area_frac) : 0.0;
        ws.overall_halo_occ = obs_total_cticks > 0 ? static_cast<double>(obs_halo_cticks) / obs_total_cticks : 0.0;
        ws.burn_death_frac = obs_total_deaths > 0 ? static_cast<double>(obs_burn_deaths) / obs_total_deaths : 0.0;
        ws.stage1_pyrophilia = (ws.halo_enrichment >= 1.5 && ws.winter_halo_occ >= 0.002 && ws.burn_death_frac < 0.20);

        ws.hot_drops = obs_hot_drops;
        ws.cold_drops = obs_cold_drops;
        if (obs_face_hot > 0 && obs_face_cold > 0) {
            double r_hot = static_cast<double>(obs_hot_drops) / obs_face_hot;
            double r_cold = static_cast<double>(obs_cold_drops) / obs_face_cold;
            ws.fueling_enrichment = (r_cold > 1e-12) ? (r_hot / r_cold) : (r_hot > 0.0 ? 10.0 : 0.0);
        }
        std::vector<int> all_durs = finished_hotspot_durs;
        for (int i = 0; i < N_CELLS; ++i) {
            if (tile_hot_active[i]) all_durs.push_back(tick - tile_hot_start[i]);
        }
        ws.hotspot_episodes = static_cast<int>(all_durs.size());
        if (!all_durs.empty()) {
            long long sd = 0;
            int mx = 0;
            for (int d : all_durs) { sd += d; if (d > mx) mx = d; }
            ws.mean_hotspot_dur = static_cast<double>(sd) / all_durs.size();
            ws.max_hotspot_dur = static_cast<double>(mx);
        }
        ws.stage2_tending = (ws.hot_drops >= 15 && ws.fueling_enrichment > 1.5);

        for (const auto& rec : ignitions) {
            if (rec.origin == HeatOrigin::LIGHTNING) ws.env_ignitions_total++;
            else if (rec.origin == HeatOrigin::CREATURE_WORK) {
                ws.creature_ignitions_total++;
                if (rec.sustain_ticks >= 8) ws.creature_ignitions_sustained++;
                if (rec.zero_lightning_era) {
                    ws.zero_lightning_ignitions_all++;
                    if (rec.sustain_ticks >= 8) ws.zero_lightning_ignitions_sustained++;
                }
            }
        }
        ws.stage3_firemaking = (ws.zero_lightning_ignitions_sustained >= 1);
        ws.stage1_tick = obs_stage1_tick;
        ws.stage2_tick = obs_stage2_tick;
        ws.stage3_tick = obs_stage3_tick;

        if (!creatures.empty()) {
            int best_i = 0;
            double best_sc = -1e18;
            for (size_t i = 0; i < creatures.size(); ++i) {
                double sc = creatures[i].obs_work_ignitions * 1000.0 + creatures[i].obs_drops_hot * 5.0 + creatures[i].energy;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_i = static_cast<int>(i);
                }
            }
            ws.has_champion = true;
            ws.champion_w = creatures[best_i].w;
            ws.champion_ignitions = creatures[best_i].obs_work_ignitions;
        }
        return ws;
    }

    ReplayFrame capture_replay_frame() const {
        ReplayFrame rf;
        rf.tick = tick;
        double ta = 0.0;
        for (double v : T_amb) ta += v;
        rf.t_amb_mean = ta / N_CELLS;
        rf.zero_lightning_era = (tick >= zl_start);
        rf.pop = static_cast<int>(creatures.size());
        rf.active_hotspots = count_active_hotspots();
        rf.winter_halo_occ = obs_winter_cticks > 0 ? static_cast<double>(obs_winter_halo_cticks) / obs_winter_cticks : 0.0;
        if (obs_face_hot > 0 && obs_face_cold > 0) {
            double r_hot = static_cast<double>(obs_hot_drops) / obs_face_hot;
            double r_cold = static_cast<double>(obs_cold_drops) / obs_face_cold;
            rf.fueling_enrichment = (r_cold > 1e-12) ? (r_hot / r_cold) : 0.0;
        }
        rf.cum_zl_ign = count_sustained_zl_ignitions();

        rf.t_24.reserve(24 * 24);
        rf.f_24.reserve(24 * 24);
        rf.u_24.reserve(24 * 24);
        for (int y = 0; y < GRID_H; y += 2) {
            for (int x = 0; x < GRID_W; x += 2) {
                double mt = 0.0, mf = 0.0, mu = 0.0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int i = idx(x + dx, y + dy);
                        mt = std::max(mt, T[i]);
                        mf += 0.25 * F[i];
                        mu += 0.25 * U[i];
                    }
                }
                rf.t_24.push_back(mt);
                rf.f_24.push_back(mf);
                rf.u_24.push_back(mu);
            }
        }
        rf.creatures.reserve(creatures.size());
        for (const auto& cr : creatures) {
            int role = 0;
            if (cr.obs_work_ignitions > 0 || cr.obs_drops_hot >= 3) role = 3;
            else if (cr.obs_e_from_bite > cr.obs_e_from_u + cr.obs_e_from_f) role = 2;
            else if (cr.obs_e_from_u > cr.obs_e_from_f) role = 1;
            rf.creatures.push_back({cr.x, cr.y, cr.dir, cr.energy, cr.carried_f, T[idx(cr.x, cr.y)], role, cr.obs_work_ignitions});
        }
        return rf;
    }
};

static WorldSummary run_single_world(const Config& cfg, uint64_t seed) {
    Sim sim(cfg, seed);
    WorldSummary traj;
    for (int s = 1; s <= cfg.steps; ++s) {
        sim.run_tick();
        if (s % cfg.sample_interval == 0 || s == cfg.steps) {
            traj.traj_ticks.push_back(s);
            traj.traj_pop.push_back(static_cast<int>(sim.creatures.size()));
            traj.traj_active_hotspots.push_back(sim.count_active_hotspots());
            double wh = sim.win_winter_c > 0 ? static_cast<double>(sim.win_winter_halo) / sim.win_winter_c : 0.0;
            traj.traj_winter_halo_occ.push_back(wh);
            double fe = 0.0;
            if (sim.win_face_hot > 0 && sim.win_face_cold > 0) {
                double rh = static_cast<double>(sim.win_hot_drops) / sim.win_face_hot;
                double rc = static_cast<double>(sim.win_cold_drops) / sim.win_face_cold;
                fe = (rc > 1e-12) ? (rh / rc) : 0.0;
            }
            traj.traj_fuel_enrich.push_back(fe);
            traj.traj_cum_zl_ign.push_back(sim.count_sustained_zl_ignitions());
            double ta = 0.0;
            for (double v : sim.T_amb) ta += v;
            traj.traj_mean_t_amb.push_back(ta / N_CELLS);
            sim.win_winter_c = sim.win_winter_halo = 0;
            sim.win_hot_drops = sim.win_cold_drops = 0;
            sim.win_face_hot = sim.win_face_cold = 0;
        }
    }
    WorldSummary ws = sim.summarize(seed);
    ws.traj_ticks = std::move(traj.traj_ticks);
    ws.traj_pop = std::move(traj.traj_pop);
    ws.traj_active_hotspots = std::move(traj.traj_active_hotspots);
    ws.traj_winter_halo_occ = std::move(traj.traj_winter_halo_occ);
    ws.traj_fuel_enrich = std::move(traj.traj_fuel_enrich);
    ws.traj_cum_zl_ign = std::move(traj.traj_cum_zl_ign);
    ws.traj_mean_t_amb = std::move(traj.traj_mean_t_amb);
    return ws;
}

static std::vector<WorldSummary> run_parallel(const Config& cfg, uint64_t base_seed, int n_worlds, int threads) {
    std::vector<WorldSummary> out(n_worlds);
    std::atomic<int> idx_atom{0};
    int nt = std::max(1, std::min(threads, n_worlds));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int i = idx_atom.fetch_add(1);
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
    f << std::fixed << std::setprecision(4);
    f << "{\n\"config\":{\"grid_w\":" << GRID_W << ",\"grid_h\":" << GRID_H
      << ",\"steps\":" << cfg.steps << ",\"zero_lightning_frac\":" << cfg.zero_lightning_frac
      << ",\"init_pop\":" << cfg.init_pop << ",\"max_pop\":" << cfg.max_pop
      << ",\"empty_world\":" << (cfg.empty_world ? "true" : "false")
      << ",\"clueless_control\":" << (cfg.clueless_control ? "true" : "false")
      << ",\"no_exothermic\":" << (cfg.no_exothermic ? "true" : "false")
      << ",\"alpha_diff\":" << cfg.alpha_diff << ",\"alpha_cool\":" << cfg.alpha_cool
      << ",\"t_ign\":" << cfg.t_ign << ",\"k_ox\":" << cfg.k_ox << ",\"q_exotherm\":" << cfg.q_exotherm
      << ",\"work_cost\":" << cfg.work_cost << ",\"dt_work\":" << cfg.dt_work << "},\n";
    f << "\"worlds\":[\n";
    for (size_t i = 0; i < worlds.size(); ++i) {
        const auto& w = worlds[i];
        f << "{\"seed\":" << w.seed
          << ",\"pop_end\":" << w.pop_end
          << ",\"mean_energy_end\":" << w.mean_energy_end
          << ",\"total_u_eaten\":" << w.total_u_eaten
          << ",\"total_f_eaten\":" << w.total_f_eaten
          << ",\"total_bite_eaten\":" << w.total_bite_eaten
          << ",\"winter_halo_occ\":" << w.winter_halo_occ
          << ",\"winter_halo_area_frac\":" << w.winter_halo_area_frac
          << ",\"halo_enrichment\":" << w.halo_enrichment
          << ",\"overall_halo_occ\":" << w.overall_halo_occ
          << ",\"burn_death_frac\":" << w.burn_death_frac
          << ",\"hot_drops\":" << w.hot_drops
          << ",\"cold_drops\":" << w.cold_drops
          << ",\"fueling_enrichment\":" << w.fueling_enrichment
          << ",\"hotspot_episodes\":" << w.hotspot_episodes
          << ",\"mean_hotspot_dur\":" << w.mean_hotspot_dur
          << ",\"max_hotspot_dur\":" << w.max_hotspot_dur
          << ",\"env_ignitions_total\":" << w.env_ignitions_total
          << ",\"creature_ignitions_total\":" << w.creature_ignitions_total
          << ",\"creature_ignitions_sustained\":" << w.creature_ignitions_sustained
          << ",\"zero_lightning_ignitions_all\":" << w.zero_lightning_ignitions_all
          << ",\"zero_lightning_ignitions_sustained\":" << w.zero_lightning_ignitions_sustained
          << ",\"stages\":{\"stage1_pyrophilia\":" << (w.stage1_pyrophilia ? "true" : "false")
          << ",\"stage2_tending\":" << (w.stage2_tending ? "true" : "false")
          << ",\"stage3_firemaking\":" << (w.stage3_firemaking ? "true" : "false") << "}"
          << ",\"stage_ticks\":{\"stage1\":" << w.stage1_tick
          << ",\"stage2\":" << w.stage2_tick << ",\"stage3\":" << w.stage3_tick << "}"
          << ",\"champion_ignitions\":" << w.champion_ignitions;
        auto write_ivec = [&](const std::vector<int>& v) {
            f << "[";
            for (size_t k = 0; k < v.size(); ++k) f << v[k] << (k + 1 < v.size() ? "," : "");
            f << "]";
        };
        auto write_dvec = [&](const std::vector<double>& v) {
            f << "[";
            for (size_t k = 0; k < v.size(); ++k) f << v[k] << (k + 1 < v.size() ? "," : "");
            f << "]";
        };
        f << ",\"traj_ticks\":"; write_ivec(w.traj_ticks);
        f << ",\"traj_pop\":"; write_ivec(w.traj_pop);
        f << ",\"traj_active_hotspots\":"; write_ivec(w.traj_active_hotspots);
        f << ",\"traj_winter_halo_occ\":"; write_dvec(w.traj_winter_halo_occ);
        f << ",\"traj_fuel_enrich\":"; write_dvec(w.traj_fuel_enrich);
        f << ",\"traj_cum_zl_ign\":"; write_ivec(w.traj_cum_zl_ign);
        f << ",\"traj_mean_t_amb\":"; write_dvec(w.traj_mean_t_amb);
        f << "}" << (i + 1 < worlds.size() ? ",\n" : "\n");
    }
    f << "],\n\"top_champions\":[\n";
    // Export top 5 evolved fire-maker champion genomes for interactive sandbox
    std::vector<size_t> idxs;
    for (size_t i = 0; i < worlds.size(); ++i) if (worlds[i].has_champion) idxs.push_back(i);
    std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
        if (worlds[a].zero_lightning_ignitions_sustained != worlds[b].zero_lightning_ignitions_sustained)
            return worlds[a].zero_lightning_ignitions_sustained > worlds[b].zero_lightning_ignitions_sustained;
        return worlds[a].champion_ignitions > worlds[b].champion_ignitions;
    });
    if (idxs.size() > 5) idxs.resize(5);
    for (size_t c = 0; c < idxs.size(); ++c) {
        const auto& w = worlds[idxs[c]];
        f << "{\"seed\":" << w.seed << ",\"champion_ignitions\":" << w.champion_ignitions
          << ",\"zl_sustained\":" << w.zero_lightning_ignitions_sustained << ",\"weights\":[";
        for (size_t k = 0; k < N_WEIGHTS; ++k) {
            f << w.champion_w[k] << (k + 1 < N_WEIGHTS ? "," : "");
        }
        f << "]}" << (c + 1 < idxs.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static void run_replay(const Config& cfg, uint64_t base_seed, const std::string& out_path, int threads) {
    // Find best hero world from 20 candidates
    int n_cand = 20;
    auto cands = run_parallel(cfg, base_seed, n_cand, threads);
    int best_i = 0;
    long long best_sc = -1;
    for (int i = 0; i < n_cand; ++i) {
        const auto& w = cands[i];
        long long sc = (w.stage3_firemaking ? 100000LL : 0LL)
                     + (w.stage2_tending ? 10000LL : 0LL)
                     + (w.stage1_pyrophilia ? 1000LL : 0LL)
                     + static_cast<long long>(w.zero_lightning_ignitions_sustained) * 500LL
                     + static_cast<long long>(w.hot_drops) * 5LL
                     + w.pop_end;
        if (sc > best_sc) { best_sc = sc; best_i = i; }
    }
    uint64_t win_seed = base_seed + static_cast<uint64_t>(best_i);

    Sim sim(cfg, win_seed);
    std::vector<ReplayFrame> frames;
    int target_frames = 140;
    int stride = std::max(1, cfg.steps / (target_frames - 1));
    frames.push_back(sim.capture_replay_frame());
    for (int s = 1; s <= cfg.steps; ++s) {
        sim.run_tick();
        if ((s % stride == 0 && static_cast<int>(frames.size()) < target_frames - 1) || s == cfg.steps) {
            frames.push_back(sim.capture_replay_frame());
        }
    }
    WorldSummary fin = sim.summarize(win_seed);

    std::ofstream f(out_path);
    f << std::fixed << std::setprecision(3);
    f << "{\n\"seed\":" << win_seed << ",\"grid_w\":" << GRID_W << ",\"grid_h\":" << GRID_H
      << ",\"steps\":" << cfg.steps << ",\"zero_lightning_start\":" << sim.zl_start << ",\n"
      << "\"stages\":{\"stage1_pyrophilia\":" << (fin.stage1_pyrophilia ? "true" : "false")
      << ",\"stage2_tending\":" << (fin.stage2_tending ? "true" : "false")
      << ",\"stage3_firemaking\":" << (fin.stage3_firemaking ? "true" : "false") << "},\n"
      << "\"summary\":{\"pop_end\":" << fin.pop_end
      << ",\"winter_halo_occ\":" << fin.winter_halo_occ
      << ",\"fueling_enrichment\":" << fin.fueling_enrichment
      << ",\"zl_sustained_ignitions\":" << fin.zero_lightning_ignitions_sustained
      << ",\"env_ignitions_total\":" << fin.env_ignitions_total << "},\n"
      << "\"ignitions\":[";
    int n_ign_out = 0;
    for (size_t i = 0; i < sim.ignitions.size(); ++i) {
        const auto& rec = sim.ignitions[i];
        if (rec.origin == HeatOrigin::SPREAD) continue;
        if (n_ign_out > 0) f << ",";
        f << "{\"tick\":" << rec.tick << ",\"x\":" << rec.x << ",\"y\":" << rec.y
          << ",\"origin\":\"" << (rec.origin == HeatOrigin::LIGHTNING ? "lightning" : "creature_work") << "\""
          << ",\"zero_lightning\":" << (rec.zero_lightning_era ? "true" : "false")
          << ",\"sustain_ticks\":" << rec.sustain_ticks << "}";
        n_ign_out++;
    }
    f << "],\n\"champion_weights\":[";
    if (fin.has_champion) {
        for (size_t k = 0; k < N_WEIGHTS; ++k) f << fin.champion_w[k] << (k + 1 < N_WEIGHTS ? "," : "");
    }
    f << "],\n\"frames\":[\n";
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& fr = frames[i];
        f << "{\"tick\":" << fr.tick
          << ",\"t_amb_mean\":" << fr.t_amb_mean
          << ",\"zero_lightning_era\":" << (fr.zero_lightning_era ? "true" : "false")
          << ",\"pop\":" << fr.pop
          << ",\"active_hotspots\":" << fr.active_hotspots
          << ",\"winter_halo_occ\":" << fr.winter_halo_occ
          << ",\"fueling_enrichment\":" << fr.fueling_enrichment
          << ",\"cum_zl_ign\":" << fr.cum_zl_ign;
        auto write_vec = [&](const std::vector<double>& v) {
            f << "[";
            for (size_t k = 0; k < v.size(); ++k) f << std::setprecision(2) << v[k] << (k + 1 < v.size() ? "," : "");
            f << "]";
        };
        f << ",\"t_24\":"; write_vec(fr.t_24);
        f << ",\"f_24\":"; write_vec(fr.f_24);
        f << ",\"u_24\":"; write_vec(fr.u_24);
        f << ",\"creatures\":[";
        for (size_t c = 0; c < fr.creatures.size(); ++c) {
            const auto& cr = fr.creatures[c];
            f << "[" << cr.x << "," << cr.y << "," << cr.dir << ","
              << std::setprecision(2) << cr.energy << "," << cr.carried_f << ","
              << cr.t_here << "," << cr.role << "," << cr.ignitions << "]"
              << (c + 1 < fr.creatures.size() ? "," : "");
        }
        f << "]}" << (i + 1 < frames.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static bool run_verify_physics() {
    Config cfg;
    cfg.steps = 2000;

    // 1. Determinism check
    auto w1 = run_single_world(cfg, 7777);
    auto w2 = run_single_world(cfg, 7777);
    bool det_ok = (w1.pop_end == w2.pop_end &&
                   std::abs(w1.mean_energy_end - w2.mean_energy_end) < 1e-12 &&
                   w1.hot_drops == w2.hot_drops &&
                   w1.creature_ignitions_total == w2.creature_ignitions_total);

    // 2. Empty world with lightning=0 produces strictly 0 ignitions
    Config ce = cfg;
    ce.empty_world = true;
    ce.zero_lightning_frac = 0.0;
    ce.steps = 1000;
    auto we = run_single_world(ce, 7778);
    bool empty_ok = (we.env_ignitions_total == 0 && we.creature_ignitions_total == 0 && we.hotspot_episodes == 0);

    // 3. 1-2 work_front strokes on cold/summer fuel NEVER reach T_ign; 4 consecutive strokes on dry F>=1.5 cross T_ign
    Config cf = cfg;
    cf.empty_world = true;
    cf.zero_lightning_frac = 0.0;
    auto test_strokes = [&](double t_init, double t_amb_fix, int n_strokes) -> double {
        Sim s(cf, 7779);
        std::fill(s.T.begin(), s.T.end(), t_init);
        std::fill(s.T_amb.begin(), s.T_amb.end(), t_amb_fix);
        int cell = Sim::idx(24, 24);
        s.F[cell] = 2.0;
        double max_t_seen = t_init;
        for (int k = 1; k <= n_strokes; ++k) {
            s.T[cell] += cf.dt_work;
            max_t_seen = std::max(max_t_seen, s.T[cell]);
            // Run diffusion step without overwriting T_amb
            for (int y = 0; y < GRID_H; ++y) {
                int ym = (y == 0) ? (GRID_H - 1) : (y - 1);
                int yp = (y == GRID_H - 1) ? 0 : (y + 1);
                for (int x = 0; x < GRID_W; ++x) {
                    int xm = (x == 0) ? (GRID_W - 1) : (x - 1);
                    int xp = (x == GRID_W - 1) ? 0 : (x + 1);
                    int i = y * GRID_W + x;
                    double nbr = s.T[ym * GRID_W + xm] + s.T[ym * GRID_W + x] + s.T[ym * GRID_W + xp]
                               + s.T[y * GRID_W + xm] + s.T[y * GRID_W + xp]
                               + s.T[yp * GRID_W + xm] + s.T[yp * GRID_W + x] + s.T[yp * GRID_W + xp];
                    s.T_next[i] = std::max(0.0, s.T[i] + cf.alpha_diff * (nbr * 0.125 - s.T[i]) - cf.alpha_cool * (s.T[i] - s.T_amb[i]));
                }
            }
            s.T.swap(s.T_next);
        }
        return max_t_seen;
    };
    double t2_cold = test_strokes(0.0, 0.0, 2);
    double t2_warm = test_strokes(1.0, 1.0, 2);
    double t4_cold = test_strokes(0.0, 0.0, 4);
    bool strokes_ok = (t2_cold < cfg.t_ign && t2_warm < cfg.t_ign && t4_cold >= cfg.t_ign);

    // 4. Zero NaN/Inf
    bool nan_ok = std::isfinite(w1.mean_energy_end) && std::isfinite(w1.winter_halo_occ) && std::isfinite(w1.fueling_enrichment);

    std::cout << "verify_physics"
              << " det=" << (det_ok ? "YES" : "NO")
              << " empty_ign=" << (we.env_ignitions_total + we.creature_ignitions_total)
              << " t2_cold=" << std::fixed << std::setprecision(4) << t2_cold
              << " t2_warm=" << t2_warm
              << " t4_cold=" << t4_cold
              << " t_ign=" << cfg.t_ign
              << " strokes_ok=" << (strokes_ok ? "YES" : "NO")
              << " finite=" << (nan_ok ? "YES" : "NO")
              << " pass=" << ((det_ok && empty_ok && strokes_ok && nan_ok) ? "YES" : "NO")
              << "\n";
    return det_ok && empty_ok && strokes_ok && nan_ok;
}

} // namespace hw

int main(int argc, char** argv) {
    using namespace hw;
    std::string mode = "ensemble";
    std::string out_path = "results/hw_out.json";
    int n_worlds = 12;
    uint64_t base_seed = 7000;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 8;

    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--worlds" && i + 1 < argc) n_worlds = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) cfg.steps = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--empty") cfg.empty_world = true;
        else if (a == "--clueless") cfg.clueless_control = true;
        else if (a == "--no-exothermic") cfg.no_exothermic = true;
        else if (a == "--work-cost" && i + 1 < argc) cfg.work_cost = std::stod(argv[++i]);
        else if (a == "--q-exo" && i + 1 < argc) cfg.q_exotherm = std::stod(argv[++i]);
        else if (a == "--f-grow" && i + 1 < argc) cfg.f_grow_rate = std::stod(argv[++i]);
        else if (a == "--f-wild" && i + 1 < argc) cfg.f_wild_max = std::stod(argv[++i]);
    }

    if (mode == "verify_physics") {
        return run_verify_physics() ? 0 : 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (mode == "ensemble") {
        auto worlds = run_parallel(cfg, base_seed, n_worlds, threads);
        save_ensemble_json(out_path, cfg, worlds);
    } else if (mode == "replay") {
        run_replay(cfg, base_seed, out_path, threads);
    } else {
        std::cerr << "Unknown mode\n";
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Hearth-World mode=" << mode << " done in " << std::fixed << std::setprecision(2) << secs << "s -> " << out_path << "\n";
    return 0;
}
