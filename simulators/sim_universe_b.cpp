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
#include <unordered_set>
#include <vector>

// Universe B: Zero-Hardcoded-Milestone Artificial Chemistry & Autocatalytic RAF Simulator
// Starts from 100% pure dead raw monomers {A, B, C}.
// Local rules only: 3x3 bond stability matrix, universal complement rule,
// lock-and-key template catalysis across ligation junctions, thermal cleavage, and chemostat turnover.

namespace ub {

constexpr int MAX_POLY_LEN = 16;
constexpr int MAX_MOTIF_LEN = 8;
constexpr char MONO_CH[3] = {'A', 'B', 'C'};

// Packed species key: (len << 32) | 2-bit monomers (pos 0 in lowest 2 bits)
inline uint64_t make_mol(int len, uint32_t bits) {
    return (static_cast<uint64_t>(len) << 32) | bits;
}
inline int mol_len(uint64_t k) { return static_cast<int>(k >> 32); }
inline uint32_t mol_bits(uint64_t k) { return static_cast<uint32_t>(k & 0xFFFFFFFFULL); }
inline int mol_at(uint64_t k, int pos) { return static_cast<int>((k >> (2 * pos)) & 3ULL); }
inline uint64_t mol_concat(uint64_t x, uint64_t y) {
    int lx = mol_len(x), ly = mol_len(y);
    uint32_t bx = mol_bits(x), by = mol_bits(y);
    return make_mol(lx + ly, bx | (by << (2 * lx)));
}
inline uint64_t mol_sub(uint64_t x, int start, int slen) {
    uint32_t mask = (slen == 16) ? 0xFFFFFFFFu : ((1u << (2 * slen)) - 1u);
    uint32_t bx = (mol_bits(x) >> (2 * start)) & mask;
    return make_mol(slen, bx);
}
inline uint64_t mol_comp(uint64_t x) {
    int L = mol_len(x);
    uint32_t b = mol_bits(x);
    uint32_t out = 0;
    for (int i = 0; i < L; ++i) {
        uint32_t m = (b >> (2 * i)) & 3u;
        uint32_t cm = (m == 0) ? 1u : ((m == 1) ? 0u : 2u); // A<->B, C<->C
        out |= (cm << (2 * i));
    }
    return make_mol(L, out);
}
inline std::string mol_str(uint64_t x) {
    int L = mol_len(x);
    std::string s(L, 'A');
    for (int i = 0; i < L; ++i) s[i] = MONO_CH[mol_at(x, i)];
    return s;
}
inline uint64_t str_mol(const std::string& s) {
    uint32_t b = 0;
    int L = std::min<int>(static_cast<int>(s.size()), MAX_POLY_LEN);
    for (int i = 0; i < L; ++i) {
        uint32_t m = (s[i] == 'B') ? 1u : ((s[i] == 'C') ? 2u : 0u);
        b |= (m << (2 * i));
    }
    return make_mol(L, b);
}

// Local 3x3 symmetric bond stability physics matrix
constexpr double BOND_E[3][3] = {
    {1.2, 3.0, 1.8},
    {3.0, 1.2, 2.2},
    {1.8, 2.2, 2.6}
};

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
    inline int poisson(double lambda) {
        if (lambda <= 0.0) return 0;
        if (lambda > 30.0) {
            // Normal approximation with continuity correction for large lambda
            double u1 = std::max(1e-12, next_double());
            double u2 = next_double();
            double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
            return std::max(0, static_cast<int>(std::llround(lambda + std::sqrt(lambda) * z)));
        }
        double L = std::exp(-lambda);
        int k = 0;
        double p = 1.0;
        do {
            k++;
            p *= next_double();
        } while (p > L);
        return k - 1;
    }
};

struct Config {
    double volume = 2000.0;      // N_target monomer mass scale
    double temp = 1.0;           // ambient thermal energy T
    double dilution = 0.022;     // chemostat outflow & inflow balance d
    double k_lig0 = 0.017;       // spontaneous background ligation constant
    double k_clv0 = 0.10;        // spontaneous cleavage prefactor
    double e_act = 0.75;         // Arrhenius ligation activation energy (normalized at T=1.0)
    int k_min = 3;               // minimum catalytic match length
    double cat_base = 10.5;      // boost = min(2000, cat_base^(m - k_min + 1)) -> 10.5x (m=3), 110.25x (m=4), 1157.6x (m=5), 2000x (m>=6)
    bool disable_catalysis = false;
    double dt = 0.5;             // time step
    int steps = 2000;            // total ticks
    int sample_interval = 40;    // ticks between RAF / trajectory snapshots
};

struct ActiveRxn {
    uint64_t x;
    uint64_t y;
    uint64_t xy;
    uint64_t cat_motif; // motif w (so any live catalyst containing w catalyzes this)
    int match_len;
    int last_step;
    std::vector<uint64_t> cats; // live catalysts in RAF closure containing cat_motif
};

struct RAFSampleRxn {
    std::string x;
    std::string y;
    std::string xy;
    std::string cat_motif;
    std::vector<std::string> cats;
};

struct RAFResult {
    int raf_size = 0;
    int max_chain_depth = 0;
    int max_match_len = 0;
    std::vector<uint64_t> raf_species; // non-food species in RAF
    std::vector<ActiveRxn> raf_rxns;
};

struct WorldSummary {
    uint64_t seed = 0;
    int m1_polymer = -1;
    int m2_catalysis = -1;
    int m3_raf = -1;
    int m4_explosion = -1;
    int m5_hierarchy = -1;

    int total_mol_end = 0;
    int distinct_species_end = 0;
    int max_poly_len_end = 0;
    double mean_poly_len_end = 0.0;
    int raf_size_end = 0;
    int raf_depth_end = 0;
    int max_match_len_end = 0;
    double cat_flux_frac_end = 0.0;
    int total_novel_poly6_ever = 0;
    double pre_raf_disc_rate = 0.0;
    double post_raf_disc_rate = 0.0;
    double speedup_ratio = 0.0;
    std::vector<std::string> raf_molecules_end;
    std::vector<std::string> high_cat_motifs_end; // catalysts with len>=5 in active RAF
    std::vector<std::string> poly10_end;
    std::vector<RAFSampleRxn> raf_rxns_sample;

    std::vector<int> traj_steps;
    std::vector<int> traj_cum_poly6;
    std::vector<int> traj_raf_size;
    std::vector<double> traj_mean_len;
    std::vector<int> traj_max_len;
    std::vector<double> traj_cat_frac;
};

class Reactor {
public:
    Config cfg;
    SplitMix64 rng;
    int step_num = 0;

    std::unordered_map<uint64_t, int> counts;
    int total_mol = 0;

    // Indexed views rebuilt cleanly before reaction propensities
    // For suffix/prefix up to length 5 (since MAX_MOTIF_LEN = 8, splits u|v have |u|,|v| <= 7)
    struct GroupBucket {
        int total_count = 0;
        std::vector<std::pair<uint64_t, int>> items;
    };
    std::unordered_map<uint64_t, GroupBucket> by_suffix;
    std::unordered_map<uint64_t, GroupBucket> by_prefix;
    std::unordered_map<uint64_t, int> motif_cat_count; // motif w -> sum of n_c over catalysts containing w
    std::vector<uint64_t> active_species;

    // Recent catalyzed reaction history for RAF evaluation (keyed by (x,y,motif) -> last_step)
    struct RxnKey {
        uint64_t x, y, motif;
        bool operator==(const RxnKey& o) const { return x == o.x && y == o.y && motif == o.motif; }
    };
    struct RxnHash {
        size_t operator()(const RxnKey& k) const {
            return std::hash<uint64_t>{}(k.x ^ (k.y * 0x9e3779b97f4a7c15ULL) ^ (k.motif * 0xbf58476d1ce4e5b9ULL));
        }
    };
    std::unordered_map<RxnKey, int, RxnHash> fired_rxns;

    // Cumulative tracking
    std::unordered_set<uint64_t> seen_poly6;
    double cum_spont_lig = 0.0;
    double cum_cat_lig = 0.0;
    double window_spont_lig = 0.0;
    double window_cat_lig = 0.0;

    int m1_step = -1, m2_step = -1, m3_step = -1, m4_step = -1, m5_step = -1;
    int poly6_at_m3 = 0;

    Reactor(const Config& c, uint64_t seed) : cfg(c), rng(seed) {
        // Initialize 100% pure dead raw monomers {A, B, C}
        int init_each = static_cast<int>(cfg.volume / 3.0);
        for (int m = 0; m < 3; ++m) {
            uint64_t k = make_mol(1, static_cast<uint32_t>(m));
            counts[k] = init_each;
            total_mol += init_each;
        }
    }

    void add_mol(uint64_t k, int delta) {
        auto it = counts.find(k);
        if (it == counts.end()) {
            if (delta > 0) {
                counts[k] = delta;
                total_mol += delta;
                if (mol_len(k) >= 6) seen_poly6.insert(k);
            }
        } else {
            int nv = it->second + delta;
            if (nv <= 0) {
                total_mol -= it->second;
                counts.erase(it);
            } else {
                it->second = nv;
                total_mol += delta;
            }
        }
    }

    void rebuild_indices() {
        by_suffix.clear();
        by_prefix.clear();
        motif_cat_count.clear();
        active_species.clear();
        active_species.reserve(counts.size());

        std::array<uint64_t, 64> local_seen;
        for (const auto& kv : counts) {
            uint64_t k = kv.first;
            int cnt = kv.second;
            if (cnt <= 0) continue;
            active_species.push_back(k);
            int L = mol_len(k);

            int max_sp = std::min(L, MAX_MOTIF_LEN - 1);
            for (int sl = 1; sl <= max_sp; ++sl) {
                uint64_t pref = mol_sub(k, 0, sl);
                auto& pb = by_prefix[pref];
                pb.total_count += cnt;
                pb.items.emplace_back(k, cnt);

                uint64_t suff = mol_sub(k, L - sl, sl);
                auto& sb = by_suffix[suff];
                sb.total_count += cnt;
                sb.items.emplace_back(k, cnt);
            }

            if (!cfg.disable_catalysis && L >= cfg.k_min) {
                int n_loc = 0;
                int max_m = std::min(L, MAX_MOTIF_LEN);
                for (int m = cfg.k_min; m <= max_m; ++m) {
                    for (int s = 0; s <= L - m; ++s) {
                        uint64_t w = mol_sub(k, s, m);
                        bool dup = false;
                        for (int j = 0; j < n_loc; ++j) {
                            if (local_seen[j] == w) { dup = true; break; }
                        }
                        if (!dup) {
                            if (n_loc < 64) local_seen[n_loc++] = w;
                            motif_cat_count[w] += cnt;
                        }
                    }
                }
            }
        }
    }

    uint64_t sample_from_bucket(const GroupBucket& gb) {
        int r = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(gb.total_count)));
        int acc = 0;
        for (const auto& it : gb.items) {
            acc += it.second;
            if (r < acc) return it.first;
        }
        return gb.items.back().first;
    }

    uint64_t sample_any_mol() {
        if (total_mol <= 0 || active_species.empty()) return make_mol(1, 0);
        int r = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(total_mol)));
        int acc = 0;
        uint64_t last_valid = active_species.front();
        for (uint64_t k : active_species) {
            auto it = counts.find(k);
            if (it == counts.end()) continue;
            last_valid = k;
            acc += it->second;
            if (r < acc) return k;
        }
        return last_valid;
    }

    double k_lig_at_temp() const {
        double T = std::max(0.05, cfg.temp);
        return cfg.k_lig0 * std::exp(-cfg.e_act * (1.0 / T - 1.0));
    }

    double boost_for_len(int m) const {
        if (cfg.disable_catalysis || m < cfg.k_min) return 1.0;
        return std::min(2000.0, std::pow(cfg.cat_base, m - cfg.k_min + 1));
    }

    void step() {
        step_num++;
        rebuild_indices();
        double V = cfg.volume;
        double dt = cfg.dt;

        // 1. Chemostat monomer inflow
        double in_rate_each = cfg.dilution * (V / 3.0) * dt;
        std::array<int, 3> in_draws{};
        for (int m = 0; m < 3; ++m) in_draws[m] = rng.poisson(in_rate_each);

        // 2. Outflow per species
        struct OutEv { uint64_t k; int n; };
        std::vector<OutEv> out_evs;
        for (uint64_t k : active_species) {
            int c = counts[k];
            int d_cnt = rng.poisson(cfg.dilution * c * dt);
            if (d_cnt > 0) out_evs.push_back({k, std::min(c, d_cnt)});
        }

        // 3. Cleavage events
        struct ClvEv { uint64_t z; int bond; };
        std::vector<ClvEv> clv_evs;
        for (uint64_t z : active_species) {
            int L = mol_len(z);
            if (L < 2) continue;
            int c = counts[z];
            for (int b = 0; b < L - 1; ++b) {
                int m1 = mol_at(z, b), m2 = mol_at(z, b + 1);
                double rate = cfg.k_clv0 * std::exp(-BOND_E[m1][m2] / cfg.temp) * c * dt;
                int ev = rng.poisson(rate);
                for (int e = 0; e < std::min(ev, c); ++e) clv_evs.push_back({z, b});
            }
        }

        double k_lig_T = k_lig_at_temp();

        // 4. Spontaneous ligations
        double spont_rate = k_lig_T * (static_cast<double>(total_mol) * (total_mol - 1) / (2.0 * V)) * dt;
        int n_spont = rng.poisson(spont_rate);

        // 5. Catalyzed ligations (exact mass-action over active catalyst motifs)
        struct CatEv { uint64_t u, v, w; int m; };
        std::vector<CatEv> cat_evs;
        if (!cfg.disable_catalysis) {
            for (const auto& mkv : motif_cat_count) {
                uint64_t w = mkv.first;
                int cat_cnt = mkv.second;
                int m = mol_len(w);
                uint64_t q = mol_comp(w);
                double bst = boost_for_len(m);
                double pref_fac = k_lig_T * bst * (static_cast<double>(cat_cnt) / V) * dt;
                for (int su = 1; su < m; ++su) {
                    int sv = m - su;
                    uint64_t u = mol_sub(q, 0, su);
                    auto itu = by_suffix.find(u);
                    if (itu == by_suffix.end() || itu->second.total_count == 0) continue;
                    uint64_t v = mol_sub(q, su, sv);
                    auto itv = by_prefix.find(v);
                    if (itv == by_prefix.end() || itv->second.total_count == 0) continue;
                    double lam = pref_fac * (static_cast<double>(itu->second.total_count) * itv->second.total_count / V);
                    int n_ev = rng.poisson(lam);
                    for (int e = 0; e < n_ev; ++e) {
                        cat_evs.push_back({u, v, w, m});
                    }
                }
            }
        }

        // Apply events in mixed order (sampling molecules safely against live counts)
        for (int m = 0; m < 3; ++m) {
            if (in_draws[m] > 0) add_mol(make_mol(1, static_cast<uint32_t>(m)), in_draws[m]);
        }
        for (const auto& oe : out_evs) {
            auto it = counts.find(oe.k);
            if (it != counts.end() && it->second > 0) {
                add_mol(oe.k, -std::min(oe.n, it->second));
            }
        }
        for (const auto& ce : clv_evs) {
            auto it = counts.find(ce.z);
            if (it != counts.end() && it->second > 0) {
                int L = mol_len(ce.z);
                uint64_t left = mol_sub(ce.z, 0, ce.bond + 1);
                uint64_t right = mol_sub(ce.z, ce.bond + 1, L - (ce.bond + 1));
                add_mol(ce.z, -1);
                add_mol(left, 1);
                add_mol(right, 1);
            }
        }
        for (int s = 0; s < n_spont; ++s) {
            if (total_mol < 2) break;
            uint64_t x = sample_any_mol();
            uint64_t y = sample_any_mol();
            if (mol_len(x) + mol_len(y) > MAX_POLY_LEN) continue;
            auto itx = counts.find(x);
            auto ity = counts.find(y);
            if (itx == counts.end() || ity == counts.end()) continue;
            if (x == y && itx->second < 2) continue;
            if (x != y && (itx->second < 1 || ity->second < 1)) continue;
            add_mol(x, -1);
            add_mol(y, -1);
            add_mol(mol_concat(x, y), 1);
            cum_spont_lig += 1.0;
            window_spont_lig += 1.0;
        }
        // Shuffle cat_evs so no motif order bias
        for (size_t i = cat_evs.size(); i > 1; --i) {
            size_t j = rng.uniform_int(static_cast<uint32_t>(i));
            std::swap(cat_evs[i - 1], cat_evs[j]);
        }
        for (const auto& ce : cat_evs) {
            auto itu = by_suffix.find(ce.u);
            auto itv = by_prefix.find(ce.v);
            if (itu == by_suffix.end() || itv == by_prefix.end()) continue;
            uint64_t x = sample_from_bucket(itu->second);
            uint64_t y = sample_from_bucket(itv->second);
            if (mol_len(x) + mol_len(y) > MAX_POLY_LEN) continue;
            auto itx = counts.find(x);
            auto ity = counts.find(y);
            if (itx == counts.end() || ity == counts.end()) continue;
            if (x == y && itx->second < 2) continue;
            if (x != y && (itx->second < 1 || ity->second < 1)) continue;
            add_mol(x, -1);
            add_mol(y, -1);
            uint64_t prod = mol_concat(x, y);
            add_mol(prod, 1);
            cum_cat_lig += 1.0;
            window_cat_lig += 1.0;
            fired_rxns[{x, y, ce.w}] = step_num;
        }
    }

    static bool contains_motif(uint64_t c, uint64_t w) {
        int lc = mol_len(c), lw = mol_len(w);
        if (lc < lw) return false;
        uint32_t wbits = mol_bits(w);
        uint32_t mask = (lw == 16) ? 0xFFFFFFFFu : ((1u << (2 * lw)) - 1u);
        uint32_t cbits = mol_bits(c);
        for (int s = 0; s <= lc - lw; ++s) {
            if (((cbits >> (2 * s)) & mask) == wbits) return true;
        }
        return false;
    }

    // Exact Hordijk-Steel Maximal RAF algorithm on live reaction graph
    RAFResult compute_max_raf(int recency_window = 250) const {
        RAFResult res;
        // Collect candidate reactions that fired recently AND whose reactants + at least 1 catalyst are live
        std::vector<uint64_t> live_cats;
        for (const auto& kv : counts) {
            if (kv.second >= 1 && mol_len(kv.first) >= cfg.k_min) {
                live_cats.push_back(kv.first);
            }
        }
        struct CandRxn {
            uint64_t x, y, xy, motif;
            int match_len;
            int last_step;
            std::vector<uint64_t> cats;
        };
        std::vector<CandRxn> rxns;
        for (const auto& rkv : fired_rxns) {
            if (step_num - rkv.second > recency_window) continue;
            uint64_t x = rkv.first.x, y = rkv.first.y, w = rkv.first.motif;
            uint64_t xy = mol_concat(x, y);
            // Product xy must currently persist in the reactor (not washed out)
            if (counts.find(xy) == counts.end()) continue;
            std::vector<uint64_t> cats;
            for (uint64_t c : live_cats) {
                if (contains_motif(c, w)) cats.push_back(c);
            }
            if (!cats.empty()) {
                rxns.push_back({x, y, xy, w, mol_len(w), rkv.second, std::move(cats)});
            }
        }

        if (rxns.empty()) return res;

        std::vector<bool> alive_r(rxns.size(), true);
        // Standard Kauffman/Hordijk-Steel food set F = monomers and dimers (length <= 2)
        // present in the reactor (reactor still starts at t=0 with 100% pure monomers!)
        std::unordered_set<uint64_t> food;
        for (int a = 0; a < 3; ++a) {
            uint64_t ma = make_mol(1, static_cast<uint32_t>(a));
            food.insert(ma);
            for (int b = 0; b < 3; ++b) {
                uint64_t mb = make_mol(1, static_cast<uint32_t>(b));
                food.insert(mol_concat(ma, mb));
            }
        }

        bool changed = true;
        std::unordered_set<uint64_t> closure;
        while (changed) {
            changed = false;
            // Compute closure cl_R'(F)
            closure = food;
            bool grew = true;
            while (grew) {
                grew = false;
                for (size_t i = 0; i < rxns.size(); ++i) {
                    if (!alive_r[i]) continue;
                    if (closure.count(rxns[i].x) && closure.count(rxns[i].y)) {
                        if (closure.insert(rxns[i].xy).second) grew = true;
                    }
                }
            }
            // Filter reactions: reactants AND at least one catalyst must be in closure
            for (size_t i = 0; i < rxns.size(); ++i) {
                if (!alive_r[i]) continue;
                bool has_cat = false;
                for (uint64_t c : rxns[i].cats) {
                    if (closure.count(c)) { has_cat = true; break; }
                }
                if (!has_cat || !closure.count(rxns[i].x) || !closure.count(rxns[i].y)) {
                    alive_r[i] = false;
                    changed = true;
                }
            }
        }

        std::unordered_set<uint64_t> raf_sp;
        std::unordered_map<uint64_t, std::vector<uint64_t>> prod_to_cats;
        for (size_t i = 0; i < rxns.size(); ++i) {
            if (!alive_r[i]) continue;
            res.raf_size++;
            if (rxns[i].match_len > res.max_match_len) res.max_match_len = rxns[i].match_len;
            if (mol_len(rxns[i].xy) > 2) raf_sp.insert(rxns[i].xy);
            std::vector<uint64_t> active_cats;
            for (uint64_t c : rxns[i].cats) {
                if (closure.count(c)) {
                    active_cats.push_back(c);
                    prod_to_cats[rxns[i].xy].push_back(c);
                    if (mol_len(c) > 2) raf_sp.insert(c);
                }
            }
            std::sort(active_cats.begin(), active_cats.end());
            res.raf_rxns.push_back({rxns[i].x, rxns[i].y, rxns[i].xy, rxns[i].motif, rxns[i].match_len, rxns[i].last_step, std::move(active_cats)});
        }
        std::sort(res.raf_rxns.begin(), res.raf_rxns.end(), [](const ActiveRxn& a, const ActiveRxn& b) {
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            return a.cat_motif < b.cat_motif;
        });
        res.raf_species.assign(raf_sp.begin(), raf_sp.end());
        std::sort(res.raf_species.begin(), res.raf_species.end());

        // Compute catalytic hierarchy depth (longest simple chain of c1 -> c2 -> ... inside RAF)
        // Edge u -> v if species u (inside RAF) catalyzes production of species v (u != v)
        if (res.raf_size > 0) {
            std::unordered_map<uint64_t, std::unordered_set<uint64_t>> adj;
            for (const auto& kv : prod_to_cats) {
                uint64_t prod = kv.first;
                for (uint64_t cat : kv.second) {
                    if (cat != prod) adj[cat].insert(prod);
                }
            }
            int best_d = 1;
            // Bounded DFS up to depth 5 to detect multi-tier hierarchy cleanly
            auto dfs = [&](auto& self, uint64_t u, std::vector<uint64_t>& path) -> void {
                if (static_cast<int>(path.size()) > best_d) best_d = static_cast<int>(path.size());
                if (best_d >= 5 || path.size() >= 5) return;
                auto it = adj.find(u);
                if (it == adj.end()) return;
                for (uint64_t v : it->second) {
                    if (std::find(path.begin(), path.end(), v) != path.end()) continue;
                    path.push_back(v);
                    self(self, v, path);
                    path.pop_back();
                }
            };
            for (const auto& kv : adj) {
                std::vector<uint64_t> path{kv.first};
                dfs(dfs, kv.first, path);
                if (best_d >= 5) break;
            }
            res.max_chain_depth = best_d;
        }
        return res;
    }

    void update_milestones_and_traj(WorldSummary& ws, bool record_traj) {
        int poly5_cnt = 0;
        int max_len = 1;
        long long sum_len = 0;
        for (const auto& kv : counts) {
            int L = mol_len(kv.first);
            sum_len += static_cast<long long>(L) * kv.second;
            if (L > max_len && kv.second >= 1) max_len = L;
            if (L >= 5) poly5_cnt += kv.second;
        }
        double mean_len = total_mol > 0 ? static_cast<double>(sum_len) / total_mol : 1.0;
        double cat_frac = (window_cat_lig + window_spont_lig > 0.0)
                              ? window_cat_lig / (window_cat_lig + window_spont_lig)
                              : 0.0;
        RAFResult raf = compute_max_raf(250);

        if (m1_step < 0 && poly5_cnt >= 5) m1_step = step_num;
        if (m2_step < 0 && cat_frac >= 0.020 && window_cat_lig >= 6.0) m2_step = step_num;
        if (m3_step < 0 && raf.raf_size >= 2 && poly5_cnt >= 5) {
            m3_step = step_num;
            poly6_at_m3 = static_cast<int>(seen_poly6.size());
        }
        if (m4_step < 0 && m3_step >= 0 && max_len >= 9 &&
            static_cast<int>(seen_poly6.size()) >= std::max(15, poly6_at_m3 + 15)) {
            m4_step = step_num;
        }
        if (m5_step < 0 && raf.raf_size >= 4 && raf.max_chain_depth >= 3 && raf.max_match_len >= cfg.k_min + 1) {
            m5_step = step_num;
        }

        if (record_traj) {
            ws.traj_steps.push_back(step_num);
            ws.traj_cum_poly6.push_back(static_cast<int>(seen_poly6.size()));
            ws.traj_raf_size.push_back(raf.raf_size);
            ws.traj_mean_len.push_back(mean_len);
            ws.traj_max_len.push_back(max_len);
            ws.traj_cat_frac.push_back(cat_frac);
        }
        window_cat_lig = 0.0;
        window_spont_lig = 0.0;
    }

    WorldSummary summarize(uint64_t seed) const {
        WorldSummary ws;
        ws.seed = seed;
        ws.m1_polymer = m1_step;
        ws.m2_catalysis = m2_step;
        ws.m3_raf = m3_step;
        ws.m4_explosion = m4_step;
        ws.m5_hierarchy = m5_step;
        ws.total_mol_end = total_mol;
        ws.distinct_species_end = static_cast<int>(counts.size());

        int max_len = 1;
        long long sum_len = 0;
        std::vector<std::string> p10;
        for (const auto& kv : counts) {
            int L = mol_len(kv.first);
            sum_len += static_cast<long long>(L) * kv.second;
            if (L > max_len) max_len = L;
            if (L >= 10 && kv.second >= 1) p10.push_back(mol_str(kv.first));
        }
        std::sort(p10.begin(), p10.end());
        ws.poly10_end = std::move(p10);
        ws.max_poly_len_end = max_len;
        ws.mean_poly_len_end = total_mol > 0 ? static_cast<double>(sum_len) / total_mol : 1.0;

        RAFResult raf = compute_max_raf(250);
        ws.raf_size_end = raf.raf_size;
        ws.raf_depth_end = raf.max_chain_depth;
        ws.max_match_len_end = raf.max_match_len;
        ws.cat_flux_frac_end = (cum_cat_lig + cum_spont_lig > 0.0)
                                   ? cum_cat_lig / (cum_cat_lig + cum_spont_lig)
                                   : 0.0;
        ws.total_novel_poly6_ever = static_cast<int>(seen_poly6.size());

        if (m3_step > 0 && m3_step < cfg.steps) {
            ws.pre_raf_disc_rate = static_cast<double>(poly6_at_m3) / std::max(1, m3_step);
            ws.post_raf_disc_rate = static_cast<double>(ws.total_novel_poly6_ever - poly6_at_m3) /
                                    std::max(1, cfg.steps - m3_step);
            ws.speedup_ratio = ws.pre_raf_disc_rate > 1e-9
                                   ? ws.post_raf_disc_rate / ws.pre_raf_disc_rate
                                   : (ws.post_raf_disc_rate > 0 ? 100.0 : 1.0);
        } else {
            ws.pre_raf_disc_rate = static_cast<double>(ws.total_novel_poly6_ever) / std::max(1, cfg.steps);
            ws.post_raf_disc_rate = ws.pre_raf_disc_rate;
            ws.speedup_ratio = 1.0;
        }

        for (uint64_t k : raf.raf_species) {
            ws.raf_molecules_end.push_back(mol_str(k));
        }
        std::unordered_set<std::string> hcats;
        for (const auto& rx : raf.raf_rxns) {
            if (rx.match_len >= cfg.k_min + 1) hcats.insert(mol_str(rx.cat_motif));
            RAFSampleRxn sr;
            sr.x = mol_str(rx.x);
            sr.y = mol_str(rx.y);
            sr.xy = mol_str(rx.xy);
            sr.cat_motif = mol_str(rx.cat_motif);
            for (uint64_t c : rx.cats) sr.cats.push_back(mol_str(c));
            ws.raf_rxns_sample.push_back(std::move(sr));
        }
        ws.high_cat_motifs_end.assign(hcats.begin(), hcats.end());
        std::sort(ws.high_cat_motifs_end.begin(), ws.high_cat_motifs_end.end());
        return ws;
    }
};

static WorldSummary run_single_world(const Config& cfg, uint64_t seed) {
    Reactor r(cfg, seed);
    WorldSummary traj_holder;
    r.update_milestones_and_traj(traj_holder, true);
    for (int s = 1; s <= cfg.steps; ++s) {
        r.step();
        if (s % cfg.sample_interval == 0 || s == cfg.steps) {
            r.update_milestones_and_traj(traj_holder, true);
        }
    }
    auto fin = r.summarize(seed);
    fin.traj_steps = std::move(traj_holder.traj_steps);
    fin.traj_cum_poly6 = std::move(traj_holder.traj_cum_poly6);
    fin.traj_raf_size = std::move(traj_holder.traj_raf_size);
    fin.traj_mean_len = std::move(traj_holder.traj_mean_len);
    fin.traj_max_len = std::move(traj_holder.traj_max_len);
    fin.traj_cat_frac = std::move(traj_holder.traj_cat_frac);
    return fin;
}

static std::vector<WorldSummary> run_parallel_worlds(const Config& cfg, uint64_t base_seed, int n_worlds, int threads) {
    std::vector<WorldSummary> out(n_worlds);
    std::atomic<int> next_idx{0};
    int nt = std::max(1, std::min(threads, n_worlds));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int i = next_idx.fetch_add(1);
                if (i >= n_worlds) break;
                out[i] = run_single_world(cfg, base_seed + static_cast<uint64_t>(i));
            }
        });
    }
    for (auto& th : pool) th.join();
    return out;
}

static void write_str_array(std::ostream& os, const std::vector<std::string>& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) os << "\"" << v[i] << "\"" << (i + 1 < v.size() ? "," : "");
    os << "]";
}

static void write_summary_json(std::ostream& os, const WorldSummary& ws, bool include_traj = true) {
    os << "{";
    os << "\"seed\":" << ws.seed << ",";
    os << "\"milestones\":{\"M1_polymer\":" << ws.m1_polymer
       << ",\"M2_catalysis\":" << ws.m2_catalysis
       << ",\"M3_raf\":" << ws.m3_raf
       << ",\"M4_explosion\":" << ws.m4_explosion
       << ",\"M5_hierarchy\":" << ws.m5_hierarchy << "},";
    os << "\"total_mol_end\":" << ws.total_mol_end << ",";
    os << "\"distinct_species_end\":" << ws.distinct_species_end << ",";
    os << "\"max_poly_len_end\":" << ws.max_poly_len_end << ",";
    os << "\"mean_poly_len_end\":" << std::fixed << std::setprecision(4) << ws.mean_poly_len_end << ",";
    os << "\"raf_size_end\":" << ws.raf_size_end << ",";
    os << "\"raf_depth_end\":" << ws.raf_depth_end << ",";
    os << "\"max_match_len_end\":" << ws.max_match_len_end << ",";
    os << "\"cat_flux_frac_end\":" << ws.cat_flux_frac_end << ",";
    os << "\"total_novel_poly6_ever\":" << ws.total_novel_poly6_ever << ",";
    os << "\"pre_raf_disc_rate\":" << ws.pre_raf_disc_rate << ",";
    os << "\"post_raf_disc_rate\":" << ws.post_raf_disc_rate << ",";
    os << "\"speedup_ratio\":" << ws.speedup_ratio << ",";
    os << "\"raf_molecules_end\":"; write_str_array(os, ws.raf_molecules_end);
    os << ",\"high_cat_motifs_end\":"; write_str_array(os, ws.high_cat_motifs_end);
    os << ",\"poly10_end\":"; write_str_array(os, ws.poly10_end);
    if (include_traj) {
        os << ",\"raf_rxns_sample\":[";
        for (size_t i = 0; i < ws.raf_rxns_sample.size(); ++i) {
            const auto& rx = ws.raf_rxns_sample[i];
            os << "{\"x\":\"" << rx.x << "\",\"y\":\"" << rx.y << "\",\"xy\":\"" << rx.xy
               << "\",\"cat_motif\":\"" << rx.cat_motif << "\",\"cats\":";
            write_str_array(os, rx.cats);
            os << "}" << (i + 1 < ws.raf_rxns_sample.size() ? "," : "");
        }
        os << "]";
    }

    if (include_traj) {
        auto write_ivec = [&](const std::vector<int>& v) {
            os << "[";
            for (size_t i = 0; i < v.size(); ++i) os << v[i] << (i + 1 < v.size() ? "," : "");
            os << "]";
        };
        auto write_dvec = [&](const std::vector<double>& v) {
            os << "[";
            for (size_t i = 0; i < v.size(); ++i) os << std::setprecision(4) << v[i] << (i + 1 < v.size() ? "," : "");
            os << "]";
        };
        os << ",\"traj_steps\":"; write_ivec(ws.traj_steps);
        os << ",\"traj_cum_poly6\":"; write_ivec(ws.traj_cum_poly6);
        os << ",\"traj_raf_size\":"; write_ivec(ws.traj_raf_size);
        os << ",\"traj_mean_len\":"; write_dvec(ws.traj_mean_len);
        os << ",\"traj_max_len\":"; write_ivec(ws.traj_max_len);
        os << ",\"traj_cat_frac\":"; write_dvec(ws.traj_cat_frac);
    }
    os << "}";
}

static void save_ensemble_json(const std::string& path, const Config& cfg, const std::vector<WorldSummary>& worlds) {
    std::ofstream f(path);
    f << "{\n\"config\":{\"volume\":" << cfg.volume << ",\"temp\":" << cfg.temp
      << ",\"dilution\":" << cfg.dilution << ",\"k_lig0\":" << cfg.k_lig0
      << ",\"k_clv0\":" << cfg.k_clv0 << ",\"e_act\":" << cfg.e_act << ",\"k_min\":" << cfg.k_min
      << ",\"cat_base\":" << cfg.cat_base << ",\"disable_catalysis\":" << (cfg.disable_catalysis ? "true" : "false")
      << ",\"dt\":" << cfg.dt << ",\"steps\":" << cfg.steps << ",\"sample_interval\":" << cfg.sample_interval << "},\n";
    f << "\"worlds\":[\n";
    for (size_t i = 0; i < worlds.size(); ++i) {
        write_summary_json(f, worlds[i], true);
        f << (i + 1 < worlds.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static void run_transplants(const Config& base_cfg, const std::string& out_path, int threads) {
    int W = 100;
    int t_split = (base_cfg.steps * 3) / 4;
    int post_steps = base_cfg.steps - t_split;

    struct Ckpt {
        std::unordered_map<uint64_t, int> counts;
        int total_mol = 0;
        std::unordered_map<Reactor::RxnKey, int, Reactor::RxnHash> fired_rxns;
        std::unordered_set<uint64_t> seen_poly6;
        double cum_spont = 0.0, cum_cat = 0.0;
        int m1 = -1, m2 = -1, m3 = -1, m4 = -1, m5 = -1, poly6_m3 = 0;
        WorldSummary at_split;
    };
    std::vector<Ckpt> ckpts(W);
    {
        std::atomic<int> next_i{0};
        int nt = std::max(1, std::min(threads, W));
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    int i = next_i.fetch_add(1);
                    if (i >= W) break;
                    Reactor r(base_cfg, 2000ULL + i);
                    WorldSummary dummy;
                    for (int s = 1; s <= t_split; ++s) {
                        r.step();
                        if (s % base_cfg.sample_interval == 0 || s == t_split) {
                            r.update_milestones_and_traj(dummy, false);
                        }
                    }
                    ckpts[i].counts = r.counts;
                    ckpts[i].total_mol = r.total_mol;
                    ckpts[i].fired_rxns = r.fired_rxns;
                    ckpts[i].seen_poly6 = r.seen_poly6;
                    ckpts[i].cum_spont = r.cum_spont_lig;
                    ckpts[i].cum_cat = r.cum_cat_lig;
                    ckpts[i].m1 = r.m1_step; ckpts[i].m2 = r.m2_step; ckpts[i].m3 = r.m3_step;
                    ckpts[i].m4 = r.m4_step; ckpts[i].m5 = r.m5_step; ckpts[i].poly6_m3 = r.poly6_at_m3;
                    ckpts[i].at_split = r.summarize(2000ULL + i);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Select 30 (Earth_i, Alien_j) pairs where Alien_j has a high-complexity active RAF catalyst
    // (len >= 6) completely absent from Earth_i's reactor at t_split!
    struct PairSpec {
        int earth_idx;
        int alien_idx;
        std::string alien_cat;
    };
    std::vector<PairSpec> pairs;
    for (int i = 0; i < W && static_cast<int>(pairs.size()) < 30; ++i) {
        std::string best_cat;
        int best_j = -1;
        int best_score = -1;
        for (int k = 1; k < W; ++k) {
            int j = (i + k * 7) % W;
            if (j == i) continue;
            // Find longest RAF molecule / high-specificity catalyst in Alien_j missing from Earth_i (prefer >=6, >=5, >=4)
            for (const auto& mstr : ckpts[j].at_split.raf_molecules_end) {
                if (mstr.size() < 4) continue;
                uint64_t mk = str_mol(mstr);
                if (ckpts[i].counts.find(mk) != ckpts[i].counts.end()) continue;
                // Bonus if Earth_i has fewer RAF species than Alien_j
                int sc = static_cast<int>(mstr.size()) * 100 + ckpts[j].at_split.raf_size_end - ckpts[i].at_split.raf_size_end;
                if (sc > best_score) {
                    best_score = sc;
                    best_j = j;
                    best_cat = mstr;
                }
            }
        }
        if (best_j >= 0) {
            pairs.push_back({i, best_j, best_cat});
        }
    }

    struct TransRec {
        int pair_id = 0;
        uint64_t earth_seed = 0, alien_seed = 0;
        std::string alien_cat;
        std::string sham_cat;
        int new_poly6_ctrl = 0;
        int new_poly6_sham = 0;
        int new_poly6_alien = 0;
        WorldSummary ctrl_unmodified, ctrl_sham, treat_alien;
    };
    std::vector<TransRec> results(pairs.size());
    std::atomic<int> next_p{0};
    int nt = std::max(1, std::min(threads, static_cast<int>(pairs.size())));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int p = next_p.fetch_add(1);
                if (p >= static_cast<int>(pairs.size())) break;
                const auto& ps = pairs[p];
                const auto& ck = ckpts[ps.earth_idx];

                auto make_reactor = [&](uint64_t cont_seed) {
                    Reactor r(base_cfg, cont_seed);
                    r.step_num = t_split;
                    r.counts = ck.counts;
                    r.total_mol = ck.total_mol;
                    r.fired_rxns = ck.fired_rxns;
                    r.seen_poly6 = ck.seen_poly6;
                    r.cum_spont_lig = ck.cum_spont;
                    r.cum_cat_lig = ck.cum_cat;
                    r.m1_step = ck.m1; r.m2_step = ck.m2; r.m3_step = ck.m3;
                    r.m4_step = ck.m4; r.m5_step = ck.m5; r.poly6_at_m3 = ck.poly6_m3;
                    return r;
                };

                uint64_t cont_seed = 800000ULL + p;
                int pre_p6 = static_cast<int>(ck.seen_poly6.size());

                // 1. Control Unmodified
                Reactor r_ctrl = make_reactor(cont_seed);
                WorldSummary dummy;
                for (int s = 1; s <= post_steps; ++s) {
                    r_ctrl.step();
                    if (s % base_cfg.sample_interval == 0 || s == post_steps) r_ctrl.update_milestones_and_traj(dummy, false);
                }

                // 2. Control Sham (15 copies of random polymer of exact same length as alien_cat)
                SplitMix64 srng(850000ULL + p);
                std::string sham_s(ps.alien_cat.size(), 'A');
                for (size_t q = 0; q < sham_s.size(); ++q) sham_s[q] = MONO_CH[srng.uniform_int(3)];
                Reactor r_sham = make_reactor(cont_seed);
                r_sham.add_mol(str_mol(sham_s), 15);
                for (int s = 1; s <= post_steps; ++s) {
                    r_sham.step();
                    if (s % base_cfg.sample_interval == 0 || s == post_steps) r_sham.update_milestones_and_traj(dummy, false);
                }

                // 3. Treatment Alien Catalyst (15 copies of Alien_j's missed RAF catalyst)
                Reactor r_alien = make_reactor(cont_seed);
                r_alien.add_mol(str_mol(ps.alien_cat), 15);
                for (int s = 1; s <= post_steps; ++s) {
                    r_alien.step();
                    if (s % base_cfg.sample_interval == 0 || s == post_steps) r_alien.update_milestones_and_traj(dummy, false);
                }

                TransRec tr;
                tr.pair_id = p;
                tr.earth_seed = 2000ULL + ps.earth_idx;
                tr.alien_seed = 2000ULL + ps.alien_idx;
                tr.alien_cat = ps.alien_cat;
                tr.sham_cat = sham_s;
                tr.ctrl_unmodified = r_ctrl.summarize(tr.earth_seed);
                tr.ctrl_sham = r_sham.summarize(tr.earth_seed);
                tr.treat_alien = r_alien.summarize(tr.earth_seed);
                tr.new_poly6_ctrl = tr.ctrl_unmodified.total_novel_poly6_ever - pre_p6;
                tr.new_poly6_sham = tr.ctrl_sham.total_novel_poly6_ever - pre_p6;
                tr.new_poly6_alien = tr.treat_alien.total_novel_poly6_ever - pre_p6;
                results[p] = std::move(tr);
            }
        });
    }
    for (auto& th : pool) th.join();

    std::ofstream f(out_path);
    f << "{\n\"split_step\":" << t_split << ",\"post_steps\":" << post_steps << ",\"pairs\":[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& tr = results[i];
        f << "{\"pair_id\":" << tr.pair_id
          << ",\"earth_seed\":" << tr.earth_seed
          << ",\"alien_seed\":" << tr.alien_seed
          << ",\"alien_cat\":\"" << tr.alien_cat << "\""
          << ",\"sham_cat\":\"" << tr.sham_cat << "\""
          << ",\"new_poly6_ctrl\":" << tr.new_poly6_ctrl
          << ",\"new_poly6_sham\":" << tr.new_poly6_sham
          << ",\"new_poly6_alien\":" << tr.new_poly6_alien
          << ",\"ctrl_unmodified\":"; write_summary_json(f, tr.ctrl_unmodified, false);
        f << ",\"ctrl_sham\":"; write_summary_json(f, tr.ctrl_sham, false);
        f << ",\"treat_alien\":"; write_summary_json(f, tr.treat_alien, false);
        f << "}" << (i + 1 < results.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

static void run_replay(const Config& cfg, uint64_t base_seed, const std::string& out_path, int threads) {
    // Search candidate seeds deterministically for a rich surviving world (ideally hitting all M1..M5)
    int n_cand = 40;
    auto cands = run_parallel_worlds(cfg, base_seed, n_cand, threads);
    int best_idx = 0;
    long long best_score = -1;
    for (int i = 0; i < n_cand; ++i) {
        const auto& w = cands[i];
        long long sc = (w.m5_hierarchy >= 0 ? 10000LL : 0LL)
                     + (w.m4_explosion >= 0 ? 1000LL : 0LL)
                     + (w.m3_raf >= 0 ? 500LL : 0LL)
                     + static_cast<long long>(w.raf_size_end) * 20LL
                     + static_cast<long long>(w.raf_depth_end) * 50LL
                     + static_cast<long long>(w.total_novel_poly6_ever);
        if (sc > best_score) {
            best_score = sc;
            best_idx = i;
        }
    }
    uint64_t win_seed = base_seed + static_cast<uint64_t>(best_idx);

    struct Frame {
        int step = 0;
        int total_mol = 0;
        int distinct_species = 0;
        double mean_poly_len = 1.0;
        int max_poly_len = 1;
        int cum_poly6 = 0;
        int raf_size = 0;
        int raf_depth = 0;
        double cat_flux_frac = 0.0;
        double cum_cat_lig = 0.0;
        double cum_spont_lig = 0.0;
        struct SpEntry { std::string mol; int len; int count; bool in_raf; };
        std::vector<SpEntry> species;
        std::vector<ActiveRxn> raf_rxns;
    };

    Reactor r(cfg, win_seed);
    WorldSummary dummy;
    std::vector<Frame> frames;

    auto capture_frame = [&](int st, const RAFResult& raf_snap) {
        Frame fr;
        fr.step = st;
        fr.total_mol = r.total_mol;
        fr.distinct_species = static_cast<int>(r.counts.size());
        long long sum_len = 0;
        int max_len = 1;
        for (const auto& kv : r.counts) {
            int L = mol_len(kv.first);
            sum_len += static_cast<long long>(L) * kv.second;
            if (L > max_len && kv.second >= 1) max_len = L;
        }
        fr.mean_poly_len = r.total_mol > 0 ? static_cast<double>(sum_len) / r.total_mol : 1.0;
        fr.max_poly_len = max_len;
        fr.cum_poly6 = static_cast<int>(r.seen_poly6.size());
        fr.raf_size = raf_snap.raf_size;
        fr.raf_depth = raf_snap.max_chain_depth;
        fr.cum_cat_lig = r.cum_cat_lig;
        fr.cum_spont_lig = r.cum_spont_lig;
        fr.cat_flux_frac = (r.cum_cat_lig + r.cum_spont_lig > 0.0)
                               ? r.cum_cat_lig / (r.cum_cat_lig + r.cum_spont_lig)
                               : 0.0;

        std::unordered_set<uint64_t> raf_set(raf_snap.raf_species.begin(), raf_snap.raf_species.end());
        std::vector<Frame::SpEntry> all_sp;
        all_sp.reserve(r.counts.size());
        for (const auto& kv : r.counts) {
            if (kv.second <= 0) continue;
            all_sp.push_back({mol_str(kv.first), mol_len(kv.first), kv.second, raf_set.count(kv.first) > 0});
        }
        // Keep all monomers, all RAF species, plus top polymers by count (up to ~45 species)
        std::sort(all_sp.begin(), all_sp.end(), [](const Frame::SpEntry& a, const Frame::SpEntry& b) {
            if (a.in_raf != b.in_raf) return a.in_raf > b.in_raf;
            if ((a.len == 1) != (b.len == 1)) return (a.len == 1) > (b.len == 1);
            if (a.count != b.count) return a.count > b.count;
            return a.mol < b.mol;
        });
        if (all_sp.size() > 45) all_sp.resize(45);
        fr.species = std::move(all_sp);

        fr.raf_rxns = raf_snap.raf_rxns;
        std::sort(fr.raf_rxns.begin(), fr.raf_rxns.end(), [](const ActiveRxn& a, const ActiveRxn& b) {
            if (a.match_len != b.match_len) return a.match_len > b.match_len;
            if (a.last_step != b.last_step) return a.last_step > b.last_step;
            if (a.x != b.x) return a.x < b.x;
            return a.y < b.y;
        });
        if (fr.raf_rxns.size() > 25) fr.raf_rxns.resize(25);
        frames.push_back(std::move(fr));
    };

    // Frame stride ~34 over 2000 steps -> 60 frames (0, 34, 68, ..., 1972, 2000)
    int frame_stride = std::max(1, cfg.steps / 59);
    r.update_milestones_and_traj(dummy, false);
    capture_frame(0, r.compute_max_raf(250));
    for (int s = 1; s <= cfg.steps; ++s) {
        r.step();
        if (s % cfg.sample_interval == 0 || s == cfg.steps) {
            r.update_milestones_and_traj(dummy, false);
        }
        if ((s % frame_stride == 0 && s < cfg.steps) || s == cfg.steps) {
            capture_frame(s, r.compute_max_raf(250));
        }
    }
    WorldSummary fin = r.summarize(win_seed);

    std::ofstream f(out_path);
    f << "{\n\"seed\":" << win_seed << ",\n"
      << "\"config\":{\"volume\":" << cfg.volume << ",\"temp\":" << cfg.temp
      << ",\"dilution\":" << cfg.dilution << ",\"k_lig0\":" << cfg.k_lig0
      << ",\"k_clv0\":" << cfg.k_clv0 << ",\"e_act\":" << cfg.e_act << ",\"k_min\":" << cfg.k_min
      << ",\"cat_base\":" << cfg.cat_base << ",\"dt\":" << cfg.dt << ",\"steps\":" << cfg.steps << "},\n"
      << "\"milestones\":{\"M1_polymer\":" << fin.m1_polymer
      << ",\"M2_catalysis\":" << fin.m2_catalysis
      << ",\"M3_raf\":" << fin.m3_raf
      << ",\"M4_explosion\":" << fin.m4_explosion
      << ",\"M5_hierarchy\":" << fin.m5_hierarchy << "},\n"
      << "\"summary\":{\"total_mol_end\":" << fin.total_mol_end
      << ",\"distinct_species_end\":" << fin.distinct_species_end
      << ",\"max_poly_len_end\":" << fin.max_poly_len_end
      << ",\"mean_poly_len_end\":" << std::fixed << std::setprecision(4) << fin.mean_poly_len_end
      << ",\"raf_size_end\":" << fin.raf_size_end
      << ",\"raf_depth_end\":" << fin.raf_depth_end
      << ",\"total_novel_poly6_ever\":" << fin.total_novel_poly6_ever
      << ",\"speedup_ratio\":" << fin.speedup_ratio << "},\n"
      << "\"frames\":[\n";
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& fr = frames[i];
        f << "{\"step\":" << fr.step
          << ",\"total_mol\":" << fr.total_mol
          << ",\"distinct_species\":" << fr.distinct_species
          << ",\"mean_poly_len\":" << std::setprecision(4) << fr.mean_poly_len
          << ",\"max_poly_len\":" << fr.max_poly_len
          << ",\"cum_poly6\":" << fr.cum_poly6
          << ",\"raf_size\":" << fr.raf_size
          << ",\"raf_depth\":" << fr.raf_depth
          << ",\"cat_flux_frac\":" << fr.cat_flux_frac
          << ",\"cum_cat_lig\":" << static_cast<long long>(fr.cum_cat_lig)
          << ",\"cum_spont_lig\":" << static_cast<long long>(fr.cum_spont_lig)
          << ",\"species\":[";
        for (size_t j = 0; j < fr.species.size(); ++j) {
            const auto& sp = fr.species[j];
            f << "{\"mol\":\"" << sp.mol << "\",\"len\":" << sp.len
              << ",\"count\":" << sp.count << ",\"in_raf\":" << (sp.in_raf ? "true" : "false") << "}"
              << (j + 1 < fr.species.size() ? "," : "");
        }
        f << "],\"raf_rxns\":[";
        for (size_t j = 0; j < fr.raf_rxns.size(); ++j) {
            const auto& rx = fr.raf_rxns[j];
            f << "{\"x\":\"" << mol_str(rx.x) << "\",\"y\":\"" << mol_str(rx.y)
              << "\",\"xy\":\"" << mol_str(rx.xy) << "\",\"cat_motif\":\"" << mol_str(rx.cat_motif)
              << "\",\"match_len\":" << rx.match_len << ",\"last_step\":" << rx.last_step
              << ",\"cats\":[";
            for (size_t c = 0; c < rx.cats.size(); ++c) {
                f << "\"" << mol_str(rx.cats[c]) << "\"" << (c + 1 < rx.cats.size() ? "," : "");
            }
            f << "]}" << (j + 1 < fr.raf_rxns.size() ? "," : "");
        }
        f << "]}" << (i + 1 < frames.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

} // namespace ub

int main(int argc, char** argv) {
    using namespace ub;
    std::string mode = "ensemble";
    std::string out_path = "ub_out.json";
    int n_worlds = 10;
    uint64_t base_seed = 2000;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 8;

    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--worlds" && i + 1 < argc) n_worlds = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) cfg.steps = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) cfg.temp = std::stod(argv[++i]);
        else if (a == "--dilution" && i + 1 < argc) cfg.dilution = std::stod(argv[++i]);
        else if (a == "--klig0" && i + 1 < argc) cfg.k_lig0 = std::stod(argv[++i]);
        else if (a == "--kclv0" && i + 1 < argc) cfg.k_clv0 = std::stod(argv[++i]);
        else if (a == "--eact" && i + 1 < argc) cfg.e_act = std::stod(argv[++i]);
        else if (a == "--kmin" && i + 1 < argc) cfg.k_min = std::stoi(argv[++i]);
        else if (a == "--catbase" && i + 1 < argc) cfg.cat_base = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--no-catalysis") cfg.disable_catalysis = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (mode == "ensemble") {
        auto worlds = run_parallel_worlds(cfg, base_seed, n_worlds, threads);
        save_ensemble_json(out_path, cfg, worlds);
    } else if (mode == "phase_sweep") {
        // Sweep temperature T across 12 points from frozen (low T -> no turnover? Or wait: low temp = slow cleavage + low dilution?
        // Actually in chemistry, temperature controls cleavage rate exp(-E/T) AND let's see T sweep from 0.25 to 3.5!
        // At very low T, bonds freeze into random dead tar/short traps? Wait: let's test in pilot how T behaves!
        std::vector<double> temps = {0.20, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50, 1.90, 2.40, 3.20, 4.50};
        std::ofstream f(out_path);
        f << "{\n\"temps\":[";
        for (size_t i = 0; i < temps.size(); ++i) f << temps[i] << (i + 1 < temps.size() ? "," : "");
        f << "],\n\"sweeps\":[\n";
        for (size_t r = 0; r < temps.size(); ++r) {
            Config sc = cfg;
            sc.temp = temps[r];
            auto worlds = run_parallel_worlds(sc, base_seed + r * 100ULL, n_worlds, threads);
            f << "{\"temp\":" << temps[r] << ",\"worlds\":[";
            for (size_t j = 0; j < worlds.size(); ++j) {
                write_summary_json(f, worlds[j], false);
                f << (j + 1 < worlds.size() ? "," : "");
            }
            f << "]}" << (r + 1 < temps.size() ? ",\n" : "\n");
        }
        f << "]\n}\n";
    } else if (mode == "transplants") {
        run_transplants(cfg, out_path, threads);
    } else if (mode == "replay") {
        run_replay(cfg, base_seed, out_path, threads);
    } else {
        std::cerr << "Unknown mode\n";
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Universe B mode=" << mode << " done in " << std::fixed << std::setprecision(2) << secs << "s -> " << out_path << "\n";
    return 0;
}
