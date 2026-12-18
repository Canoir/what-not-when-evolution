#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Universe A: Minimal 22-Instruction Turing-Complete Digital Evolution Simulator
// Zero hardcoded inventions: ancestor is a pure 50-instruction self-replicator
// with ZERO logic (NAND), arithmetic (ADD/SUB/SHIFT), or I/O instructions.

namespace ua {

enum Op : uint8_t {
    NOP_A = 0,
    NOP_B = 1,
    NOP_C = 2,
    IF_N_EQU = 3,
    IF_LESS = 4,
    POP = 5,
    PUSH = 6,
    SWAP_STK = 7,
    SWAP = 8,
    SHIFT_R = 9,
    SHIFT_L = 10,
    INC = 11,
    DEC = 12,
    ADD = 13,
    SUB = 14,
    NAND = 15,
    IO = 16,
    H_ALLOC = 17,
    H_DIVIDE = 18,
    H_COPY = 19,
    H_SEARCH = 20,
    MOV_HEAD = 21,
    NUM_OPS = 22
};

static const char OP_CHARS[NUM_OPS + 1] = "abc<>pqxswrl+-~oiAdCSm";

constexpr int NUM_TASKS = 18;
static const char* TASK_NAMES[NUM_TASKS] = {
    "NOT", "NAND",
    "AND", "ORN", "OR", "ANDN",
    "NOR", "XOR", "EQU",
    "XOR3", "MAJ3", "MUX3", "AND3", "OR3",
    "SUM2", "DIFF2", "DBL_XOR", "AVG_APPROX"
};
static const int TASK_TIERS[NUM_TASKS] = {
    1, 1,
    2, 2, 2, 2,
    3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4
};
static const uint32_t TASK_MULTS[NUM_TASKS] = {
    2, 2,
    4, 4, 4, 4,
    8, 16, 16,
    32, 32, 32, 32, 32, 16, 16, 16, 16
};

constexpr int MIN_LEN = 15;
constexpr int MAX_LEN = 120;
constexpr int MAX_STACK = 16;
constexpr int MIN_COPY = 12;
constexpr int MIN_CYCLES = 20;
constexpr uint32_t MAX_MERIT = (1u << 20);

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline uint32_t next32() { return static_cast<uint32_t>(next64() >> 32); }
    inline double next_double() {
        return (next64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline uint32_t uniform_int(uint32_t n) {
        return static_cast<uint32_t>((next64() >> 32) * uint64_t(n) >> 32);
    }
};

struct Organism {
    bool alive = false;
    std::vector<uint8_t> genome;      // base genome
    std::vector<uint8_t> tape;        // runtime tape (expanded after H_ALLOC)
    int base_len = 0;
    std::array<uint32_t, 3> reg{0, 0, 0};
    std::array<int, 4> head{0, 0, 0, 0}; // 0:IP, 1:RH, 2:WH, 3:FH
    std::array<std::vector<uint32_t>, 2> stacks;
    int active_stk = 0;

    bool allocated = false;
    int copied_count = 0;
    int cycles_since_birth = 0;
    int age = 0;

    std::array<uint32_t, 3> inputs{0, 0, 0};
    int io_count = 0;
    uint32_t tasks_mask = 0;
    uint32_t last_tasks_mask = 0;
    uint32_t merit = 50;
    uint32_t last_gestation_cycles = 0;
    uint32_t offsprings_produced = 0;
    uint32_t lineage_id = 0;
};

struct Config {
    int grid_w = 30;
    int grid_h = 30;
    int updates = 120000;
    double copy_mut_rate = 0.008;
    double indel_rate = 0.05;
    bool ablation_no_stepping = false;
    int sample_interval = 800;
    int stable_threshold = 8;
};

struct FenwickTree {
    int n = 0;
    uint64_t cached_total = 0;
    std::vector<uint64_t> tree;
    std::vector<uint32_t> vals;
    void init(int size) {
        n = size;
        cached_total = 0;
        tree.assign(n + 1, 0);
        vals.assign(n, 0);
    }
    void set(int idx, uint32_t val) {
        int64_t delta = int64_t(val) - int64_t(vals[idx]);
        vals[idx] = val;
        cached_total = static_cast<uint64_t>(int64_t(cached_total) + delta);
        for (int i = idx + 1; i <= n; i += i & -i) {
            tree[i] = static_cast<uint64_t>(int64_t(tree[i]) + delta);
        }
    }
    inline uint64_t total() const {
        return cached_total;
    }
    int sample(uint64_t target) const {
        int idx = 0;
        uint64_t bit = 1;
        while ((bit << 1) <= static_cast<uint64_t>(n)) bit <<= 1;
        for (; bit > 0; bit >>= 1) {
            int next = idx + static_cast<int>(bit);
            if (next <= n && tree[next] <= target) {
                target -= tree[next];
                idx = next;
            }
        }
        return std::min(idx, n - 1);
    }
};

static std::vector<uint8_t> make_ancestor() {
    // 14-instruction loop + 33 NOP_C + H_DIVIDE + [NOP_B, NOP_A] = 50
    // Contains ZERO NAND, ADD, SUB, SHIFT, IO, POP, PUSH, SWAP.
    std::vector<uint8_t> g(50, NOP_C);
    g[0] = H_ALLOC;
    g[1] = H_SEARCH;
    g[2] = NOP_A;
    g[3] = NOP_C;      // complement: [NOP_B, NOP_A] at 48,49
    g[4] = MOV_HEAD;
    g[5] = NOP_C;      // WH = FH (= 50)
    g[6] = H_SEARCH;   // no trailing NOP -> FH = 7, CX = 0
    g[7] = H_COPY;
    g[8] = INC;
    g[9] = NOP_C;      // CX++
    g[10] = IF_N_EQU;
    g[11] = NOP_C;     // if CX != AX (50), execute 12; else skip 12
    g[12] = MOV_HEAD;
    g[13] = NOP_A;     // head modifier = IP (0), jumps IP to FH (= 7)
    // 14..46 are NOP_C (33 executable open slots!)
    g[47] = H_DIVIDE;
    g[48] = NOP_B;
    g[49] = NOP_A;
    return g;
}

static std::string genome_to_str(const std::vector<uint8_t>& g) {
    std::string s;
    s.reserve(g.size());
    for (uint8_t op : g) {
        s.push_back(op < NUM_OPS ? OP_CHARS[op] : '?');
    }
    return s;
}

static std::vector<uint8_t> str_to_genome(const std::string& s) {
    std::vector<uint8_t> g;
    g.reserve(s.size());
    for (char c : s) {
        uint8_t found = NOP_C;
        for (int i = 0; i < NUM_OPS; ++i) {
            if (OP_CHARS[i] == c) {
                found = static_cast<uint8_t>(i);
                break;
            }
        }
        g.push_back(found);
    }
    return g;
}

struct WorldSummary {
    uint64_t seed = 0;
    bool extinct = false;
    int alive_end = 0;
    std::array<int, NUM_TASKS> first_discovery_update{};
    std::array<int, NUM_TASKS> end_task_counts{};
    double mean_merit_end = 0.0;
    uint32_t max_merit_end = 0;
    int distinct_tasks_end = 0;
    int tier3plus_count_end = 0;
    int tier4_count_end = 0;
    std::string champion_genome;
    uint32_t champion_tasks_mask = 0;
    uint32_t champion_merit = 0;
    uint32_t champion_gestation = 0;
    int champion_count = 0;
    std::vector<int> traj_updates;
    std::vector<int> traj_cum_discoveries;
    std::vector<int> traj_active_tasks;
    std::vector<double> traj_mean_merit;
    std::vector<int> traj_max_tier;
};

class World {
public:
    Config cfg;
    SplitMix64 rng;
    std::vector<Organism> grid;
    FenwickTree fenwick;
    int current_update = 0;
    std::array<int, NUM_TASKS> first_seen{};
    uint32_t ever_discovered_mask = 0;
    uint32_t next_lineage = 1;
    std::vector<uint8_t> tmp_child;

    World(const Config& c, uint64_t seed) : cfg(c), rng(seed) {
        int n = cfg.grid_w * cfg.grid_h;
        grid.resize(n);
        fenwick.init(n);
        first_seen.fill(-1);
        auto anc = make_ancestor();
        int center = (cfg.grid_h / 2) * cfg.grid_w + (cfg.grid_w / 2);
        spawn_organism(center, anc, 0);
    }

    void reset_org_state(Organism& o) {
        o.tape = o.genome;
        o.base_len = static_cast<int>(o.genome.size());
        o.reg = {0, 0, 0};
        o.head = {0, 0, 0, 0};
        o.stacks[0].clear();
        o.stacks[1].clear();
        o.active_stk = 0;
        o.allocated = false;
        o.copied_count = 0;
        o.cycles_since_birth = 0;
        o.inputs = {rng.next32(), rng.next32(), rng.next32()};
        o.io_count = 0;
        o.tasks_mask = 0;
        o.merit = static_cast<uint32_t>(std::max(1, o.base_len));
    }

    void spawn_organism(int cell_idx, const std::vector<uint8_t>& g, uint32_t lin) {
        Organism& o = grid[cell_idx];
        o.alive = true;
        o.genome = g;
        o.age = 0;
        o.last_tasks_mask = 0;
        o.last_gestation_cycles = 0;
        o.offsprings_produced = 0;
        o.lineage_id = lin ? lin : next_lineage++;
        reset_org_state(o);
        fenwick.set(cell_idx, o.merit);
    }

    inline int mod_len(int x, int L) const {
        if (x >= 0 && x < L) return x;
        if (x >= L && x < 2 * L) return x - L;
        int r = x % L;
        return r < 0 ? r + L : r;
    }

    inline bool is_nop(uint8_t op) const { return op <= NOP_C; }

    inline int peek_reg_mod(const Organism& o, int default_reg) const {
        int L = static_cast<int>(o.tape.size());
        uint8_t next_op = o.tape[mod_len(o.head[0] + 1, L)];
        if (next_op <= NOP_C) return static_cast<int>(next_op);
        return default_reg;
    }

    inline int consume_reg_mod(Organism& o, int default_reg) {
        int L = static_cast<int>(o.tape.size());
        int next_idx = mod_len(o.head[0] + 1, L);
        uint8_t next_op = o.tape[next_idx];
        if (next_op <= NOP_C) {
            o.head[0] = mod_len(o.head[0] + 2, L);
            return static_cast<int>(next_op);
        }
        o.head[0] = mod_len(o.head[0] + 1, L);
        return default_reg;
    }

    inline int consume_head_mod(Organism& o, int default_head) {
        return consume_reg_mod(o, default_head);
    }

    uint32_t recompute_merit(const Organism& o) const {
        uint64_t m = static_cast<uint64_t>(std::max(1, o.base_len));
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (o.tasks_mask & (1u << t)) {
                if (cfg.ablation_no_stepping && TASK_TIERS[t] <= 2) continue;
                m *= TASK_MULTS[t];
                if (m >= MAX_MERIT) return MAX_MERIT;
            }
        }
        return static_cast<uint32_t>(std::min<uint64_t>(m, MAX_MERIT));
    }

    void check_io_tasks(Organism& o, uint32_t out, int cell_idx) {
        uint32_t a = o.inputs[0];
        uint32_t b = o.inputs[1];
        uint32_t c = o.inputs[2];
        // Reject trivial constant or uncomputed echo outputs to prevent (3/4)^32 accidental hits
        if (out == 0u || out == 0xFFFFFFFFu || out == a || out == b || out == c) return;
        uint32_t old_mask = o.tasks_mask;

        if (o.io_count >= 1) {
            if (out == ~a) o.tasks_mask |= (1u << 0); // NOT
        }
        if (o.io_count >= 2) {
            if (out == ~(a & b)) o.tasks_mask |= (1u << 1); // NAND
            if (out == (a & b)) o.tasks_mask |= (1u << 2);  // AND
            if (out == (a | ~b) || out == (b | ~a)) o.tasks_mask |= (1u << 3); // ORN
            if (out == (a | b)) o.tasks_mask |= (1u << 4);  // OR
            if (out == (a & ~b) || out == (b & ~a)) o.tasks_mask |= (1u << 5); // ANDN
            if (out == ~(a | b)) o.tasks_mask |= (1u << 6); // NOR
            if (out == (a ^ b)) o.tasks_mask |= (1u << 7);  // XOR
            if (out == ~(a ^ b)) o.tasks_mask |= (1u << 8); // EQU
            if (out == (a + b)) o.tasks_mask |= (1u << 14); // SUM2
            if (out == (a - b) || out == (b - a)) o.tasks_mask |= (1u << 15); // DIFF2
            if (out == ((a << 1) ^ b) || out == ((b << 1) ^ a)) o.tasks_mask |= (1u << 16); // DBL_XOR
            if (out == ((a >> 1) + (b >> 1))) o.tasks_mask |= (1u << 17); // AVG_APPROX
        }
        if (o.io_count >= 3) {
            // Prevent 2-input operations (e.g. a&b or a|b) from getting free 3-input credit by coincidence
            bool is_2in_proj = (out == (a & b) || out == (b & c) || out == (a & c) ||
                                out == (a | b) || out == (b | c) || out == (a | c) ||
                                out == (a ^ b) || out == (b ^ c) || out == (a ^ c));
            if (!is_2in_proj) {
                if (out == (a ^ b ^ c)) o.tasks_mask |= (1u << 9); // XOR3
                if (out == ((a & b) | (b & c) | (a & c))) o.tasks_mask |= (1u << 10); // MAJ3
                if (out == ((a & b) | (~a & c)) || out == ((a & c) | (~a & b)) ||
                    out == ((b & a) | (~b & c)) || out == ((b & c) | (~b & a)) ||
                    out == ((c & a) | (~c & b)) || out == ((c & b) | (~c & a))) {
                    o.tasks_mask |= (1u << 11); // MUX3
                }
                if (out == (a & b & c)) o.tasks_mask |= (1u << 12); // AND3
                if (out == (a | b | c)) o.tasks_mask |= (1u << 13); // OR3
            }
        }

        if (o.tasks_mask != old_mask) {
            o.merit = recompute_merit(o);
            fenwick.set(cell_idx, o.merit);
        }
    }

    int pick_neighbor(int cell_idx) {
        int x = cell_idx % cfg.grid_w;
        int y = cell_idx / cfg.grid_w;
        static const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
        static const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
        // Prefer an empty neighbor if one exists, otherwise pick random Moore neighbor
        int empty_choices[8];
        int n_empty = 0;
        int all_choices[8];
        for (int k = 0; k < 8; ++k) {
            int nx = (x + dx[k] + cfg.grid_w) % cfg.grid_w;
            int ny = (y + dy[k] + cfg.grid_h) % cfg.grid_h;
            int idx = ny * cfg.grid_w + nx;
            all_choices[k] = idx;
            if (!grid[idx].alive) empty_choices[n_empty++] = idx;
        }
        if (n_empty > 0) return empty_choices[rng.uniform_int(n_empty)];
        // Among occupied neighbors, bias slightly toward replacing oldest or random: standard Avida picks random or oldest of 8; random is unbiased
        return all_choices[rng.uniform_int(8)];
    }

    void step_organism(int cell_idx) {
        Organism& o = grid[cell_idx];
        if (!o.alive || o.tape.empty()) return;

        int L = static_cast<int>(o.tape.size());
        int ip = mod_len(o.head[0], L);
        o.head[0] = ip;
        uint8_t op = o.tape[ip];
        o.cycles_since_birth++;

        switch (op) {
            case NOP_A:
            case NOP_B:
            case NOP_C: {
                o.head[0] = mod_len(ip + 1, L);
                break;
            }
            case IF_N_EQU: {
                int m = consume_reg_mod(o, 1);
                int comp = (m + 1) % 3;
                if (o.reg[m] == o.reg[comp]) {
                    o.head[0] = mod_len(o.head[0] + 1, L);
                }
                break;
            }
            case IF_LESS: {
                int m = consume_reg_mod(o, 1);
                int comp = (m + 1) % 3;
                if (o.reg[m] >= o.reg[comp]) {
                    o.head[0] = mod_len(o.head[0] + 1, L);
                }
                break;
            }
            case POP: {
                int m = consume_reg_mod(o, 1);
                auto& stk = o.stacks[o.active_stk];
                if (!stk.empty()) {
                    o.reg[m] = stk.back();
                    stk.pop_back();
                } else {
                    o.reg[m] = 0;
                }
                break;
            }
            case PUSH: {
                int m = consume_reg_mod(o, 1);
                auto& stk = o.stacks[o.active_stk];
                if (static_cast<int>(stk.size()) < MAX_STACK) {
                    stk.push_back(o.reg[m]);
                }
                break;
            }
            case SWAP_STK: {
                o.active_stk ^= 1;
                o.head[0] = mod_len(ip + 1, L);
                break;
            }
            case SWAP: {
                int m = consume_reg_mod(o, 1);
                std::swap(o.reg[m], o.reg[(m + 1) % 3]);
                break;
            }
            case SHIFT_R: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] >>= 1;
                break;
            }
            case SHIFT_L: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] <<= 1;
                break;
            }
            case INC: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] += 1;
                break;
            }
            case DEC: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] -= 1;
                break;
            }
            case ADD: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] = o.reg[1] + o.reg[2];
                break;
            }
            case SUB: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] = o.reg[1] - o.reg[2];
                break;
            }
            case NAND: {
                int m = consume_reg_mod(o, 1);
                o.reg[m] = ~(o.reg[1] & o.reg[2]);
                break;
            }
            case IO: {
                int m = consume_reg_mod(o, 1);
                uint32_t out = o.reg[m];
                check_io_tasks(o, out, cell_idx);
                uint32_t fresh = rng.next32();
                o.inputs[2] = o.inputs[1];
                o.inputs[1] = o.inputs[0];
                o.inputs[0] = fresh;
                o.reg[m] = fresh;
                o.io_count++;
                break;
            }
            case H_ALLOC: {
                int m = consume_reg_mod(o, 0); // default AX
                if (!o.allocated) {
                    o.allocated = true;
                    o.copied_count = 0;
                    o.tape.resize(MAX_LEN, NOP_A);
                }
                o.reg[m] = static_cast<uint32_t>(o.base_len);
                break;
            }
            case H_COPY: {
                int rh = mod_len(o.head[1], L);
                int wh = mod_len(o.head[2], L);
                uint8_t val = o.tape[rh];
                if (cfg.copy_mut_rate > 0.0 && rng.next_double() < cfg.copy_mut_rate) {
                    val = static_cast<uint8_t>(rng.uniform_int(NUM_OPS));
                }
                o.tape[wh] = val;
                o.head[1] = mod_len(rh + 1, L);
                o.head[2] = mod_len(wh + 1, L);
                if (o.allocated) o.copied_count++;
                o.head[0] = mod_len(ip + 1, L);
                break;
            }
            case H_SEARCH: {
                std::array<uint8_t, 3> tmpl{};
                int k = 0;
                int scan = mod_len(ip + 1, L);
                while (k < 3 && is_nop(o.tape[scan])) {
                    tmpl[k++] = static_cast<uint8_t>((o.tape[scan] + 1) % 3); // complement
                    scan = mod_len(scan + 1, L);
                }
                o.head[0] = scan;
                if (k == 0) {
                    o.head[3] = scan;
                    o.reg[1] = 0;
                    o.reg[2] = 0;
                } else {
                    bool found = false;
                    for (int dist = 0; dist < L; ++dist) {
                        int pos = mod_len(scan + dist, L);
                        bool ok = true;
                        for (int j = 0; j < k; ++j) {
                            if (o.tape[mod_len(pos + j, L)] != tmpl[j]) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            o.head[3] = mod_len(pos + k, L);
                            o.reg[1] = static_cast<uint32_t>(dist);
                            o.reg[2] = static_cast<uint32_t>(k);
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        o.head[3] = scan;
                        o.reg[1] = 0;
                        o.reg[2] = 0;
                    }
                }
                break;
            }
            case MOV_HEAD: {
                int h = consume_head_mod(o, 0); // default IP
                o.head[h] = o.head[3];
                break;
            }
            case H_DIVIDE: {
                o.head[0] = mod_len(ip + 1, L);
                if (!o.allocated || o.copied_count < MIN_COPY || o.cycles_since_birth < MIN_CYCLES) {
                    break;
                }
                int off_len = std::clamp(o.copied_count, MIN_LEN, MAX_LEN);
                tmp_child.clear();
                tmp_child.reserve(off_len + 1);
                for (int i = 0; i < off_len; ++i) {
                    tmp_child.push_back(o.tape[mod_len(o.base_len + i, L)]);
                }
                if (cfg.copy_mut_rate > 0.0 && cfg.indel_rate > 0.0 && rng.next_double() < cfg.indel_rate) {
                    if (rng.next_double() < 0.5 && static_cast<int>(tmp_child.size()) < MAX_LEN) {
                        int pos = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(tmp_child.size() + 1)));
                        uint8_t ins = static_cast<uint8_t>(rng.uniform_int(NUM_OPS));
                        tmp_child.insert(tmp_child.begin() + pos, ins);
                    } else if (static_cast<int>(tmp_child.size()) > MIN_LEN) {
                        int pos = static_cast<int>(rng.uniform_int(static_cast<uint32_t>(tmp_child.size())));
                        tmp_child.erase(tmp_child.begin() + pos);
                    }
                }
                // Snapshot parent's completed gestation metrics before reset
                o.last_tasks_mask = o.tasks_mask;
                o.last_gestation_cycles = static_cast<uint32_t>(o.cycles_since_birth);
                o.offsprings_produced++;
                uint32_t parent_lin = o.lineage_id;

                int target = pick_neighbor(cell_idx);
                // Reset parent first (in case target == cell_idx, though neighbor != cell_idx)
                reset_org_state(o);
                // Preserve last_tasks_mask on parent for accurate live census!
                fenwick.set(cell_idx, o.merit);

                spawn_organism(target, tmp_child, parent_lin);
                break;
            }
            default:
                o.head[0] = mod_len(ip + 1, L);
                break;
        }
    }

    void run_update() {
        int n_cells = static_cast<int>(grid.size());
        int alive_cnt = 0;
        for (int i = 0; i < n_cells; ++i) {
            if (grid[i].alive) {
                alive_cnt++;
                grid[i].age++;
            }
        }
        if (alive_cnt == 0) {
            current_update++;
            return;
        }
        int total_cycles = 30 * alive_cnt;
        constexpr int SLICE = 8;
        int executed = 0;
        while (executed < total_cycles) {
            uint64_t tot = fenwick.total();
            if (tot == 0) break;
            uint64_t r = rng.next64() % tot;
            int idx = fenwick.sample(r);
            int k = std::min(SLICE, total_cycles - executed);
            for (int s = 0; s < k; ++s) {
                if (!grid[idx].alive) break;
                // Apoptosis on broken non-dividing immortals (> 25 * base_len cycles)
                if (grid[idx].cycles_since_birth > 25 * std::max(20, grid[idx].base_len)) {
                    if (alive_cnt > 1) {
                        grid[idx].alive = false;
                        fenwick.set(idx, 0);
                        alive_cnt--;
                        break;
                    } else {
                        reset_org_state(grid[idx]);
                        fenwick.set(idx, grid[idx].merit);
                    }
                }
                step_organism(idx);
            }
            executed += k;
        }
        current_update++;
        update_discovery_stats();
    }

    void update_discovery_stats() {
        uint32_t pending = (~ever_discovered_mask) & ((1u << NUM_TASKS) - 1u);
        if (pending == 0) return;
        std::array<int, NUM_TASKS> counts{};
        for (const auto& o : grid) {
            if (!o.alive) continue;
            uint32_t active = (o.tasks_mask | o.last_tasks_mask) & pending;
            while (active) {
                int t = __builtin_ctz(active);
                counts[t]++;
                active &= active - 1;
            }
        }
        while (pending) {
            int t = __builtin_ctz(pending);
            pending &= pending - 1;
            if (counts[t] >= cfg.stable_threshold) {
                first_seen[t] = current_update;
                ever_discovered_mask |= (1u << t);
            }
        }
    }

    void record_trajectory_point(WorldSummary& ws) const {
        int n_alive = 0;
        double sum_merit = 0.0;
        std::array<int, NUM_TASKS> counts{};
        int max_tier = 0;
        for (const auto& o : grid) {
            if (!o.alive) continue;
            n_alive++;
            uint32_t combined = o.tasks_mask | o.last_tasks_mask;
            uint64_t eff_merit = static_cast<uint64_t>(std::max(1, o.base_len));
            for (int t = 0; t < NUM_TASKS; ++t) {
                if (combined & (1u << t)) {
                    counts[t]++;
                    if (!(cfg.ablation_no_stepping && TASK_TIERS[t] <= 2)) {
                        eff_merit = std::min<uint64_t>(eff_merit * TASK_MULTS[t], MAX_MERIT);
                    }
                    if (TASK_TIERS[t] > max_tier) max_tier = TASK_TIERS[t];
                }
            }
            sum_merit += static_cast<double>(eff_merit);
        }
        int cum_disc = 0;
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (first_seen[t] >= 0) cum_disc++;
        }
        int active_t = 0;
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (counts[t] >= cfg.stable_threshold) active_t++;
        }
        ws.traj_updates.push_back(current_update);
        ws.traj_cum_discoveries.push_back(cum_disc);
        ws.traj_active_tasks.push_back(active_t);
        ws.traj_mean_merit.push_back(n_alive > 0 ? sum_merit / n_alive : 0.0);
        ws.traj_max_tier.push_back(max_tier);
    }

    WorldSummary summarize(uint64_t seed) const {
        WorldSummary ws;
        ws.seed = seed;
        ws.first_discovery_update = first_seen;
        ws.end_task_counts.fill(0);

        int n_alive = 0;
        double sum_merit = 0.0;
        uint32_t max_m = 0;
        std::unordered_map<std::string, int> geno_counts;
        std::unordered_map<std::string, uint32_t> geno_masks;
        std::unordered_map<std::string, uint32_t> geno_merits;
        std::unordered_map<std::string, uint32_t> geno_gest;

        for (const auto& o : grid) {
            if (!o.alive) continue;
            n_alive++;
            uint32_t combined = o.tasks_mask | o.last_tasks_mask;
            uint64_t eff_merit = static_cast<uint64_t>(std::max(1, o.base_len));
            for (int t = 0; t < NUM_TASKS; ++t) {
                if (combined & (1u << t)) {
                    ws.end_task_counts[t]++;
                    if (!(cfg.ablation_no_stepping && TASK_TIERS[t] <= 2)) {
                        eff_merit = std::min<uint64_t>(eff_merit * TASK_MULTS[t], MAX_MERIT);
                    }
                }
            }
            uint32_t em = static_cast<uint32_t>(eff_merit);
            sum_merit += em;
            if (em > max_m) max_m = em;

            std::string gs = genome_to_str(o.genome);
            geno_counts[gs]++;
            geno_masks[gs] |= combined;
            if (em > geno_merits[gs]) geno_merits[gs] = em;
            if (o.last_gestation_cycles > 0 &&
                (geno_gest[gs] == 0 || o.last_gestation_cycles < geno_gest[gs])) {
                geno_gest[gs] = o.last_gestation_cycles;
            }
        }
        ws.alive_end = n_alive;
        ws.extinct = (n_alive == 0);
        ws.mean_merit_end = n_alive > 0 ? sum_merit / n_alive : 0.0;
        ws.max_merit_end = max_m;

        int distinct = 0, t3p = 0, t4 = 0;
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (ws.end_task_counts[t] >= cfg.stable_threshold) {
                distinct++;
                if (TASK_TIERS[t] >= 3) t3p++;
                if (TASK_TIERS[t] == 4) t4++;
            }
        }
        ws.distinct_tasks_end = distinct;
        ws.tier3plus_count_end = t3p;
        ws.tier4_count_end = t4;

        // Pick dominant champion (highest count among organisms with max merit or top count)
        std::string best_g;
        double best_score = -1.0;
        for (const auto& kv : geno_counts) {
            // Prefer prevalent capable genotype: count >= 3 or highest count*merit
            double sc = static_cast<double>(kv.second) * std::log2(2.0 + geno_merits[kv.first]);
            if (sc > best_score) {
                best_score = sc;
                best_g = kv.first;
            }
        }
        if (!best_g.empty()) {
            ws.champion_genome = best_g;
            ws.champion_count = geno_counts[best_g];
            ws.champion_tasks_mask = geno_masks[best_g];
            ws.champion_merit = geno_merits[best_g];
            ws.champion_gestation = geno_gest[best_g];
        }
        return ws;
    }
};

static std::string escape_json(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else out.push_back(c);
    }
    return out;
}

static void write_summary_json(std::ostream& os, const WorldSummary& ws, bool include_traj = true) {
    os << "{";
    os << "\"seed\":" << ws.seed << ",";
    os << "\"extinct\":" << (ws.extinct ? "true" : "false") << ",";
    os << "\"alive_end\":" << ws.alive_end << ",";
    os << "\"mean_merit_end\":" << std::fixed << std::setprecision(4) << ws.mean_merit_end << ",";
    os << "\"max_merit_end\":" << ws.max_merit_end << ",";
    os << "\"distinct_tasks_end\":" << ws.distinct_tasks_end << ",";
    os << "\"tier3plus_count_end\":" << ws.tier3plus_count_end << ",";
    os << "\"tier4_count_end\":" << ws.tier4_count_end << ",";
    os << "\"champion_genome\":\"" << escape_json(ws.champion_genome) << "\",";
    os << "\"champion_count\":" << ws.champion_count << ",";
    os << "\"champion_tasks_mask\":" << ws.champion_tasks_mask << ",";
    os << "\"champion_merit\":" << ws.champion_merit << ",";
    os << "\"champion_gestation\":" << ws.champion_gestation << ",";

    os << "\"first_discovery_update\":{";
    for (int t = 0; t < NUM_TASKS; ++t) {
        os << "\"" << TASK_NAMES[t] << "\":" << ws.first_discovery_update[t] << (t + 1 < NUM_TASKS ? "," : "");
    }
    os << "},\"end_task_counts\":{";
    for (int t = 0; t < NUM_TASKS; ++t) {
        os << "\"" << TASK_NAMES[t] << "\":" << ws.end_task_counts[t] << (t + 1 < NUM_TASKS ? "," : "");
    }
    os << "}";

    if (include_traj) {
        os << ",\"traj_updates\":[";
        for (size_t i = 0; i < ws.traj_updates.size(); ++i)
            os << ws.traj_updates[i] << (i + 1 < ws.traj_updates.size() ? "," : "");
        os << "],\"traj_cum_discoveries\":[";
        for (size_t i = 0; i < ws.traj_cum_discoveries.size(); ++i)
            os << ws.traj_cum_discoveries[i] << (i + 1 < ws.traj_cum_discoveries.size() ? "," : "");
        os << "],\"traj_active_tasks\":[";
        for (size_t i = 0; i < ws.traj_active_tasks.size(); ++i)
            os << ws.traj_active_tasks[i] << (i + 1 < ws.traj_active_tasks.size() ? "," : "");
        os << "],\"traj_mean_merit\":[";
        for (size_t i = 0; i < ws.traj_mean_merit.size(); ++i)
            os << std::setprecision(2) << ws.traj_mean_merit[i] << (i + 1 < ws.traj_mean_merit.size() ? "," : "");
        os << "],\"traj_max_tier\":[";
        for (size_t i = 0; i < ws.traj_max_tier.size(); ++i)
            os << ws.traj_max_tier[i] << (i + 1 < ws.traj_max_tier.size() ? "," : "");
        os << "]";
    }
    os << "}";
}

static WorldSummary run_single_world(const Config& cfg, uint64_t seed) {
    World w(cfg, seed);
    WorldSummary ws;
    ws.seed = seed;
    w.record_trajectory_point(ws);
    for (int u = 1; u <= cfg.updates; ++u) {
        w.run_update();
        if (u % cfg.sample_interval == 0 || u == cfg.updates) {
            w.record_trajectory_point(ws);
        }
    }
    auto fin = w.summarize(seed);
    fin.traj_updates = std::move(ws.traj_updates);
    fin.traj_cum_discoveries = std::move(ws.traj_cum_discoveries);
    fin.traj_active_tasks = std::move(ws.traj_active_tasks);
    fin.traj_mean_merit = std::move(ws.traj_mean_merit);
    fin.traj_max_tier = std::move(ws.traj_max_tier);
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

static void save_ensemble_json(const std::string& path, const Config& cfg, const std::vector<WorldSummary>& worlds) {
    std::ofstream f(path);
    f << "{\n";
    f << "\"config\":{\"grid_w\":" << cfg.grid_w << ",\"grid_h\":" << cfg.grid_h
      << ",\"updates\":" << cfg.updates << ",\"copy_mut_rate\":" << cfg.copy_mut_rate
      << ",\"indel_rate\":" << cfg.indel_rate
      << ",\"ablation_no_stepping\":" << (cfg.ablation_no_stepping ? "true" : "false")
      << ",\"sample_interval\":" << cfg.sample_interval
      << ",\"stable_threshold\":" << cfg.stable_threshold << "},\n";
    f << "\"task_names\":[";
    for (int t = 0; t < NUM_TASKS; ++t) f << "\"" << TASK_NAMES[t] << "\"" << (t + 1 < NUM_TASKS ? "," : "");
    f << "],\n\"task_tiers\":[";
    for (int t = 0; t < NUM_TASKS; ++t) f << TASK_TIERS[t] << (t + 1 < NUM_TASKS ? "," : "");
    f << "],\n\"worlds\":[\n";
    for (size_t i = 0; i < worlds.size(); ++i) {
        write_summary_json(f, worlds[i], true);
        f << (i + 1 < worlds.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

struct TransplantRecord {
    int pair_id = 0;
    uint64_t earth_seed = 0;
    uint64_t alien_seed = 0;
    int split_update = 0;
    int post_updates = 0;
    uint32_t alien_missed_mask = 0;
    std::string alien_genome;
    WorldSummary ctrl_unmodified;
    WorldSummary ctrl_sham;
    WorldSummary treat_alien;
    int alien_missed_alive_end = 0;
};

static std::vector<uint8_t> make_sham_genome(const std::string& earth_champ, uint64_t rng_seed) {
    auto g = str_to_genome(earth_champ);
    if (g.empty()) g = make_ancestor();
    // Scramble the non-core tail or mutate ~15% of non-essential instructions,
    // preserving length so sham is a fair same-length perturbation control
    SplitMix64 r(rng_seed);
    int n = static_cast<int>(g.size());
    int start = std::min(13, n);
    for (int i = start; i < n - 2; ++i) {
        if (r.next_double() < 0.35) {
            g[i] = static_cast<uint8_t>(r.uniform_int(NUM_OPS));
        }
    }
    return g;
}

static void run_transplants(const Config& base_cfg, const std::string& out_path, int threads) {
    // 1. Run 100 standard worlds to t_split = 75% of updates, save checkpoints + full run comparisons
    int W = 100;
    int t_split = (base_cfg.updates * 3) / 4;
    int post_updates = base_cfg.updates - t_split;

    struct CheckpointData {
        WorldSummary at_split;
        std::vector<std::pair<std::vector<uint8_t>, uint32_t>> cells; // genome, lineage
        std::vector<bool> alive;
        std::array<int, NUM_TASKS> first_seen;
    };

    std::vector<CheckpointData> ckpts(W);
    {
        std::atomic<int> next_i{0};
        int nt = std::max(1, std::min(threads, W));
        std::vector<std::thread> pool;
        for (int t = 0; t < nt; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    int i = next_i.fetch_add(1);
                    if (i >= W) break;
                    World w(base_cfg, 1000ULL + i);
                    for (int u = 1; u <= t_split; ++u) w.run_update();
                    ckpts[i].at_split = w.summarize(1000ULL + i);
                    ckpts[i].first_seen = w.first_seen;
                    ckpts[i].cells.resize(w.grid.size());
                    ckpts[i].alive.resize(w.grid.size());
                    for (size_t c = 0; c < w.grid.size(); ++c) {
                        ckpts[i].alive[c] = w.grid[c].alive;
                        if (w.grid[c].alive) {
                            ckpts[i].cells[c] = {w.grid[c].genome, w.grid[c].lineage_id};
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Select 30 distinct (Earth_i, Alien_j) pairs where Alien_j's champion has >= 1 Tier-3/4 task
    // completely absent from Earth_i at t_split (or strictly higher merit + missed task).
    struct PairSpec {
        int earth_idx;
        int alien_idx;
        uint32_t missed_mask;
    };
    std::vector<PairSpec> pairs;
    for (int i = 0; i < W && static_cast<int>(pairs.size()) < 30; ++i) {
        uint32_t earth_mask = 0;
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (ckpts[i].at_split.end_task_counts[t] > 0) earth_mask |= (1u << t);
        }
        int best_j = -1;
        uint32_t best_missed = 0;
        int best_score = 0;
        for (int k = 1; k < W; ++k) {
            int j = (i + k * 7) % W;
            if (j == i) continue;
            uint32_t am = ckpts[j].at_split.champion_tasks_mask;
            uint32_t missed = am & (~earth_mask);
            // Require at least 1 Tier 3 or Tier 4 missed task (bits 6..17)
            uint32_t missed_high = missed & (~0x3Fu);
            if (missed_high != 0) {
                int sc = __builtin_popcount(missed_high) * 10 + __builtin_popcount(missed);
                if (sc > best_score) {
                    best_score = sc;
                    best_j = j;
                    best_missed = missed;
                }
            }
        }
        if (best_j >= 0) {
            pairs.push_back({i, best_j, best_missed});
        }
    }

    std::vector<TransplantRecord> results(pairs.size());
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

                auto build_world_from_ckpt = [&](uint64_t cont_seed) {
                    World w(base_cfg, cont_seed);
                    w.first_seen = ck.first_seen;
                    w.current_update = t_split;
                    for (size_t c = 0; c < w.grid.size(); ++c) {
                        if (ck.alive[c]) {
                            w.spawn_organism(static_cast<int>(c), ck.cells[c].first, ck.cells[c].second);
                        } else {
                            w.grid[c].alive = false;
                            w.fenwick.set(static_cast<int>(c), 0);
                        }
                    }
                    return w;
                };

                uint64_t cont_seed = 900000ULL + p;
                // Choose 5 distinct cells deterministically
                SplitMix64 cell_rng(770000ULL + p);
                std::vector<int> inject_cells;
                int n_cells = base_cfg.grid_w * base_cfg.grid_h;
                while (static_cast<int>(inject_cells.size()) < 5) {
                    int c = static_cast<int>(cell_rng.uniform_int(n_cells));
                    if (std::find(inject_cells.begin(), inject_cells.end(), c) == inject_cells.end()) {
                        inject_cells.push_back(c);
                    }
                }

                // 1. Control_Unmodified
                World w_ctrl = build_world_from_ckpt(cont_seed);
                for (int u = 0; u < post_updates; ++u) w_ctrl.run_update();

                // 2. Control_Sham
                World w_sham = build_world_from_ckpt(cont_seed);
                auto sham_g = make_sham_genome(ck.at_split.champion_genome, 880000ULL + p);
                for (int c : inject_cells) w_sham.spawn_organism(c, sham_g, 999001);
                for (int u = 0; u < post_updates; ++u) w_sham.run_update();

                // 3. Treatment_AlienTransplant
                World w_treat = build_world_from_ckpt(cont_seed);
                auto alien_g = str_to_genome(ckpts[ps.alien_idx].at_split.champion_genome);
                for (int c : inject_cells) w_treat.spawn_organism(c, alien_g, 999002);
                for (int u = 0; u < post_updates; ++u) w_treat.run_update();

                TransplantRecord rec;
                rec.pair_id = p;
                rec.earth_seed = 1000ULL + ps.earth_idx;
                rec.alien_seed = 1000ULL + ps.alien_idx;
                rec.split_update = t_split;
                rec.post_updates = post_updates;
                rec.alien_missed_mask = ps.missed_mask;
                rec.alien_genome = ckpts[ps.alien_idx].at_split.champion_genome;
                rec.ctrl_unmodified = w_ctrl.summarize(rec.earth_seed);
                rec.ctrl_sham = w_sham.summarize(rec.earth_seed);
                rec.treat_alien = w_treat.summarize(rec.earth_seed);

                // Count how many organisms in w_treat perform at least one missed high-tier task
                int missed_alive = 0;
                uint32_t missed_high = ps.missed_mask & (~0x3Fu);
                for (const auto& o : w_treat.grid) {
                    if (!o.alive) continue;
                    if ((o.tasks_mask | o.last_tasks_mask) & missed_high) missed_alive++;
                }
                rec.alien_missed_alive_end = missed_alive;
                results[p] = std::move(rec);
            }
        });
    }
    for (auto& th : pool) th.join();

    std::ofstream f(out_path);
    f << "{\n\"split_update\":" << t_split << ",\"post_updates\":" << post_updates
      << ",\"pairs\":[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        f << "{\"pair_id\":" << r.pair_id
          << ",\"earth_seed\":" << r.earth_seed
          << ",\"alien_seed\":" << r.alien_seed
          << ",\"alien_missed_mask\":" << r.alien_missed_mask
          << ",\"alien_missed_alive_end\":" << r.alien_missed_alive_end
          << ",\"alien_genome\":\"" << escape_json(r.alien_genome) << "\""
          << ",\"ctrl_unmodified\":";
        write_summary_json(f, r.ctrl_unmodified, false);
        f << ",\"ctrl_sham\":";
        write_summary_json(f, r.ctrl_sham, false);
        f << ",\"treat_alien\":";
        write_summary_json(f, r.treat_alien, false);
        f << "}" << (i + 1 < results.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

struct ReplayFrame {
    int update = 0;
    int alive = 0;
    double mean_merit = 0.0;
    uint32_t max_merit = 0;
    int distinct_tasks = 0;
    int cum_discoveries = 0;
    int max_tier = 0;
    std::string champion_genome;
    int champion_count = 0;
    uint32_t champion_merit = 0;
    uint32_t champion_tasks_mask = 0;
    std::vector<int8_t> grid_tier;
    std::vector<uint8_t> grid_tasks;
    std::vector<uint32_t> grid_merit;
};

static ReplayFrame capture_replay_frame(const World& w) {
    ReplayFrame fr;
    fr.update = w.current_update;
    int n_cells = static_cast<int>(w.grid.size());
    fr.grid_tier.assign(n_cells, -1);
    fr.grid_tasks.assign(n_cells, 0);
    fr.grid_merit.assign(n_cells, 0);

    std::array<int, NUM_TASKS> counts{};
    double sum_merit = 0.0;
    std::unordered_map<std::string, int> geno_counts;
    std::unordered_map<std::string, uint32_t> geno_masks;
    std::unordered_map<std::string, uint32_t> geno_merits;

    for (int i = 0; i < n_cells; ++i) {
        const auto& o = w.grid[i];
        if (!o.alive) continue;
        fr.alive++;
        uint32_t combined = o.tasks_mask | o.last_tasks_mask;
        uint64_t eff_merit = static_cast<uint64_t>(std::max(1, o.base_len));
        int cell_max_tier = 0;
        int cell_tasks = 0;
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (combined & (1u << t)) {
                counts[t]++;
                cell_tasks++;
                if (!(w.cfg.ablation_no_stepping && TASK_TIERS[t] <= 2)) {
                    eff_merit = std::min<uint64_t>(eff_merit * TASK_MULTS[t], MAX_MERIT);
                }
                if (TASK_TIERS[t] > cell_max_tier) cell_max_tier = TASK_TIERS[t];
            }
        }
        uint32_t em = static_cast<uint32_t>(eff_merit);
        fr.grid_tier[i] = static_cast<int8_t>(cell_max_tier);
        fr.grid_tasks[i] = static_cast<uint8_t>(cell_tasks);
        fr.grid_merit[i] = em;
        sum_merit += em;
        if (em > fr.max_merit) fr.max_merit = em;
        if (cell_max_tier > fr.max_tier) fr.max_tier = cell_max_tier;

        std::string gs = genome_to_str(o.genome);
        geno_counts[gs]++;
        geno_masks[gs] |= combined;
        if (em > geno_merits[gs]) geno_merits[gs] = em;
    }

    fr.mean_merit = fr.alive > 0 ? sum_merit / fr.alive : 0.0;
    for (int t = 0; t < NUM_TASKS; ++t) {
        if (w.first_seen[t] >= 0) fr.cum_discoveries++;
        if (counts[t] >= w.cfg.stable_threshold) fr.distinct_tasks++;
    }

    std::string best_g;
    double best_score = -1.0;
    for (const auto& kv : geno_counts) {
        double sc = static_cast<double>(kv.second) * std::log2(2.0 + geno_merits[kv.first]);
        if (sc > best_score) {
            best_score = sc;
            best_g = kv.first;
        }
    }
    if (!best_g.empty()) {
        fr.champion_genome = best_g;
        fr.champion_count = geno_counts[best_g];
        fr.champion_merit = geno_merits[best_g];
        fr.champion_tasks_mask = geno_masks[best_g];
    }
    return fr;
}

static void run_replay(const Config& cfg, uint64_t base_seed, const std::string& out_path, int threads) {
    // Pick a rich Tier 3/4 surviving world. First test base_seed; if not rich, search 16 candidates.
    auto run_and_capture = [&](uint64_t seed, std::vector<ReplayFrame>& frames, std::array<int, NUM_TASKS>& first_seen_out) -> WorldSummary {
        World w(cfg, seed);
        frames.clear();
        const int num_intervals = 60;
        std::vector<int> snap_updates;
        snap_updates.reserve(num_intervals + 1);
        for (int i = 0; i <= num_intervals; ++i) {
            int u = (cfg.updates * i) / num_intervals;
            if (snap_updates.empty() || snap_updates.back() != u) snap_updates.push_back(u);
        }
        size_t next_snap = 0;
        if (next_snap < snap_updates.size() && snap_updates[next_snap] == 0) {
            frames.push_back(capture_replay_frame(w));
            next_snap++;
        }
        for (int u = 1; u <= cfg.updates; ++u) {
            w.run_update();
            if (next_snap < snap_updates.size() && u == snap_updates[next_snap]) {
                frames.push_back(capture_replay_frame(w));
                next_snap++;
            }
        }
        first_seen_out = w.first_seen;
        return w.summarize(seed);
    };

    uint64_t chosen_seed = base_seed;
    std::vector<ReplayFrame> frames;
    std::array<int, NUM_TASKS> first_seen{};
    WorldSummary ws = run_and_capture(chosen_seed, frames, first_seen);

    if (ws.extinct || ws.tier3plus_count_end < 2 || ws.distinct_tasks_end < 3) {
        auto cands = run_parallel_worlds(cfg, base_seed, 16, threads);
        double best_score = -1.0;
        for (const auto& c : cands) {
            if (c.extinct) continue;
            double sc = c.tier3plus_count_end * 50.0 + c.distinct_tasks_end * 15.0 + std::log2(2.0 + c.mean_merit_end);
            if (c.tier3plus_count_end == 0) sc *= 0.01;
            if (sc > best_score) {
                best_score = sc;
                chosen_seed = c.seed;
            }
        }
        if (chosen_seed != base_seed) {
            ws = run_and_capture(chosen_seed, frames, first_seen);
        }
    }

    struct Milestone { int update; int task_idx; };
    std::vector<Milestone> milestones;
    for (int t = 0; t < NUM_TASKS; ++t) {
        if (first_seen[t] >= 0) milestones.push_back({first_seen[t], t});
    }
    std::sort(milestones.begin(), milestones.end(), [](const Milestone& a, const Milestone& b) {
        return a.update < b.update || (a.update == b.update && a.task_idx < b.task_idx);
    });

    std::ofstream f(out_path);
    f << "{\n";
    f << "\"seed\":" << chosen_seed << ",\n";
    f << "\"config\":{\"grid_w\":" << cfg.grid_w << ",\"grid_h\":" << cfg.grid_h
      << ",\"updates\":" << cfg.updates << ",\"copy_mut_rate\":" << cfg.copy_mut_rate
      << ",\"indel_rate\":" << cfg.indel_rate
      << ",\"ablation_no_stepping\":" << (cfg.ablation_no_stepping ? "true" : "false")
      << ",\"sample_interval\":" << cfg.sample_interval
      << ",\"stable_threshold\":" << cfg.stable_threshold << "},\n";
    f << "\"task_names\":[";
    for (int t = 0; t < NUM_TASKS; ++t) f << "\"" << TASK_NAMES[t] << "\"" << (t + 1 < NUM_TASKS ? "," : "");
    f << "],\n\"task_tiers\":[";
    for (int t = 0; t < NUM_TASKS; ++t) f << TASK_TIERS[t] << (t + 1 < NUM_TASKS ? "," : "");
    f << "],\n\"first_discovery_update\":{";
    for (int t = 0; t < NUM_TASKS; ++t) {
        f << "\"" << TASK_NAMES[t] << "\":" << first_seen[t] << (t + 1 < NUM_TASKS ? "," : "");
    }
    f << "},\n\"milestones\":[";
    for (size_t i = 0; i < milestones.size(); ++i) {
        int ti = milestones[i].task_idx;
        f << "{\"update\":" << milestones[i].update << ",\"task\":\"" << TASK_NAMES[ti]
          << "\",\"tier\":" << TASK_TIERS[ti] << "}" << (i + 1 < milestones.size() ? "," : "");
    }
    f << "],\n\"frames\":[\n";
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto& fr = frames[fi];
        f << "{\"update\":" << fr.update
          << ",\"alive\":" << fr.alive
          << ",\"mean_merit\":" << std::fixed << std::setprecision(2) << fr.mean_merit
          << ",\"max_merit\":" << fr.max_merit
          << ",\"distinct_tasks\":" << fr.distinct_tasks
          << ",\"cum_discoveries\":" << fr.cum_discoveries
          << ",\"max_tier\":" << fr.max_tier
          << ",\"champion_genome\":\"" << escape_json(fr.champion_genome) << "\""
          << ",\"champion_count\":" << fr.champion_count
          << ",\"champion_merit\":" << fr.champion_merit
          << ",\"champion_tasks\":[";
        bool first_t = true;
        for (int t = 0; t < NUM_TASKS; ++t) {
            if (fr.champion_tasks_mask & (1u << t)) {
                if (!first_t) f << ",";
                f << "\"" << TASK_NAMES[t] << "\"";
                first_t = false;
            }
        }
        f << "],\"grid_tier\":[";
        for (size_t c = 0; c < fr.grid_tier.size(); ++c) {
            f << static_cast<int>(fr.grid_tier[c]) << (c + 1 < fr.grid_tier.size() ? "," : "");
        }
        f << "],\"grid_tasks\":[";
        for (size_t c = 0; c < fr.grid_tasks.size(); ++c) {
            f << static_cast<int>(fr.grid_tasks[c]) << (c + 1 < fr.grid_tasks.size() ? "," : "");
        }
        f << "],\"grid_merit\":[";
        for (size_t c = 0; c < fr.grid_merit.size(); ++c) {
            f << fr.grid_merit[c] << (c + 1 < fr.grid_merit.size() ? "," : "");
        }
        f << "]}" << (fi + 1 < frames.size() ? ",\n" : "\n");
    }
    f << "]\n}\n";
}

} // namespace ua

int main(int argc, char** argv) {
    using namespace ua;
    std::string mode = "pilot";
    std::string out_path = "ua_out.json";
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 8;

    Config cfg;
    uint64_t base_seed = 1000;
    int n_worlds = 10;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--worlds" && i + 1 < argc) n_worlds = std::stoi(argv[++i]);
        else if (a == "--updates" && i + 1 < argc) cfg.updates = std::stoi(argv[++i]);
        else if (a == "--mut" && i + 1 < argc) cfg.copy_mut_rate = std::stod(argv[++i]);
        else if (a == "--indel" && i + 1 < argc) cfg.indel_rate = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--grid" && i + 1 < argc) { int g = std::stoi(argv[++i]); cfg.grid_w = g; cfg.grid_h = g; }
        else if (a == "--ablation-no-stepping") cfg.ablation_no_stepping = true;
    }

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "verify_clone") {
        Config zcfg = cfg;
        zcfg.copy_mut_rate = 0.0;
        zcfg.indel_rate = 0.0;
        zcfg.updates = 500;
        World w(zcfg, 42);
        for (int u = 0; u < zcfg.updates; ++u) w.run_update();
        auto ws = w.summarize(42);
        std::string anc = genome_to_str(make_ancestor());
        std::cout << "verify_clone alive=" << ws.alive_end
                  << " exact_match=" << (ws.champion_genome == anc ? "YES" : "NO")
                  << " tasks=" << ws.distinct_tasks_end
                  << " gest=" << ws.champion_gestation << "\n";
        return (ws.alive_end > 300 && ws.champion_genome == anc && ws.distinct_tasks_end == 0) ? 0 : 1;
    } else if (mode == "ensemble") {
        auto worlds = run_parallel_worlds(cfg, base_seed, n_worlds, threads);
        save_ensemble_json(out_path, cfg, worlds);
    } else if (mode == "phase_sweep") {
        std::vector<double> mut_rates = {
            0.0, 0.0002, 0.0005, 0.001, 0.002, 0.004,
            0.0075, 0.012, 0.02, 0.035, 0.06, 0.12
        };
        std::ofstream f(out_path);
        f << "{\n\"mut_rates\":[";
        for (size_t i = 0; i < mut_rates.size(); ++i)
            f << mut_rates[i] << (i + 1 < mut_rates.size() ? "," : "");
        f << "],\n\"sweeps\":[\n";
        for (size_t r = 0; r < mut_rates.size(); ++r) {
            Config sc = cfg;
            sc.copy_mut_rate = mut_rates[r];
            if (mut_rates[r] == 0.0) sc.indel_rate = 0.0;
            auto worlds = run_parallel_worlds(sc, base_seed + r * 100ULL, n_worlds, threads);
            f << "{\"mut_rate\":" << mut_rates[r] << ",\"worlds\":[";
            for (size_t j = 0; j < worlds.size(); ++j) {
                write_summary_json(f, worlds[j], false);
                f << (j + 1 < worlds.size() ? "," : "");
            }
            f << "]}" << (r + 1 < mut_rates.size() ? ",\n" : "\n");
        }
        f << "]\n}\n";
    } else if (mode == "transplants") {
        run_transplants(cfg, out_path, threads);
    } else if (mode == "replay") {
        run_replay(cfg, base_seed, out_path, threads);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Universe A mode=" << mode << " done in " << std::fixed << std::setprecision(2) << secs << "s -> " << out_path << "\n";
    return 0;
}
