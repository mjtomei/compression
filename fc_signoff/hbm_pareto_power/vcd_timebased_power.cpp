// vcd_timebased_power.cpp
// True Event-Driven, Time-Based SDF-VCD Stimulus Power Engine (C++17 -O3)
// Evaluates every timestamped VCD transition against exact Liberty (.lib)
// 2D NLPM internal_power(when, related_pin, slew, Cload), 1D passive pin
// internal_power(when, slew), 3D .spef + receiver-pin C*V^2 switching energy,
// continuous-time state-dependent leakage_power(when), per-cycle hazard/glitch
// accounting, and cycle-by-cycle / sub-cycle P(t) & I_dd(t) waveforms.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// String helpers & canonical Verilog/SPEF name normalization
// ============================================================================
static inline std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

static inline std::string canon_name(const std::string& raw) {
    std::string s = trim(raw);
    if (!s.empty() && s[0] == '\\') s.erase(0, 1);
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char nxt = s[i + 1];
            if (nxt == '[' || nxt == ']' || nxt == '/' || nxt == '.' || nxt == '\\') {
                out.push_back(nxt);
                ++i;
                continue;
            }
        }
        if (!std::isspace((unsigned char)s[i])) out.push_back(s[i]);
    }
    return out;
}

static inline std::string to_upper(std::string s) {
    for (char& c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}

// ============================================================================
// Boolean expression compiler for Liberty `when` conditions
// Supports: !, ', *, &, +, |, ^, (, ), pin identifiers, 0, 1
// ============================================================================
struct WhenExpr {
    enum Op : uint8_t { OP_PIN, OP_CONST0, OP_CONST1, OP_NOT, OP_AND, OP_OR, OP_XOR };
    struct Inst {
        Op op;
        int16_t pin_idx;
    };
    std::vector<Inst> code;
    bool valid = false;

    // Returns: 1 if true, 0 if false, -1 if unknown (pin is X/Z)
    int eval(const std::vector<uint8_t>& pin_vals) const {
        if (!valid || code.empty()) return 1;
        int8_t stk[64];
        int sp = 0;
        for (const auto& ins : code) {
            switch (ins.op) {
                case OP_PIN: {
                    if (ins.pin_idx < 0 || ins.pin_idx >= (int16_t)pin_vals.size()) {
                        stk[sp++] = -1;
                    } else {
                        uint8_t v = pin_vals[ins.pin_idx];
                        stk[sp++] = (v <= 1) ? (int8_t)v : (int8_t)-1;
                    }
                    break;
                }
                case OP_CONST0: stk[sp++] = 0; break;
                case OP_CONST1: stk[sp++] = 1; break;
                case OP_NOT: {
                    if (sp < 1) return -1;
                    int8_t a = stk[sp - 1];
                    stk[sp - 1] = (a < 0) ? (int8_t)-1 : (int8_t)(1 - a);
                    break;
                }
                case OP_AND: {
                    if (sp < 2) return -1;
                    int8_t b = stk[--sp];
                    int8_t a = stk[sp - 1];
                    if (a == 0 || b == 0) stk[sp - 1] = 0;
                    else if (a == 1 && b == 1) stk[sp - 1] = 1;
                    else stk[sp - 1] = -1;
                    break;
                }
                case OP_OR: {
                    if (sp < 2) return -1;
                    int8_t b = stk[--sp];
                    int8_t a = stk[sp - 1];
                    if (a == 1 || b == 1) stk[sp - 1] = 1;
                    else if (a == 0 && b == 0) stk[sp - 1] = 0;
                    else stk[sp - 1] = -1;
                    break;
                }
                case OP_XOR: {
                    if (sp < 2) return -1;
                    int8_t b = stk[--sp];
                    int8_t a = stk[sp - 1];
                    if (a < 0 || b < 0) stk[sp - 1] = -1;
                    else stk[sp - 1] = (int8_t)(a ^ b);
                    break;
                }
            }
            if (sp >= 64) return -1;
        }
        return (sp == 1) ? stk[0] : -1;
    }
};

struct WhenParser {
    const std::string& s;
    size_t pos = 0;
    const std::unordered_map<std::string, int>& pin_map;
    WhenExpr expr;

    void skip_ws() {
        while (pos < s.size() && std::isspace((unsigned char)s[pos])) ++pos;
    }
    bool parse() {
        skip_ws();
        if (pos >= s.size()) return false;
        if (!parse_or()) return false;
        skip_ws();
        expr.valid = (pos == s.size());
        return expr.valid;
    }
    bool parse_or() {
        if (!parse_xor()) return false;
        while (true) {
            skip_ws();
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '|')) {
                ++pos;
                if (!parse_xor()) return false;
                expr.code.push_back({WhenExpr::OP_OR, -1});
            } else break;
        }
        return true;
    }
    bool parse_xor() {
        if (!parse_and()) return false;
        while (true) {
            skip_ws();
            if (pos < s.size() && s[pos] == '^') {
                ++pos;
                if (!parse_and()) return false;
                expr.code.push_back({WhenExpr::OP_XOR, -1});
            } else break;
        }
        return true;
    }
    bool parse_and() {
        if (!parse_unary()) return false;
        while (true) {
            skip_ws();
            if (pos < s.size() && (s[pos] == '*' || s[pos] == '&')) {
                ++pos;
                if (!parse_unary()) return false;
                expr.code.push_back({WhenExpr::OP_AND, -1});
            } else if (pos < s.size() && (s[pos] == '!' || s[pos] == '(' ||
                       std::isalnum((unsigned char)s[pos]) || s[pos] == '_')) {
                // Implicit AND (space-separated tokens in Liberty)
                if (!parse_unary()) return false;
                expr.code.push_back({WhenExpr::OP_AND, -1});
            } else break;
        }
        return true;
    }
    bool parse_unary() {
        skip_ws();
        if (pos < s.size() && s[pos] == '!') {
            ++pos;
            if (!parse_unary()) return false;
            expr.code.push_back({WhenExpr::OP_NOT, -1});
            return true;
        }
        if (!parse_primary()) return false;
        skip_ws();
        while (pos < s.size() && s[pos] == '\'') {
            ++pos;
            expr.code.push_back({WhenExpr::OP_NOT, -1});
            skip_ws();
        }
        return true;
    }
    bool parse_primary() {
        skip_ws();
        if (pos >= s.size()) return false;
        if (s[pos] == '(') {
            ++pos;
            if (!parse_or()) return false;
            skip_ws();
            if (pos >= s.size() || s[pos] != ')') return false;
            ++pos;
            return true;
        }
        if (s[pos] == '0' && (pos + 1 >= s.size() || !std::isalnum((unsigned char)s[pos + 1]))) {
            ++pos;
            expr.code.push_back({WhenExpr::OP_CONST0, -1});
            return true;
        }
        if (s[pos] == '1' && (pos + 1 >= s.size() || !std::isalnum((unsigned char)s[pos + 1]))) {
            ++pos;
            expr.code.push_back({WhenExpr::OP_CONST1, -1});
            return true;
        }
        size_t st = pos;
        while (pos < s.size() && (std::isalnum((unsigned char)s[pos]) || s[pos] == '_' || s[pos] == '[' || s[pos] == ']'))
            ++pos;
        if (pos == st) return false;
        std::string id = s.substr(st, pos - st);
        auto it = pin_map.find(id);
        if (it == pin_map.end()) {
            // Unknown internal state pin (e.g. IQ/IQN) - treat as unknown
            expr.code.push_back({WhenExpr::OP_PIN, -1});
        } else {
            expr.code.push_back({WhenExpr::OP_PIN, (int16_t)it->second});
        }
        return true;
    }
};

// ============================================================================
// Liberty Data Structures (NLPM 1D/2D tables, Pins, Leakage, Cells)
// ============================================================================
struct PowerTable {
    std::vector<double> idx1; // input_transition_time (ps)
    std::vector<double> idx2; // total_output_net_capacitance (fF) (empty for 1D/scalar)
    std::vector<double> vals; // row-major [i1 * max(1, N2) + i2] in fJ
    bool valid = false;

    static inline void find_bracket(const std::vector<double>& grid, double x,
                                    size_t& i0, size_t& i1, double& t) {
        size_t n = grid.size();
        if (n <= 1) { i0 = i1 = 0; t = 0.0; return; }
        if (x <= grid.front()) { i0 = 0; i1 = 0; t = 0.0; return; }
        if (x >= grid.back()) { i0 = n - 1; i1 = n - 1; t = 0.0; return; }
        auto it = std::upper_bound(grid.begin(), grid.end(), x);
        i1 = (size_t)(it - grid.begin());
        i0 = i1 - 1;
        double dx = grid[i1] - grid[i0];
        t = (dx > 0.0) ? ((x - grid[i0]) / dx) : 0.0;
    }

    double lookup(double slew_ps, double cap_ff) const {
        if (!valid || vals.empty()) return 0.0;
        if (vals.size() == 1) return vals[0];
        if (idx2.empty()) {
            // 1D table over slew_ps
            size_t i0, i1;
            double t;
            find_bracket(idx1, slew_ps, i0, i1, t);
            if (i0 >= vals.size()) i0 = vals.size() - 1;
            if (i1 >= vals.size()) i1 = vals.size() - 1;
            return vals[i0] + t * (vals[i1] - vals[i0]);
        }
        size_t n1 = idx1.size();
        size_t n2 = idx2.size();
        if (n1 * n2 != vals.size()) {
            if (vals.size() == n1) {
                size_t i0, i1;
                double t;
                find_bracket(idx1, slew_ps, i0, i1, t);
                return vals[i0] + t * (vals[i1] - vals[i0]);
            }
            return vals[0];
        }
        size_t r0, r1, c0, c1;
        double tr, tc;
        find_bracket(idx1, slew_ps, r0, r1, tr);
        find_bracket(idx2, cap_ff, c0, c1, tc);
        double v00 = vals[r0 * n2 + c0];
        double v01 = vals[r0 * n2 + c1];
        double v10 = vals[r1 * n2 + c0];
        double v11 = vals[r1 * n2 + c1];
        double v0 = v00 + tc * (v01 - v00);
        double v1 = v10 + tc * (v11 - v10);
        return v0 + tr * (v1 - v0);
    }
};

struct LutTemplate {
    std::string var1, var2;
    std::vector<double> idx1, idx2;
};

struct InternalPowerEntry {
    std::string related_pin;
    int16_t related_pin_idx = -1;
    std::string when_str;
    WhenExpr when_expr;
    bool has_when = false;
    PowerTable rise_power;
    PowerTable fall_power;
};

struct LeakageEntry {
    std::string when_str;
    WhenExpr when_expr;
    bool has_when = false;
    double value_pw = 0.0;
};

struct LibPin {
    std::string name;
    bool is_output = false;
    bool is_clock = false;
    double cap_ff = 0.0;
    double rise_cap_ff = -1.0;
    double fall_cap_ff = -1.0;
    std::vector<InternalPowerEntry> ip_entries;
};

struct BusType {
    int bit_width = 1;
    int bit_from = 0;
    int bit_to = 0;
};

struct LibBusInfo {
    std::string name;
    int bit_from = 0;
    int bit_to = 0;
    bool is_output = false;
};

struct LibCell {
    std::string name;
    double nom_voltage = 0.70;
    double nom_temperature = 25.0;
    bool is_seq = false;
    bool is_icg = false;
    bool is_macro = false; // SRAM / ROM / AVFS / hierarchical macro cell
    bool is_buf_or_inv = false;
    uint8_t vt_class = 0;  // 0=other/macro/phys, 1=LVT (_L), 2=SLVT (_SL), 3=RVT (_R)
    int16_t ce_pin_idx = -1;
    bool ce_active_low = false;
    double default_leakage_pw = 0.0;
    std::vector<LeakageEntry> leakage_entries;
    std::vector<LibPin> pins;
    std::vector<LibBusInfo> buses;
    std::unordered_map<std::string, int> pin_map;
    std::unordered_map<std::string, int> bus_map;

    void finalize() {
        pin_map.clear();
        bus_map.clear();
        int n_in = 0, n_out = 0;
        ce_pin_idx = -1;
        ce_active_low = false;
        for (int i = 0; i < (int)pins.size(); ++i) {
            pin_map[pins[i].name] = i;
            if (pins[i].is_output) ++n_out;
            else ++n_in;
            if (pins[i].is_clock) is_seq = true;
            if (!pins[i].is_output && (pins[i].name == "ce" || pins[i].name == "CE" ||
                                       pins[i].name == "csb" || pins[i].name == "CSB")) {
                ce_pin_idx = (int16_t)i;
                ce_active_low = (pins[i].name == "csb" || pins[i].name == "CSB");
            }
            if (pins[i].rise_cap_ff < 0.0) pins[i].rise_cap_ff = pins[i].cap_ff;
            if (pins[i].fall_cap_ff < 0.0) pins[i].fall_cap_ff = pins[i].cap_ff;
        }
        for (int i = 0; i < (int)buses.size(); ++i) {
            bus_map[buses[i].name] = i;
        }
        is_buf_or_inv = (!is_seq && !is_macro && n_in == 1 && n_out == 1);
        vt_class = 0;
        bool is_phys_only = (name.rfind("TAPCELL", 0) == 0 || name.rfind("FILLER", 0) == 0 ||
                             name.rfind("DECAP", 0) == 0 || name.rfind("ANT_DIODE", 0) == 0);
        if (!is_macro && !is_phys_only) {
            auto ends_with = [&](const char* suf) {
                size_t sl = std::strlen(suf);
                return name.size() > sl && name.compare(name.size() - sl, sl, suf) == 0;
            };
            if (ends_with("_ASAP7_75t_L")) vt_class = 1;
            else if (ends_with("_ASAP7_75t_SL")) vt_class = 2;
            else if (ends_with("_ASAP7_75t_R")) vt_class = 3;
        }
        for (auto& lk : leakage_entries) {
            if (lk.has_when) {
                WhenParser wp{lk.when_str, 0, pin_map, {}};
                wp.parse();
                lk.when_expr = std::move(wp.expr);
            } else {
                default_leakage_pw = lk.value_pw;
            }
        }
        for (auto& p : pins) {
            for (auto& ip : p.ip_entries) {
                if (!ip.related_pin.empty()) {
                    auto it = pin_map.find(ip.related_pin);
                    if (it != pin_map.end()) ip.related_pin_idx = (int16_t)it->second;
                }
                if (ip.has_when) {
                    WhenParser wp{ip.when_str, 0, pin_map, {}};
                    wp.parse();
                    ip.when_expr = std::move(wp.expr);
                }
            }
        }
    }
};

// ============================================================================
// Fast Streaming Liberty Tokenizer & Parser
// ============================================================================
struct LibLexer {
    std::string buf;
    size_t pos = 0;
    size_t len = 0;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.seekg(0, std::ios::end);
        len = (size_t)f.tellg();
        f.seekg(0, std::ios::beg);
        buf.resize(len);
        f.read(&buf[0], len);
        pos = 0;
        return true;
    }

    void skip_ws_comments() {
        while (pos < len) {
            char c = buf[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\\') {
                ++pos;
            } else if (c == '/' && pos + 1 < len && buf[pos + 1] == '*') {
                pos += 2;
                while (pos + 1 < len && !(buf[pos] == '*' && buf[pos + 1] == '/')) ++pos;
                if (pos + 1 < len) pos += 2;
            } else if (c == '/' && pos + 1 < len && buf[pos + 1] == '/') {
                pos += 2;
                while (pos < len && buf[pos] != '\n') ++pos;
            } else {
                break;
            }
        }
    }

    bool next_tok(std::string& tok, bool& is_quoted) {
        skip_ws_comments();
        is_quoted = false;
        if (pos >= len) return false;
        char c = buf[pos];
        if (c == '"') {
            is_quoted = true;
            ++pos;
            size_t st = pos;
            while (pos < len && buf[pos] != '"') ++pos;
            tok.assign(buf, st, pos - st);
            if (pos < len) ++pos;
            return true;
        }
        if (c == '{' || c == '}' || c == '(' || c == ')' || c == ':' || c == ';' || c == ',') {
            tok.assign(1, c);
            ++pos;
            return true;
        }
        size_t st = pos;
        while (pos < len) {
            char ch = buf[pos];
            if (std::isspace((unsigned char)ch) || ch == '{' || ch == '}' || ch == '(' || ch == ')' ||
                ch == ':' || ch == ';' || ch == ',' || ch == '"' || ch == '\\')
                break;
            ++pos;
        }
        tok.assign(buf, st, pos - st);
        return true;
    }

    void skip_block() {
        int depth = 1;
        std::string t;
        bool q;
        while (depth > 0 && next_tok(t, q)) {
            if (!q && t == "{") ++depth;
            else if (!q && t == "}") --depth;
        }
    }

    std::vector<std::string> read_paren_args() {
        std::vector<std::string> out;
        std::string t;
        bool q;
        if (!next_tok(t, q) || q || t != "(") return out;
        while (next_tok(t, q)) {
            if (!q && t == ")") break;
            if (!q && t == ",") continue;
            out.push_back(std::move(t));
        }
        return out;
    }

    std::string read_attr_val() {
        std::string t, val;
        bool q;
        if (!next_tok(t, q) || q || t != ":") return "";
        if (!next_tok(val, q)) return "";
        // Consume until ';' (or handle single value)
        while (pos < len) {
            skip_ws_comments();
            if (pos < len && buf[pos] == ';') { ++pos; break; }
            if (pos < len && buf[pos] == '}') break;
            // Some attrs omit ';' at EOL (e.g. area : 0.04374)
            break;
        }
        return val;
    }
};

static std::vector<double> parse_num_list(const std::vector<std::string>& strs) {
    std::vector<double> out;
    for (const auto& s : strs) {
        const char* p = s.c_str();
        while (*p) {
            while (*p && (*p == ',' || *p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\\')) ++p;
            if (!*p) break;
            char* endp = nullptr;
            double v = std::strtod(p, &endp);
            if (endp == p) break;
            out.push_back(v);
            p = endp;
        }
    }
    return out;
}

class LibertyDB {
public:
    std::unordered_map<std::string, std::unique_ptr<LibCell>> cells;
    std::vector<std::string> cell_load_order;
    std::unordered_map<std::string, LutTemplate> templates;
    std::unordered_map<std::string, BusType> bus_types;
    std::vector<std::string> warnings;
    std::string vt_override; // "", "SLVT", "LVT", "RVT"
    bool strict_vt = false;  // When true (Rev-3 MIXED_LVT_SLVT), forbid silent _SL/_L/_R auto-aliasing
    double cap_unit_to_ff = 1.0;
    double leak_unit_to_pw = 1.0;
    double energy_unit_to_fj = 1.0;
    double cur_nom_voltage = 0.70;
    double cur_nom_temperature = 25.0;

    bool load_lib(const std::string& path) {
        LibLexer lex;
        if (!lex.load(path)) {
            std::cerr << "[ERROR] Cannot open lib: " << path << "\n";
            warnings.push_back("Cannot open lib: " + path);
            return false;
        }
        // Reset per-lib units (default ASAP7: 1ps, 1V, 1mA, 1ff, 1pW => 1fJ)
        cap_unit_to_ff = 1.0;
        leak_unit_to_pw = 1.0;
        energy_unit_to_fj = 1.0;
        cur_nom_voltage = 0.70;
        cur_nom_temperature = 25.0;
        double time_ps = 1.0, volt_v = 1.0, curr_ma = 1.0;
        // Local bus types per lib (reset cleanly per library)
        bus_types.clear();

        std::string t;
        bool q;
        // Find library(...) {
        while (lex.next_tok(t, q)) {
            if (!q && t == "{") break;
        }

        int lib_cells = 0;
        while (lex.next_tok(t, q)) {
            if (!q && t == "}") break;
            if (q) continue;
            if (t == "capacitive_load_unit") {
                auto args = lex.read_paren_args();
                if (args.size() >= 2) {
                    double mult = std::stod(args[0]);
                    std::string u = to_upper(args[1]);
                    if (u == "PF") cap_unit_to_ff = mult * 1000.0;
                    else if (u == "FF") cap_unit_to_ff = mult;
                    else warnings.push_back("Unknown cap unit in " + path + ": " + args[1]);
                }
            } else if (t == "time_unit") {
                std::string u = to_upper(lex.read_attr_val());
                if (u.find("NS") != std::string::npos) time_ps = 1000.0;
                else if (u.find("PS") != std::string::npos) time_ps = 1.0;
                energy_unit_to_fj = volt_v * curr_ma * time_ps;
            } else if (t == "voltage_unit") {
                std::string u = to_upper(lex.read_attr_val());
                if (u.find("MV") != std::string::npos) volt_v = 1e-3;
                else volt_v = 1.0;
                energy_unit_to_fj = volt_v * curr_ma * time_ps;
            } else if (t == "current_unit") {
                std::string u = to_upper(lex.read_attr_val());
                if (u.find("MA") != std::string::npos) curr_ma = 1.0;
                else if (u.find("UA") != std::string::npos) curr_ma = 1e-3;
                else if (u.find("A") != std::string::npos) curr_ma = 1000.0;
                energy_unit_to_fj = volt_v * curr_ma * time_ps;
            } else if (t == "leakage_power_unit") {
                std::string u = to_upper(lex.read_attr_val());
                if (u.find("PW") != std::string::npos) leak_unit_to_pw = 1.0;
                else if (u.find("NW") != std::string::npos) leak_unit_to_pw = 1e3;
                else if (u.find("UW") != std::string::npos) leak_unit_to_pw = 1e6;
                else if (u.find("MW") != std::string::npos) leak_unit_to_pw = 1e9;
                else warnings.push_back("Unknown leakage_power_unit in " + path + ": " + u);
            } else if (t == "nom_voltage") {
                std::string v = lex.read_attr_val();
                if (!v.empty()) cur_nom_voltage = std::stod(v);
            } else if (t == "nom_temperature") {
                std::string v = lex.read_attr_val();
                if (!v.empty()) cur_nom_temperature = std::stod(v);
            } else if (t == "type") {
                auto args = lex.read_paren_args();
                std::string tname = args.empty() ? "" : args[0];
                std::string brace; bool bq;
                if (lex.next_tok(brace, bq) && brace == "{") {
                    BusType bt;
                    while (lex.next_tok(t, q)) {
                        if (!q && t == "}") break;
                        if (t == "bit_width") { std::string v = lex.read_attr_val(); if (!v.empty()) bt.bit_width = std::stoi(v); }
                        else if (t == "bit_from") { std::string v = lex.read_attr_val(); if (!v.empty()) bt.bit_from = std::stoi(v); }
                        else if (t == "bit_to") { std::string v = lex.read_attr_val(); if (!v.empty()) bt.bit_to = std::stoi(v); }
                        else if (t == "{") lex.skip_block();
                    }
                    if (!tname.empty()) bus_types[tname] = bt;
                }
            } else if (t == "power_lut_template" || t == "lu_table_template") {
                auto args = lex.read_paren_args();
                std::string tpl_name = args.empty() ? "" : args[0];
                std::string brace;
                bool bq;
                if (lex.next_tok(brace, bq) && brace == "{") {
                    LutTemplate lt;
                    while (lex.next_tok(t, q)) {
                        if (!q && t == "}") break;
                        if (t == "variable_1") lt.var1 = lex.read_attr_val();
                        else if (t == "variable_2") lt.var2 = lex.read_attr_val();
                        else if (t == "index_1") lt.idx1 = parse_num_list(lex.read_paren_args());
                        else if (t == "index_2") lt.idx2 = parse_num_list(lex.read_paren_args());
                        else if (t == "{") lex.skip_block();
                    }
                    if (!tpl_name.empty()) templates[tpl_name] = std::move(lt);
                }
            } else if (t == "cell") {
                auto args = lex.read_paren_args();
                std::string cname = args.empty() ? "" : args[0];
                std::string brace;
                bool bq;
                if (lex.next_tok(brace, bq) && brace == "{") {
                    auto cell = parse_cell(lex, cname);
                    if (cell && !cname.empty()) {
                        cell->nom_voltage = cur_nom_voltage;
                        cell->nom_temperature = cur_nom_temperature;
                        if (!std::isfinite(cell->default_leakage_pw) || cell->default_leakage_pw < 0.0) {
                            warnings.push_back("Invalid leakage on cell " + cname + " in " + path);
                        }
                        if (cells.find(cname) == cells.end()) {
                            cell_load_order.push_back(cname);
                            cells[cname] = std::move(cell);
                            ++lib_cells;
                        }
                    }
                }
            } else if (t == "{") {
                lex.skip_block();
            }
        }
        if (lib_cells == 0) {
            warnings.push_back("No cells parsed from lib: " + path);
        }
        return true;
    }

    const LibCell* find_cell(const std::string& name) const {
        // Handle explicit VT override (e.g. SLVT -> LVT or RVT on same routed netlist!)
        static const std::vector<std::string> vt_sufs = {"_ASAP7_75t_SL", "_ASAP7_75t_L", "_ASAP7_75t_R"};
        std::string base_asap7;
        bool is_asap7 = false;
        for (const auto& suf : vt_sufs) {
            if (name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0) {
                base_asap7 = name.substr(0, name.size() - suf.size());
                is_asap7 = true;
                break;
            }
        }
        if (is_asap7 && !vt_override.empty()) {
            std::string target_suf = (vt_override == "LVT") ? "_ASAP7_75t_L" :
                                     (vt_override == "RVT") ? "_ASAP7_75t_R" : "_ASAP7_75t_SL";
            auto it = cells.find(base_asap7 + target_suf);
            if (it != cells.end()) return it->second.get();
            // Fallback for 0.50V used71_LVT/SLVT libs that retain _ASAP7_75t_R cell naming
            auto it_r = cells.find(base_asap7 + "_ASAP7_75t_R");
            if (it_r != cells.end()) return it_r->second.get();
        }
        auto it = cells.find(name);
        if (it != cells.end()) return it->second.get();
        // Auto-alias _ASAP7_75t_SL <-> _ASAP7_75t_R / _ASAP7_75t_L (disabled when --strict-vt is set)
        if (is_asap7 && !strict_vt) {
            for (const auto& suf : vt_sufs) {
                auto it2 = cells.find(base_asap7 + suf);
                if (it2 != cells.end()) return it2->second.get();
            }
        }
        return nullptr;
    }

private:
    PowerTable parse_power_table(LibLexer& lex, const std::string& tpl_name) {
        PowerTable pt;
        bool swap_axes = false;
        auto it = templates.find(tpl_name);
        if (it != templates.end()) {
            pt.idx1 = it->second.idx1;
            pt.idx2 = it->second.idx2;
            if (it->second.var1.find("capacitance") != std::string::npos &&
                it->second.var2.find("transition") != std::string::npos) {
                swap_axes = true;
            }
        }
        std::string t;
        bool q;
        while (lex.next_tok(t, q)) {
            if (!q && t == "}") break;
            if (t == "index_1") pt.idx1 = parse_num_list(lex.read_paren_args());
            else if (t == "index_2") pt.idx2 = parse_num_list(lex.read_paren_args());
            else if (t == "values") {
                pt.vals = parse_num_list(lex.read_paren_args());
                for (double& v : pt.vals) v *= energy_unit_to_fj;
            } else if (t == "{") {
                lex.skip_block();
            }
        }
        if (swap_axes && !pt.idx1.empty() && !pt.idx2.empty() &&
            pt.vals.size() == pt.idx1.size() * pt.idx2.size()) {
            size_t n1 = pt.idx1.size(), n2 = pt.idx2.size();
            std::vector<double> tr(n1 * n2);
            for (size_t i = 0; i < n1; ++i)
                for (size_t j = 0; j < n2; ++j)
                    tr[j * n1 + i] = pt.vals[i * n2 + j];
            std::swap(pt.idx1, pt.idx2);
            pt.vals = std::move(tr);
        }
        // Scale cap axis to fF if needed
        for (double& c : pt.idx2) c *= cap_unit_to_ff;
        pt.valid = !pt.vals.empty();
        return pt;
    }

    static bool is_primary_power_pg(const std::string& pg) {
        if (pg.empty()) return true;
        std::string u = to_upper(pg);
        if (u == "VSS" || u == "GND" || u == "VPW" || u == "VNW") return false;
        return true; // VDD, VVDD, etc.
    }

    std::unique_ptr<LibCell> parse_cell(LibLexer& lex, const std::string& cname) {
        auto cell = std::make_unique<LibCell>();
        cell->name = cname;
        std::string t;
        bool q;
        while (lex.next_tok(t, q)) {
            if (!q && t == "}") break;
            if (q) continue;
            if (t == "ff" || t == "latch") {
                cell->is_seq = true;
                lex.read_paren_args();
                std::string b; bool bq;
                if (lex.next_tok(b, bq) && b == "{") lex.skip_block();
            } else if (t == "clock_gating_integrated_cell") {
                lex.read_attr_val();
                cell->is_icg = true;
                cell->is_seq = true;
            } else if (t == "dont_touch" || t == "dont_use") {
                std::string v = lex.read_attr_val();
                if (v == "true" && t == "dont_touch") cell->is_macro = true;
            } else if (t == "cell_leakage_power") {
                std::string v = lex.read_attr_val();
                if (!v.empty()) cell->default_leakage_pw = std::stod(v) * leak_unit_to_pw;
            } else if (t == "leakage_power") {
                lex.read_paren_args();
                std::string b; bool bq;
                if (lex.next_tok(b, bq) && b == "{") {
                    LeakageEntry lk;
                    std::string pg;
                    while (lex.next_tok(t, q)) {
                        if (!q && t == "}") break;
                        if (t == "value") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) lk.value_pw = std::stod(v) * leak_unit_to_pw;
                        } else if (t == "when") {
                            lk.when_str = lex.read_attr_val();
                            lk.has_when = !lk.when_str.empty();
                        } else if (t == "related_pg_pin") {
                            pg = lex.read_attr_val();
                        } else if (t == "{") {
                            lex.skip_block();
                        }
                    }
                    if (is_primary_power_pg(pg)) cell->leakage_entries.push_back(std::move(lk));
                }
            } else if (t == "pin") {
                auto args = lex.read_paren_args();
                std::string pname = args.empty() ? "" : args[0];
                std::string b; bool bq;
                if (lex.next_tok(b, bq) && b == "{") {
                    LibPin pin;
                    pin.name = pname;
                    while (lex.next_tok(t, q)) {
                        if (!q && t == "}") break;
                        if (t == "direction") {
                            std::string d = lex.read_attr_val();
                            pin.is_output = (d == "output" || d == "inout");
                        } else if (t == "clock") {
                            pin.is_clock = (lex.read_attr_val() == "true");
                        } else if (t == "capacitance") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) pin.cap_ff = std::stod(v) * cap_unit_to_ff;
                        } else if (t == "rise_capacitance") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) pin.rise_cap_ff = std::stod(v) * cap_unit_to_ff;
                        } else if (t == "fall_capacitance") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) pin.fall_cap_ff = std::stod(v) * cap_unit_to_ff;
                        } else if (t == "internal_power") {
                            lex.read_paren_args();
                            std::string b2; bool b2q;
                            if (lex.next_tok(b2, b2q) && b2 == "{") {
                                InternalPowerEntry ip;
                                std::string pg;
                                while (lex.next_tok(t, q)) {
                                    if (!q && t == "}") break;
                                    if (t == "related_pin") {
                                        ip.related_pin = lex.read_attr_val();
                                    } else if (t == "when") {
                                        ip.when_str = lex.read_attr_val();
                                        ip.has_when = !ip.when_str.empty();
                                    } else if (t == "related_pg_pin") {
                                        pg = lex.read_attr_val();
                                    } else if (t == "rise_power" || t == "power") {
                                        auto ta = lex.read_paren_args();
                                        std::string b3; bool b3q;
                                        if (lex.next_tok(b3, b3q) && b3 == "{") {
                                            ip.rise_power = parse_power_table(lex, ta.empty() ? "" : ta[0]);
                                            if (t == "power" && !ip.fall_power.valid) ip.fall_power = ip.rise_power;
                                        }
                                    } else if (t == "fall_power") {
                                        auto ta = lex.read_paren_args();
                                        std::string b3; bool b3q;
                                        if (lex.next_tok(b3, b3q) && b3 == "{") {
                                            ip.fall_power = parse_power_table(lex, ta.empty() ? "" : ta[0]);
                                        }
                                    } else if (t == "{") {
                                        lex.skip_block();
                                    }
                                }
                                if (is_primary_power_pg(pg)) pin.ip_entries.push_back(std::move(ip));
                            }
                        } else if (t == "timing") {
                            lex.read_paren_args();
                            std::string b2; bool b2q;
                            if (lex.next_tok(b2, b2q) && b2 == "{") lex.skip_block();
                        } else if (t == "{") {
                            lex.skip_block();
                        }
                    }
                    cell->pins.push_back(std::move(pin));
                }
            } else if (t == "bus") {
                auto args = lex.read_paren_args();
                std::string bname = args.empty() ? "" : args[0];
                std::string b; bool bq;
                if (lex.next_tok(b, bq) && b == "{") {
                    std::string btype;
                    LibPin tmpl;
                    while (lex.next_tok(t, q)) {
                        if (!q && t == "}") break;
                        if (t == "bus_type") {
                            btype = lex.read_attr_val();
                        } else if (t == "direction") {
                            std::string d = lex.read_attr_val();
                            tmpl.is_output = (d == "output" || d == "inout");
                        } else if (t == "clock") {
                            tmpl.is_clock = (lex.read_attr_val() == "true");
                        } else if (t == "capacitance") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) tmpl.cap_ff = std::stod(v) * cap_unit_to_ff;
                        } else if (t == "rise_capacitance") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) tmpl.rise_cap_ff = std::stod(v) * cap_unit_to_ff;
                        } else if (t == "fall_capacitance") {
                            std::string v = lex.read_attr_val();
                            if (!v.empty()) tmpl.fall_cap_ff = std::stod(v) * cap_unit_to_ff;
                        } else if (t == "internal_power") {
                            lex.read_paren_args();
                            std::string b2; bool b2q;
                            if (lex.next_tok(b2, b2q) && b2 == "{") {
                                InternalPowerEntry ip;
                                std::string pg;
                                while (lex.next_tok(t, q)) {
                                    if (!q && t == "}") break;
                                    if (t == "related_pin") {
                                        ip.related_pin = lex.read_attr_val();
                                    } else if (t == "when") {
                                        ip.when_str = lex.read_attr_val();
                                        ip.has_when = !ip.when_str.empty();
                                    } else if (t == "related_pg_pin") {
                                        pg = lex.read_attr_val();
                                    } else if (t == "rise_power" || t == "power") {
                                        auto ta = lex.read_paren_args();
                                        std::string b3; bool b3q;
                                        if (lex.next_tok(b3, b3q) && b3 == "{") {
                                            ip.rise_power = parse_power_table(lex, ta.empty() ? "" : ta[0]);
                                            if (t == "power" && !ip.fall_power.valid) ip.fall_power = ip.rise_power;
                                        }
                                    } else if (t == "fall_power") {
                                        auto ta = lex.read_paren_args();
                                        std::string b3; bool b3q;
                                        if (lex.next_tok(b3, b3q) && b3 == "{") {
                                            ip.fall_power = parse_power_table(lex, ta.empty() ? "" : ta[0]);
                                        }
                                    } else if (t == "{") {
                                        lex.skip_block();
                                    }
                                }
                                if (is_primary_power_pg(pg)) tmpl.ip_entries.push_back(std::move(ip));
                            }
                        } else if (t == "timing" || t == "pin") {
                            lex.read_paren_args();
                            std::string b2; bool b2q;
                            if (lex.next_tok(b2, b2q) && b2 == "{") lex.skip_block();
                        } else if (t == "{") {
                            lex.skip_block();
                        }
                    }
                    auto btit = bus_types.find(btype);
                    if (btit != bus_types.end() && !bname.empty()) {
                        const BusType& bt = btit->second;
                        cell->is_macro = true;
                        LibBusInfo bi;
                        bi.name = bname;
                        bi.bit_from = bt.bit_from;
                        bi.bit_to = bt.bit_to;
                        bi.is_output = tmpl.is_output;
                        cell->buses.push_back(bi);
                        int step = (bt.bit_from >= bt.bit_to) ? -1 : 1;
                        int cur = bt.bit_from;
                        for (int k = 0; k < bt.bit_width; ++k) {
                            LibPin bp = tmpl;
                            bp.name = bname + "[" + std::to_string(cur) + "]";
                            cell->pins.push_back(std::move(bp));
                            cur += step;
                        }
                    } else if (!bname.empty()) {
                        warnings.push_back("Unknown bus_type '" + btype + "' on bus '" + bname + "' in cell " + cname);
                    }
                }
            } else if (t == "pg_pin" || t == "statetable" || t == "test_cell" || t == "memory") {
                lex.read_paren_args();
                std::string b; bool bq;
                if (lex.next_tok(b, bq) && b == "{") lex.skip_block();
            } else if (t == "{") {
                lex.skip_block();
            }
        }
        cell->finalize();
        return cell;
    }
};

// ============================================================================
// Design Graph: Nets, Cells, SPEF Caps, Pin Slews
// ============================================================================
struct PinRef {
    int32_t cell_id;
    int16_t pin_idx;
    bool is_output;
};

struct Net {
    std::string full_name; // e.g. "dut.net123" or "dut.u_ctrl._456_"
    double wire_cap_ff = 0.0;
    double c_rise_ff = 0.0;
    double c_fall_ff = 0.0;
    bool is_primary_output = false;
    bool is_clock = false;
    bool in_filter = true;
    bool vcd_bound = false;

    int32_t driver_cell = -1;
    int16_t driver_pin = -1;
    std::vector<PinRef> sinks;

    // Live simulation state
    uint8_t val = 2; // 0, 1, 2=X, 3=Z
    double last_change_ps = -1e18;
    // Per-cycle glitch tracking
    int32_t last_cyc_touched = -1;
    int32_t cyc_toggles = 0;
    double cyc_e_total_fj = 0.0;
    double cyc_e_sw_fj = 0.0;
    double cyc_e_int_fj = 0.0;
    uint32_t total_toggles = 0;
};

struct CellInst {
    std::string full_name;
    const LibCell* lib = nullptr;
    bool is_clock_buf = false;
    bool in_filter = true;
    std::vector<int32_t> pin_nets;    // aligned with lib->pins
    std::vector<uint8_t> pin_vals;    // live 0/1/2/3
    std::vector<double> pin_slew_r;   // ps
    std::vector<double> pin_slew_f;   // ps
    double last_leak_t_ps = 0.0;
    double cur_leak_pw = 0.0;

    double compute_leak_pw() const {
        if (!lib) return 0.0;
        for (const auto& lk : lib->leakage_entries) {
            if (lk.has_when) {
                if (lk.when_expr.eval(pin_vals) == 1) return lk.value_pw;
            }
        }
        return lib->default_leakage_pw;
    }
};

struct ScopeSpec {
    std::string scope_prefix; // e.g. "dut" or "dut.u_ctrl"
    std::string verilog_path;
    std::string spef_path;
    std::string slew_path;
};

class Design {
public:
    LibertyDB lib_db;
    std::vector<Net> nets;
    std::unordered_map<std::string, int32_t> net_map;
    std::vector<CellInst> cells;
    std::unordered_map<std::string, int32_t> cell_map;
    double default_slew_ps = 20.0;
    double output_load_ff = 12.0;

    int32_t const0_net = -1;
    int32_t const1_net = -1;

    int32_t missing_lib_cells = 0;
    int32_t spef_nets_loaded = 0;
    int32_t spef_nets_matched = 0;
    int32_t slews_loaded = 0;

    Design() {
        const0_net = get_or_create_net("__CONST0__");
        nets[const0_net].val = 0;
        const1_net = get_or_create_net("__CONST1__");
        nets[const1_net].val = 1;
    }

    int32_t get_or_create_net(const std::string& full_name) {
        auto it = net_map.find(full_name);
        if (it != net_map.end()) return it->second;
        int32_t id = (int32_t)nets.size();
        Net n;
        n.full_name = full_name;
        nets.push_back(std::move(n));
        net_map[full_name] = id;
        return id;
    }

    bool load_spef(const std::string& scope_prefix, const std::string& spef_path) {
        std::ifstream f(spef_path);
        if (!f) {
            std::cerr << "[ERROR] Cannot open SPEF: " << spef_path << "\n";
            return false;
        }
        double c_scale_to_ff = 1.0;
        std::unordered_map<std::string, std::string> name_map;
        bool in_name_map = false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (line[0] == '*') {
                if (line.rfind("*C_UNIT", 0) == 0) {
                    std::istringstream iss(line);
                    std::string tag, val_s, unit_s;
                    iss >> tag >> val_s >> unit_s;
                    double mult = val_s.empty() ? 1.0 : std::stod(val_s);
                    std::string u = to_upper(unit_s);
                    if (u == "PF") c_scale_to_ff = mult * 1000.0;
                    else if (u == "FF") c_scale_to_ff = mult;
                } else if (line.rfind("*NAME_MAP", 0) == 0) {
                    in_name_map = true;
                } else if (line.rfind("*PORTS", 0) == 0 || line.rfind("*D_NET", 0) == 0) {
                    in_name_map = false;
                }
                if (line.rfind("*D_NET", 0) == 0) {
                    std::istringstream iss(line);
                    std::string tag, ntok;
                    double cval = 0.0;
                    iss >> tag >> ntok >> cval;
                    if (!ntok.empty()) {
                        auto it = name_map.find(ntok);
                        std::string nname = (it != name_map.end()) ? it->second : canon_name(ntok);
                        std::string full = scope_prefix + "." + nname;
                        int32_t nid = get_or_create_net(full);
                        nets[nid].wire_cap_ff = cval * c_scale_to_ff;
                        ++spef_nets_loaded;
                    }
                } else if (in_name_map && line.size() > 1 && std::isdigit((unsigned char)line[1])) {
                    std::istringstream iss(line);
                    std::string id_s, raw_n;
                    iss >> id_s;
                    std::getline(iss, raw_n);
                    name_map[id_s] = canon_name(raw_n);
                }
            }
        }
        return true;
    }

    static bool is_skip_cell(const std::string& ctype) {
        if (ctype.rfind("FILLER", 0) == 0 || ctype.rfind("TAPCELL", 0) == 0 ||
            ctype.rfind("DECAP", 0) == 0 || ctype.rfind("ANTENNA", 0) == 0 ||
            ctype.rfind("WELLTAP", 0) == 0 || ctype.rfind("ENDCAP", 0) == 0)
            return true;
        return false;
    }

    bool load_verilog(const std::string& scope_prefix, const std::string& v_path) {
        std::ifstream f(v_path);
        if (!f) {
            std::cerr << "[ERROR] Cannot open Verilog: " << v_path << "\n";
            return false;
        }
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        // Strip // and /* */ comments
        std::string clean;
        clean.reserve(content.size());
        for (size_t i = 0; i < content.size(); ++i) {
            if (content[i] == '/' && i + 1 < content.size() && content[i + 1] == '/') {
                while (i < content.size() && content[i] != '\n') ++i;
                clean.push_back('\n');
            } else if (content[i] == '/' && i + 1 < content.size() && content[i + 1] == '*') {
                i += 2;
                while (i + 1 < content.size() && !(content[i] == '*' && content[i + 1] == '/')) ++i;
                ++i;
            } else {
                clean.push_back(content[i]);
            }
        }

        // Split statements by ';'
        std::unordered_set<std::string> out_ports;
        std::unordered_set<std::string> clk_ports;
        std::vector<std::pair<std::string, std::string>> assigns;

        size_t pos = 0;
        while (pos < clean.size()) {
            size_t semi = clean.find(';', pos);
            if (semi == std::string::npos) break;
            std::string stmt = trim(clean.substr(pos, semi - pos));
            pos = semi + 1;
            if (stmt.empty()) continue;

            // Check first keyword
            size_t sp = 0;
            while (sp < stmt.size() && !std::isspace((unsigned char)stmt[sp]) && stmt[sp] != '(') ++sp;
            std::string kw = stmt.substr(0, sp);

            if (kw == "module" || kw == "endmodule" || kw == "wire" || kw == "reg" ||
                kw == "parameter" || kw == "localparam" || kw == "supply0" || kw == "supply1") {
                continue;
            }
            if (kw == "input" || kw == "output" || kw == "inout") {
                bool is_out = (kw == "output" || kw == "inout");
                // Parse optional [hi:lo] and signal list
                std::string rest = trim(stmt.substr(sp));
                // Skip optional "wire"
                if (rest.rfind("wire", 0) == 0 && rest.size() > 4 && std::isspace((unsigned char)rest[4])) {
                    rest = trim(rest.substr(4));
                }
                int hi = -1, lo = -1;
                if (!rest.empty() && rest[0] == '[') {
                    size_t rb = rest.find(']');
                    if (rb != std::string::npos) {
                        std::string rng = rest.substr(1, rb - 1);
                        size_t col = rng.find(':');
                        if (col != std::string::npos) {
                            hi = std::stoi(rng.substr(0, col));
                            lo = std::stoi(rng.substr(col + 1));
                        }
                        rest = trim(rest.substr(rb + 1));
                    }
                }
                std::stringstream ss(rest);
                std::string pname;
                while (std::getline(ss, pname, ',')) {
                    pname = canon_name(pname);
                    if (pname.empty()) continue;
                    if (hi >= 0 && lo >= 0) {
                        int a = std::min(lo, hi), b = std::max(lo, hi);
                        for (int k = a; k <= b; ++k) {
                            std::string full = scope_prefix + "." + pname + "[" + std::to_string(k) + "]";
                            if (is_out) out_ports.insert(full);
                        }
                    } else {
                        std::string full = scope_prefix + "." + pname;
                        if (is_out) out_ports.insert(full);
                        if (pname == "clk" || pname == "CLK") clk_ports.insert(full);
                    }
                }
                continue;
            }
            if (kw == "assign") {
                std::string rest = trim(stmt.substr(sp));
                size_t eq = rest.find('=');
                if (eq != std::string::npos) {
                    std::string lhs = canon_name(rest.substr(0, eq));
                    std::string rhs = canon_name(rest.substr(eq + 1));
                    assigns.push_back({lhs, rhs});
                }
                continue;
            }

            // Otherwise: cell instance `CELL_TYPE INST_NAME ( .PIN(net), ... )`
            size_t lp = stmt.find('(', sp);
            if (lp == std::string::npos) continue;
            std::string ctype = kw;
            std::string iname = canon_name(stmt.substr(sp, lp - sp));
            if (iname.empty() || is_skip_cell(ctype)) continue;

            const LibCell* lc = lib_db.find_cell(ctype);
            if (!lc) {
                // Likely hierarchical sub-macro (e.g. u_ctrl, u_lane_0, SRAM) - skip cleanly
                if (ctype.find("_ASAP7_") != std::string::npos || ctype.find("_CUST") != std::string::npos) {
                    ++missing_lib_cells;
                }
                continue;
            }

            CellInst ci;
            ci.full_name = scope_prefix + "." + iname;
            ci.lib = lc;
            ci.pin_nets.assign(lc->pins.size(), -1);
            ci.pin_vals.assign(lc->pins.size(), 2);
            ci.pin_slew_r.assign(lc->pins.size(), default_slew_ps);
            ci.pin_slew_f.assign(lc->pins.size(), default_slew_ps);

            int32_t cid = (int32_t)cells.size();

            // Parse `.PIN(NET)` connections inside (...)
            size_t rp = stmt.rfind(')');
            if (rp != std::string::npos && rp > lp) {
                std::string plist = stmt.substr(lp + 1, rp - lp - 1);
                size_t p = 0;
                while (p < plist.size()) {
                    size_t dot = plist.find('.', p);
                    if (dot == std::string::npos) break;
                    size_t plp = plist.find('(', dot + 1);
                    if (plp == std::string::npos) break;
                    std::string pname = trim(plist.substr(dot + 1, plp - dot - 1));
                    int depth = 1;
                    size_t q = plp + 1;
                    while (q < plist.size() && depth > 0) {
                        if (plist[q] == '(') ++depth;
                        else if (plist[q] == ')') --depth;
                        ++q;
                    }
                    std::string expr = trim(plist.substr(plp + 1, q - plp - 2));
                    p = q;
                    if (expr.empty()) continue;

                    auto bind_pin_expr = [&](int pidx, const std::string& single_expr) {
                        std::string se = trim(single_expr);
                        if (se.empty()) return;
                        int32_t nid = -1;
                        if (se == "1'b0" || se == "1'B0") {
                            nid = const0_net;
                            ci.pin_vals[pidx] = 0;
                        } else if (se == "1'b1" || se == "1'B1") {
                            nid = const1_net;
                            ci.pin_vals[pidx] = 1;
                        } else {
                            std::string cn = canon_name(se);
                            nid = get_or_create_net(scope_prefix + "." + cn);
                        }
                        ci.pin_nets[pidx] = nid;
                        if (lc->pins[pidx].is_output) {
                            nets[nid].driver_cell = cid;
                            nets[nid].driver_pin = (int16_t)pidx;
                        } else {
                            nets[nid].sinks.push_back({cid, (int16_t)pidx, false});
                        }
                    };

                    auto pit = lc->pin_map.find(pname);
                    if (pit != lc->pin_map.end()) {
                        bind_pin_expr(pit->second, expr);
                        continue;
                    }
                    auto bit = lc->bus_map.find(pname);
                    if (bit != lc->bus_map.end()) {
                        const LibBusInfo& bi = lc->buses[bit->second];
                        int bstep = (bi.bit_from >= bi.bit_to) ? -1 : 1;
                        int width = std::abs(bi.bit_from - bi.bit_to) + 1;
                        std::vector<std::string> elems;
                        if (expr.front() == '{' && expr.back() == '}') {
                            // Concatenation {msb_elem, ..., lsb_elem}
                            std::string inner = expr.substr(1, expr.size() - 2);
                            std::stringstream css(inner);
                            std::string tok;
                            while (std::getline(css, tok, ',')) {
                                tok = trim(tok);
                                if (tok.empty()) continue;
                                // Handle bit-range slice like sig[7:0]
                                size_t lb = tok.rfind('[');
                                size_t rb = tok.rfind(']');
                                size_t col = (lb != std::string::npos) ? tok.find(':', lb) : std::string::npos;
                                if (lb != std::string::npos && rb != std::string::npos && col != std::string::npos && col < rb) {
                                    std::string base = trim(tok.substr(0, lb));
                                    int s_hi = std::stoi(tok.substr(lb + 1, col - lb - 1));
                                    int s_lo = std::stoi(tok.substr(col + 1, rb - col - 1));
                                    int sstep = (s_hi >= s_lo) ? -1 : 1;
                                    for (int k = s_hi; ; k += sstep) {
                                        elems.push_back(base + "[" + std::to_string(k) + "]");
                                        if (k == s_lo) break;
                                    }
                                } else {
                                    elems.push_back(tok);
                                }
                            }
                        } else {
                            // Single bus expression: sig or sig[hi:lo]
                            size_t lb = expr.rfind('[');
                            size_t rb = expr.rfind(']');
                            size_t col = (lb != std::string::npos) ? expr.find(':', lb) : std::string::npos;
                            if (lb != std::string::npos && rb != std::string::npos && col != std::string::npos && col < rb) {
                                std::string base = trim(expr.substr(0, lb));
                                int s_hi = std::stoi(expr.substr(lb + 1, col - lb - 1));
                                int s_lo = std::stoi(expr.substr(col + 1, rb - col - 1));
                                int sstep = (s_hi >= s_lo) ? -1 : 1;
                                for (int k = s_hi; ; k += sstep) {
                                    elems.push_back(base + "[" + std::to_string(k) + "]");
                                    if (k == s_lo) break;
                                }
                            } else {
                                int cur = bi.bit_from;
                                for (int k = 0; k < width; ++k) {
                                    elems.push_back(expr + "[" + std::to_string(cur) + "]");
                                    cur += bstep;
                                }
                            }
                        }
                        int cur = bi.bit_from;
                        for (int k = 0; k < width && k < (int)elems.size(); ++k) {
                            auto bpit = lc->pin_map.find(bi.name + "[" + std::to_string(cur) + "]");
                            if (bpit != lc->pin_map.end()) bind_pin_expr(bpit->second, elems[k]);
                            cur += bstep;
                        }
                    }
                }
            }
            cell_map[ci.full_name] = cid;
            cells.push_back(std::move(ci));
        }

        // Apply assign aliases (wire cap inheritance if needed)
        for (const auto& ar : assigns) {
            std::string lhs_f = scope_prefix + "." + ar.first;
            std::string rhs_f = scope_prefix + "." + ar.second;
            if (out_ports.count(lhs_f)) out_ports.insert(rhs_f);
        }

        for (const auto& op : out_ports) {
            auto it = net_map.find(op);
            if (it != net_map.end()) nets[it->second].is_primary_output = true;
        }
        for (const auto& cp : clk_ports) {
            auto it = net_map.find(cp);
            if (it != net_map.end()) nets[it->second].is_clock = true;
        }
        return true;
    }

    bool load_slews(const std::string& scope_prefix, const std::string& slew_path) {
        if (slew_path.empty()) return true;
        std::ifstream f(slew_path);
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string pin_full;
            double sr = default_slew_ps, sf = default_slew_ps;
            if (!(iss >> pin_full >> sr >> sf)) continue;
            // Format: inst_name/pin_name (last '/' separates inst and pin)
            size_t sl = pin_full.rfind('/');
            if (sl == std::string::npos) continue;
            std::string iname = canon_name(pin_full.substr(0, sl));
            std::string pname = pin_full.substr(sl + 1);
            auto cit = cell_map.find(scope_prefix + "." + iname);
            if (cit == cell_map.end()) continue;
            CellInst& ci = cells[cit->second];
            auto pit = ci.lib->pin_map.find(pname);
            if (pit == ci.lib->pin_map.end()) continue;
            if (sr > 0.0 && std::isfinite(sr)) ci.pin_slew_r[pit->second] = sr;
            if (sf > 0.0 && std::isfinite(sf)) ci.pin_slew_f[pit->second] = sf;
            ++slews_loaded;
        }
        return true;
    }

    void finalize_graph(const std::unordered_set<std::string>& inst_filter) {
        // 1. Apply optional instance filter (for Exp 2 ch=10 cone cross-validation)
        bool has_filter = !inst_filter.empty();
        if (has_filter) {
            for (auto& c : cells) {
                // Match either full_name or leaf name after first '.'
                size_t dot = c.full_name.find('.');
                std::string leaf = (dot != std::string::npos) ? c.full_name.substr(dot + 1) : c.full_name;
                c.in_filter = (inst_filter.count(c.full_name) > 0 || inst_filter.count(leaf) > 0);
            }
            for (auto& n : nets) {
                if (n.driver_cell >= 0) {
                    n.in_filter = cells[n.driver_cell].in_filter;
                } else {
                    // Primary input: include if any sink is in_filter
                    bool any = false;
                    for (const auto& s : n.sinks) {
                        if (cells[s.cell_id].in_filter) { any = true; break; }
                    }
                    n.in_filter = any;
                }
            }
        }

        // 2. Compute exact per-net total capacitance: C_spef + sum(receiver C_pin) + primary output load
        for (auto& n : nets) {
            double cr = n.wire_cap_ff;
            double cf = n.wire_cap_ff;
            if (n.wire_cap_ff > 0.0) ++spef_nets_matched;
            for (const auto& s : n.sinks) {
                if (has_filter && !cells[s.cell_id].in_filter) continue;
                const LibPin& lp = cells[s.cell_id].lib->pins[s.pin_idx];
                cr += lp.rise_cap_ff;
                cf += lp.fall_cap_ff;
            }
            if (n.is_primary_output) {
                cr += output_load_ff;
                cf += output_load_ff;
            }
            n.c_rise_ff = cr;
            n.c_fall_ff = cf;
        }

        // 3. Propagate clock-tree flags from clk ports & sequential CLK pins through buffers/inverters
        std::vector<int32_t> q;
        for (int32_t i = 0; i < (int32_t)nets.size(); ++i) {
            if (nets[i].is_clock) q.push_back(i);
            for (const auto& s : nets[i].sinks) {
                if (cells[s.cell_id].lib->pins[s.pin_idx].is_clock) {
                    if (!nets[i].is_clock) {
                        nets[i].is_clock = true;
                        q.push_back(i);
                    }
                }
            }
        }
        // Forward BFS through BUF/INV
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int32_t nid = q[qi];
            for (const auto& s : nets[nid].sinks) {
                CellInst& c = cells[s.cell_id];
                if (c.lib->is_buf_or_inv) {
                    c.is_clock_buf = true;
                    for (int pi = 0; pi < (int)c.lib->pins.size(); ++pi) {
                        if (c.lib->pins[pi].is_output && c.pin_nets[pi] >= 0) {
                            int32_t onet = c.pin_nets[pi];
                            if (!nets[onet].is_clock) {
                                nets[onet].is_clock = true;
                                q.push_back(onet);
                            }
                        }
                    }
                }
            }
            // Backward through BUF/INV drivers too (in case clk root had a different port name)
            if (nets[nid].driver_cell >= 0) {
                CellInst& dc = cells[nets[nid].driver_cell];
                if (dc.lib->is_buf_or_inv) {
                    dc.is_clock_buf = true;
                    for (int pi = 0; pi < (int)dc.lib->pins.size(); ++pi) {
                        if (!dc.lib->pins[pi].is_output && dc.pin_nets[pi] >= 0) {
                            int32_t inet = dc.pin_nets[pi];
                            if (!nets[inet].is_clock) {
                                nets[inet].is_clock = true;
                                q.push_back(inet);
                            }
                        }
                    }
                }
            }
        }
        // Mark native ICG cells as clock-tree buffers & initialize cell leakage caches
        for (auto& c : cells) {
            if (c.lib->is_icg) c.is_clock_buf = true;
            c.cur_leak_pw = c.compute_leak_pw();
        }
    }
};

// ============================================================================
// Streaming VCD Replay & Power Accumulator
// ============================================================================
struct CycleStats {
    double e_sw_fj = 0.0;
    double e_int_comb_fj = 0.0;
    double e_int_seq_fj = 0.0;
    double e_int_clk_fj = 0.0;
    double e_macro_dyn_fj = 0.0;
    double e_sw_clk_fj = 0.0;
    double e_leak_fj = 0.0;
    double e_glitch_fj = 0.0;
    uint64_t n_transitions = 0;
    uint64_t n_clk_transitions = 0;
    uint64_t n_glitch_transitions = 0;
};

struct VcdTarget {
    int32_t net_id;
    int16_t bit_idx; // -1 for scalar, >=0 for vector LSB-indexed bit (0 = rightmost)
};

class VcdPowerEngine {
public:
    Design& d;
    double vdd = 0.70;
    double tclk_ps = 500.0;
    double tstart_ps = 0.0;
    double tend_ps = 1e18;
    double bin_ps = 50.0;
    double stdcell_leak_scale = 1.0; // Applies ONLY to !is_macro (preserves exact native 55C/90C BSIM4 SRAM leakage)
    double stdcell_leak_scale_lvt = 1.0;
    double stdcell_leak_scale_slvt = 1.0;
    double stdcell_leak_scale_rvt = 1.0;
    bool sram_ce_gating = true;      // CE-gated SRAM/ROM array energy on clk rise
    std::string vcd_root_strip; // auto-detected prefix before "dut."

    std::vector<CycleStats> cycles;
    std::vector<double> bin_e_dyn_fj;
    std::vector<double> bin_e_leak_fj;

    // Glitch tracking for current active cycle
    int32_t cur_cyc = -1;
    std::vector<int32_t> cyc_touched_nets;

    uint64_t vcd_events_total = 0;
    uint64_t vcd_events_in_window = 0;
    uint32_t vcd_matched_nets = 0;
    double vcd_max_time_ps = 0.0;
    double timescale_ps = 1.0;

    // Breakdown totals (windowed)
    double tot_e_sw_fj = 0.0;
    double tot_e_sw_clk_fj = 0.0;
    double tot_e_int_comb_fj = 0.0;
    double tot_e_int_seq_fj = 0.0;
    double tot_e_int_clk_fj = 0.0;
    double tot_e_macro_dyn_fj = 0.0;
    double tot_e_leak_fj = 0.0;
    double tot_e_macro_leak_fj = 0.0;
    double tot_e_lvt_leak_fj = 0.0;
    double tot_e_slvt_leak_fj = 0.0;
    double tot_e_rvt_leak_fj = 0.0;
    double tot_e_glitch_fj = 0.0;
    uint64_t tot_transitions = 0;
    uint64_t tot_clk_transitions = 0;
    uint64_t tot_glitch_transitions = 0;
    uint64_t sram_active_accesses = 0;
    uint64_t sram_idle_clk_edges = 0;

    explicit VcdPowerEngine(Design& design) : d(design) {}

    void init_bins() {
        if (tend_ps > tstart_ps && tend_ps < 1e17) {
            int n_cyc = (int)std::ceil((tend_ps - tstart_ps) / tclk_ps);
            if (n_cyc < 1) n_cyc = 1;
            cycles.assign(n_cyc, CycleStats{});
            int n_bins = (int)std::ceil((tend_ps - tstart_ps) / bin_ps);
            if (n_bins < 1) n_bins = 1;
            if (n_bins > 2000000) n_bins = 2000000;
            bin_e_dyn_fj.assign(n_bins, 0.0);
            bin_e_leak_fj.assign(n_bins, 0.0);
        }
        for (auto& c : d.cells) {
            c.last_leak_t_ps = 0.0;
            c.cur_leak_pw = c.compute_leak_pw();
        }
    }

    inline void ensure_cycle(int32_t c) {
        if (c >= (int32_t)cycles.size()) cycles.resize(c + 1);
    }

    void flush_cycle_glitches() {
        if (cur_cyc < 0) {
            cyc_touched_nets.clear();
            return;
        }
        ensure_cycle(cur_cyc);
        for (int32_t nid : cyc_touched_nets) {
            Net& n = d.nets[nid];
            int k = n.cyc_toggles;
            if (!n.is_clock && k >= 2) {
                // Even k: net returned to initial value -> all k transitions are glitch!
                // Odd k: 1 functional transition + (k-1) glitch transitions!
                int glitch_k = (k % 2 == 0) ? k : (k - 1);
                double frac = (double)glitch_k / (double)k;
                double eg = n.cyc_e_total_fj * frac;
                cycles[cur_cyc].e_glitch_fj += eg;
                cycles[cur_cyc].n_glitch_transitions += (uint64_t)glitch_k;
                tot_e_glitch_fj += eg;
                tot_glitch_transitions += (uint64_t)glitch_k;
            }
            n.cyc_toggles = 0;
            n.cyc_e_total_fj = 0.0;
            n.cyc_e_sw_fj = 0.0;
            n.cyc_e_int_fj = 0.0;
        }
        cyc_touched_nets.clear();
    }

    inline double leak_scale_for(const LibCell* lib) const {
        if (!lib || lib->is_macro) return 1.0;
        if (lib->vt_class == 1) return stdcell_leak_scale_lvt;
        if (lib->vt_class == 2) return stdcell_leak_scale_slvt;
        if (lib->vt_class == 3) return stdcell_leak_scale_rvt;
        return stdcell_leak_scale;
    }

    inline void integrate_cell_leak(CellInst& c, double t_now_ps) {
        if (!c.in_filter) {
            c.last_leak_t_ps = t_now_ps;
            return;
        }
        double t0 = std::max(c.last_leak_t_ps, tstart_ps);
        double t1 = std::min(t_now_ps, tend_ps);
        if (t1 > t0) {
            double dt_ps = t1 - t0;
            double scale = leak_scale_for(c.lib);
            double eff_leak_pw = c.cur_leak_pw * scale;
            double e_fj = eff_leak_pw * dt_ps * 1e-9; // 1 pW * 1 ps = 1e-9 fJ
            tot_e_leak_fj += e_fj;
            if (c.lib->is_macro) tot_e_macro_leak_fj += e_fj;
            else if (c.lib->vt_class == 1) tot_e_lvt_leak_fj += e_fj;
            else if (c.lib->vt_class == 2) tot_e_slvt_leak_fj += e_fj;
            else if (c.lib->vt_class == 3) tot_e_rvt_leak_fj += e_fj;
            // Attribute leakage across spanned cycles
            int32_t c0 = (int32_t)std::floor((t0 - tstart_ps) / tclk_ps);
            int32_t c1 = (int32_t)std::floor((t1 - 1e-9 - tstart_ps) / tclk_ps);
            if (c0 < 0) c0 = 0;
            if (c1 < c0) c1 = c0;
            if (c0 == c1) {
                ensure_cycle(c0);
                cycles[c0].e_leak_fj += e_fj;
            } else {
                ensure_cycle(c1);
                for (int32_t ci = c0; ci <= c1; ++ci) {
                    double a = std::max(t0, tstart_ps + ci * tclk_ps);
                    double b = std::min(t1, tstart_ps + (ci + 1) * tclk_ps);
                    if (b > a) cycles[ci].e_leak_fj += eff_leak_pw * (b - a) * 1e-9;
                }
            }
        }
        c.last_leak_t_ps = t_now_ps;
    }

    static inline uint8_t char_to_val(char c) {
        if (c == '0') return 0;
        if (c == '1') return 1;
        if (c == 'z' || c == 'Z') return 3;
        return 2;
    }

    double eval_output_internal_power(const CellInst& ci, int16_t out_pin_idx,
                                      bool is_rise, double c_load_ff, double t_ps) const {
        const LibPin& lp = ci.lib->pins[out_pin_idx];
        if (lp.ip_entries.empty()) return 0.0;

        // Determine causal related_pin (most recently transitioned input pin)
        int16_t best_rel = -1;
        double best_dt = 1e30;
        if (ci.lib->is_seq) {
            for (int pi = 0; pi < (int)ci.lib->pins.size(); ++pi) {
                if (ci.lib->pins[pi].is_clock) {
                    best_rel = (int16_t)pi;
                    break;
                }
            }
        }
        if (best_rel < 0) {
            for (int pi = 0; pi < (int)ci.lib->pins.size(); ++pi) {
                if (ci.lib->pins[pi].is_output) continue;
                int32_t nid = ci.pin_nets[pi];
                if (nid < 0) continue;
                double dt = t_ps - d.nets[nid].last_change_ps;
                if (dt >= 0.0 && dt < best_dt) {
                    best_dt = dt;
                    best_rel = (int16_t)pi;
                }
            }
        }

        // 1) Try exact related_pin + matching when
        const InternalPowerEntry* fallback_rel = nullptr;
        const InternalPowerEntry* fallback_any = nullptr;
        for (const auto& ip : lp.ip_entries) {
            const PowerTable& tbl = is_rise ? ip.rise_power : ip.fall_power;
            if (!tbl.valid) continue;
            if (!fallback_any) fallback_any = &ip;
            if (ip.related_pin_idx == best_rel) {
                if (ip.has_when) {
                    if (ip.when_expr.eval(ci.pin_vals) == 1) {
                        double sl = (best_rel >= 0) ? (is_rise ? ci.pin_slew_f[best_rel] : ci.pin_slew_r[best_rel]) : d.default_slew_ps;
                        return tbl.lookup(sl, c_load_ff);
                    }
                } else {
                    fallback_rel = &ip;
                }
            }
        }
        const InternalPowerEntry* chosen = fallback_rel ? fallback_rel : fallback_any;
        if (!chosen) return 0.0;
        int16_t ridx = (chosen->related_pin_idx >= 0) ? chosen->related_pin_idx : best_rel;
        double sl = (ridx >= 0) ? 0.5 * (ci.pin_slew_r[ridx] + ci.pin_slew_f[ridx]) : d.default_slew_ps;
        const PowerTable& tbl = is_rise ? chosen->rise_power : chosen->fall_power;
        return tbl.lookup(sl, c_load_ff);
    }

    double eval_input_passive_power(const CellInst& ci, int16_t in_pin_idx, bool is_rise) const {
        const LibPin& lp = ci.lib->pins[in_pin_idx];
        if (lp.ip_entries.empty()) return 0.0;
        double sl = is_rise ? ci.pin_slew_r[in_pin_idx] : ci.pin_slew_f[in_pin_idx];
        const InternalPowerEntry* fallback = nullptr;
        for (const auto& ip : lp.ip_entries) {
            const PowerTable& tbl = is_rise ? ip.rise_power : ip.fall_power;
            if (!tbl.valid) continue;
            if (ip.has_when) {
                if (ip.when_expr.eval(ci.pin_vals) == 1) return tbl.lookup(sl, 0.0);
            } else {
                fallback = &ip;
            }
        }
        if (fallback) {
            const PowerTable& tbl = is_rise ? fallback->rise_power : fallback->fall_power;
            return tbl.lookup(sl, 0.0);
        }
        return 0.0;
    }

    void handle_net_change(int32_t nid, uint8_t new_val, double t_ps) {
        Net& n = d.nets[nid];
        uint8_t old_val = n.val;
        if (old_val == new_val) return;
        ++vcd_events_total;

        // 1. Flush leakage on driver & sinks BEFORE pin state updates
        if (n.driver_cell >= 0) {
            integrate_cell_leak(d.cells[n.driver_cell], t_ps);
        }
        for (const auto& s : n.sinks) {
            integrate_cell_leak(d.cells[s.cell_id], t_ps);
        }

        // 2. Dynamic energy if inside analysis window and clean 0<->1 transition
        bool clean_toggle = (old_val <= 1 && new_val <= 1);
        if (clean_toggle && t_ps >= tstart_ps && t_ps < tend_ps) {
            ++vcd_events_in_window;
            bool is_rise = (new_val == 1);
            int32_t cyc = (int32_t)std::floor((t_ps - tstart_ps) / tclk_ps);
            if (cyc != cur_cyc) {
                flush_cycle_glitches();
                cur_cyc = cyc;
            }
            ensure_cycle(cyc);

            double e_sw = 0.0;
            double e_int_out = 0.0;
            double e_int_in_clk = 0.0;
            double e_int_in_seq = 0.0;
            double e_int_in_comb = 0.0;
            double e_int_in_macro = 0.0;

            if (n.in_filter) {
                double c_eff = is_rise ? n.c_rise_ff : n.c_fall_ff;
                e_sw = 0.5 * c_eff * vdd * vdd; // fJ
                tot_e_sw_fj += e_sw;
                cycles[cyc].e_sw_fj += e_sw;
                if (n.is_clock) {
                    tot_e_sw_clk_fj += e_sw;
                    cycles[cyc].e_sw_clk_fj += e_sw;
                }
                ++n.total_toggles;
                ++tot_transitions;
                ++cycles[cyc].n_transitions;
                if (n.is_clock) {
                    ++tot_clk_transitions;
                    ++cycles[cyc].n_clk_transitions;
                }

                // Driver cell output internal power
                if (n.driver_cell >= 0 && d.cells[n.driver_cell].in_filter) {
                    const CellInst& dc = d.cells[n.driver_cell];
                    e_int_out = eval_output_internal_power(dc, n.driver_pin, is_rise, c_eff, t_ps);
                    if (dc.is_clock_buf || n.is_clock) {
                        tot_e_int_clk_fj += e_int_out;
                        cycles[cyc].e_int_clk_fj += e_int_out;
                    } else if (dc.lib->is_seq) {
                        tot_e_int_seq_fj += e_int_out;
                        cycles[cyc].e_int_seq_fj += e_int_out;
                    } else {
                        tot_e_int_comb_fj += e_int_out;
                        cycles[cyc].e_int_comb_fj += e_int_out;
                    }
                }
            }

            // Receiver cells input passive internal power (e.g. CLK, D on DFF/TCFF, SRAM/ROM/AVFS macros)
            for (const auto& s : n.sinks) {
                const CellInst& sc = d.cells[s.cell_id];
                if (!sc.in_filter) continue;
                const LibPin& lp = sc.lib->pins[s.pin_idx];
                if (!lp.ip_entries.empty()) {
                    double ep = 0.0;
                    if (sc.lib->is_macro) {
                        if (is_rise && lp.is_clock && sram_ce_gating && sc.lib->ce_pin_idx >= 0 &&
                            sc.pin_nets[sc.lib->ce_pin_idx] >= 0) {
                            uint8_t cev = sc.pin_vals[sc.lib->ce_pin_idx];
                            bool active = sc.lib->ce_active_low ? (cev == 0) : (cev == 1);
                            if (active) {
                                ep = eval_input_passive_power(sc, s.pin_idx, true);
                                ++sram_active_accesses;
                            } else {
                                // Standby clock-pin buffer energy when macro CE is deasserted
                                ep = eval_input_passive_power(sc, s.pin_idx, false);
                                ++sram_idle_clk_edges;
                            }
                        } else {
                            ep = eval_input_passive_power(sc, s.pin_idx, is_rise);
                            if (is_rise && lp.is_clock) ++sram_active_accesses;
                        }
                        e_int_in_macro += ep;
                    } else {
                        ep = eval_input_passive_power(sc, s.pin_idx, is_rise);
                        if (lp.is_clock || sc.is_clock_buf) {
                            e_int_in_clk += ep;
                        } else if (sc.lib->is_seq) {
                            e_int_in_seq += ep;
                        } else {
                            e_int_in_comb += ep;
                        }
                    }
                }
            }
            tot_e_int_clk_fj += e_int_in_clk;
            tot_e_int_seq_fj += e_int_in_seq;
            tot_e_int_comb_fj += e_int_in_comb;
            tot_e_macro_dyn_fj += e_int_in_macro;
            cycles[cyc].e_int_clk_fj += e_int_in_clk;
            cycles[cyc].e_int_seq_fj += e_int_in_seq;
            cycles[cyc].e_int_comb_fj += e_int_in_comb;
            cycles[cyc].e_macro_dyn_fj += e_int_in_macro;

            double e_tot_ev = e_sw + e_int_out + e_int_in_clk + e_int_in_seq + e_int_in_comb + e_int_in_macro;

            // Fine time-bin accumulation
            if (!bin_e_dyn_fj.empty()) {
                size_t bi = (size_t)std::floor((t_ps - tstart_ps) / bin_ps);
                if (bi < bin_e_dyn_fj.size()) bin_e_dyn_fj[bi] += e_tot_ev;
            }

            // Track per-cycle hazard/glitch on non-clock nets
            if (n.in_filter && !n.is_clock) {
                if (n.last_cyc_touched != cyc) {
                    n.last_cyc_touched = cyc;
                    n.cyc_toggles = 0;
                    n.cyc_e_total_fj = 0.0;
                    n.cyc_e_sw_fj = 0.0;
                    n.cyc_e_int_fj = 0.0;
                    cyc_touched_nets.push_back(nid);
                }
                ++n.cyc_toggles;
                n.cyc_e_total_fj += (e_sw + e_int_out + e_int_in_seq + e_int_in_comb);
                n.cyc_e_sw_fj += e_sw;
                n.cyc_e_int_fj += (e_int_out + e_int_in_seq + e_int_in_comb);
            }
        }

        // 3. Commit new net state and recompute affected cells' live leakage
        n.val = new_val;
        if (clean_toggle) n.last_change_ps = t_ps;
        if (n.driver_cell >= 0) {
            CellInst& dc = d.cells[n.driver_cell];
            dc.pin_vals[n.driver_pin] = new_val;
            dc.cur_leak_pw = dc.compute_leak_pw();
        }
        for (const auto& s : n.sinks) {
            CellInst& sc = d.cells[s.cell_id];
            sc.pin_vals[s.pin_idx] = new_val;
            sc.cur_leak_pw = sc.compute_leak_pw();
        }
    }

    bool replay_vcd(const std::string& vcd_path, const std::vector<std::string>& scope_prefixes) {
        std::istream* in = &std::cin;
        std::ifstream fin;
        if (vcd_path != "-") {
            fin.open(vcd_path, std::ios::binary);
            if (!fin) {
                std::cerr << "[ERROR] Cannot open VCD: " << vcd_path << "\n";
                return false;
            }
            in = &fin;
        }
        // Large I/O buffer for streaming multi-GB VCDs
        static std::vector<char> io_buf(1 << 20);
        if (vcd_path != "-") fin.rdbuf()->pubsetbuf(io_buf.data(), io_buf.size());

        std::unordered_map<std::string, std::vector<VcdTarget>> id_map;
        std::vector<std::string> scope_stack;
        std::unordered_set<std::string> known_roots;
        for (const auto& sp : scope_prefixes) {
            size_t dot = sp.find('.');
            known_roots.insert(dot == std::string::npos ? sp : sp.substr(0, dot));
        }

        auto make_scope_path = [&]() -> std::string {
            // Find the first element in scope_stack matching a known root (e.g. "dut")
            size_t start_idx = scope_stack.size();
            for (size_t i = 0; i < scope_stack.size(); ++i) {
                if (known_roots.count(scope_stack[i])) {
                    start_idx = i;
                    break;
                }
            }
            if (start_idx >= scope_stack.size()) return "";
            std::string p = scope_stack[start_idx];
            for (size_t i = start_idx + 1; i < scope_stack.size(); ++i) {
                p.push_back('.');
                p += scope_stack[i];
            }
            return p;
        };

        // ---- Phase 1: Parse VCD Header ----
        std::string line;
        bool in_timescale = false;
        while (std::getline(*in, line)) {
            std::string s = trim(line);
            if (s.empty()) continue;
            if (in_timescale) {
                if (s.find("$end") != std::string::npos) in_timescale = false;
                if (s.find("1ps") != std::string::npos) timescale_ps = 1.0;
                else if (s.find("10ps") != std::string::npos) timescale_ps = 10.0;
                else if (s.find("100ps") != std::string::npos) timescale_ps = 100.0;
                else if (s.find("1ns") != std::string::npos) timescale_ps = 1000.0;
                else if (s.find("1fs") != std::string::npos) timescale_ps = 1e-3;
                continue;
            }
            if (s.rfind("$timescale", 0) == 0) {
                if (s.find("1ps") != std::string::npos) timescale_ps = 1.0;
                else if (s.find("10ps") != std::string::npos) timescale_ps = 10.0;
                else if (s.find("1ns") != std::string::npos) timescale_ps = 1000.0;
                else if (s.find("1fs") != std::string::npos) timescale_ps = 1e-3;
                if (s.find("$end") == std::string::npos) in_timescale = true;
            } else if (s.rfind("$scope", 0) == 0) {
                std::istringstream iss(s);
                std::string kw, stype, sname;
                iss >> kw >> stype >> sname;
                if (!sname.empty()) scope_stack.push_back(sname);
            } else if (s.rfind("$upscope", 0) == 0) {
                if (!scope_stack.empty()) scope_stack.pop_back();
            } else if (s.rfind("$var", 0) == 0) {
                std::string cur_sp = make_scope_path();
                if (cur_sp.empty()) continue;
                // Format: $var wire <width> <id> <name> [<range>] $end
                std::istringstream iss(s);
                std::string kw, vtype, id_code, vname, extra;
                int width = 1;
                iss >> kw >> vtype >> width >> id_code >> vname;
                if (iss >> extra && extra != "$end") {
                    // Range token like [191:0] or [0]
                } else {
                    extra.clear();
                }
                std::string cn = canon_name(vname);
                if (width == 1) {
                    // Check if extra has [bit]
                    std::string full = cur_sp + "." + cn;
                    if (!extra.empty() && extra[0] == '[' && extra.find(':') == std::string::npos) {
                        full += extra;
                    }
                    auto it = d.net_map.find(full);
                    if (it != d.net_map.end()) {
                        int32_t nid = it->second;
                        if (!d.nets[nid].vcd_bound) {
                            d.nets[nid].vcd_bound = true;
                            ++vcd_matched_nets;
                            id_map[id_code].push_back({nid, -1});
                        }
                    }
                } else {
                    // Vector signal: parse [msb:lsb]
                    int msb = width - 1, lsb = 0;
                    std::string rng = extra;
                    if (rng.empty()) {
                        size_t lb = cn.rfind('[');
                        if (lb != std::string::npos) {
                            rng = cn.substr(lb);
                            cn = cn.substr(0, lb);
                        }
                    }
                    if (!rng.empty() && rng[0] == '[') {
                        size_t col = rng.find(':');
                        size_t rb = rng.find(']');
                        if (col != std::string::npos && rb != std::string::npos) {
                            msb = std::stoi(rng.substr(1, col - 1));
                            lsb = std::stoi(rng.substr(col + 1, rb - col - 1));
                        }
                    }
                    int step = (msb >= lsb) ? 1 : -1;
                    for (int k = 0; k < width; ++k) {
                        int bit_val = lsb + k * step; // k=0 is LSB (rightmost char in VCD vector!)
                        std::string full = cur_sp + "." + cn + "[" + std::to_string(bit_val) + "]";
                        auto it = d.net_map.find(full);
                        if (it != d.net_map.end()) {
                            int32_t nid = it->second;
                            if (!d.nets[nid].vcd_bound) {
                                d.nets[nid].vcd_bound = true;
                                ++vcd_matched_nets;
                                id_map[id_code].push_back({nid, (int16_t)k});
                            }
                        }
                    }
                }
            } else if (s.rfind("$enddefinitions", 0) == 0) {
                break;
            }
        }

        // ---- Phase 2: Stream Value Changes ----
        double cur_t_ps = 0.0;
        while (std::getline(*in, line)) {
            if (line.empty()) continue;
            // Trim trailing \r
            if (line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            char c0 = line[0];
            if (c0 == '#') {
                uint64_t ticks = std::strtoull(line.c_str() + 1, nullptr, 10);
                cur_t_ps = (double)ticks * timescale_ps;
                if (cur_t_ps > vcd_max_time_ps) vcd_max_time_ps = cur_t_ps;
                continue;
            }
            if (c0 == '$') {
                // $dumpvars, $end, $comment...
                continue;
            }
            if (c0 == '0' || c0 == '1' || c0 == 'x' || c0 == 'X' || c0 == 'z' || c0 == 'Z') {
                uint8_t v = char_to_val(c0);
                std::string id = line.substr(1);
                auto it = id_map.find(id);
                if (it != id_map.end()) {
                    for (const auto& tgt : it->second) {
                        handle_net_change(tgt.net_id, v, cur_t_ps);
                    }
                }
            } else if (c0 == 'b' || c0 == 'B') {
                size_t sp = line.find(' ', 1);
                if (sp == std::string::npos) continue;
                std::string id = line.substr(sp + 1);
                auto it = id_map.find(id);
                if (it != id_map.end()) {
                    size_t blen = sp - 1;
                    // VCD left-extends with '0' if MSB is '0'/'1', or with MSB if 'x'/'z'
                    char fill_ch = (blen > 0 && (line[1] == 'x' || line[1] == 'X' || line[1] == 'z' || line[1] == 'Z'))
                                       ? line[1]
                                       : '0';
                    uint8_t fill_v = char_to_val(fill_ch);
                    for (const auto& tgt : it->second) {
                        int k = (tgt.bit_idx < 0) ? 0 : (int)tgt.bit_idx;
                        uint8_t v = fill_v;
                        if (k < (int)blen) {
                            v = char_to_val(line[sp - 1 - k]);
                        }
                        handle_net_change(tgt.net_id, v, cur_t_ps);
                    }
                }
            }
        }

        // Flush final cycle glitches and final leakage up to effective tend_ps
        double eff_end = std::min(tend_ps, vcd_max_time_ps);
        if (tend_ps > 1e17) {
            tend_ps = vcd_max_time_ps;
            eff_end = vcd_max_time_ps;
        }
        flush_cycle_glitches();
        for (auto& c : d.cells) {
            integrate_cell_leak(c, eff_end);
        }
        return true;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    double vdd = 0.70;
    double tclk_ps = 500.0;
    double tstart_ps = 0.0;
    double tend_ps = 1e18;
    double bin_ps = 50.0;
    double default_slew_ps = 20.0;
    double output_load_ff = 12.0;
    double stdcell_leak_scale = 1.0;
    double stdcell_leak_scale_lvt = -1.0;
    double stdcell_leak_scale_slvt = -1.0;
    double stdcell_leak_scale_rvt = -1.0;
    bool sram_ce_gating = true;
    bool validate_libs = false;
    bool validate_design = false;
    bool strict_vt = false;
    std::string vt_override;
    std::vector<std::string> libs;
    std::vector<ScopeSpec> scopes;
    std::string vcd_path;
    std::string out_json;
    std::string out_cycles;
    std::string out_bins;
    std::string inst_filter_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--vdd") vdd = std::stod(next_val());
        else if (a == "--tclk-ps") tclk_ps = std::stod(next_val());
        else if (a == "--tstart-ps") tstart_ps = std::stod(next_val());
        else if (a == "--tend-ps") tend_ps = std::stod(next_val());
        else if (a == "--bin-ps") bin_ps = std::stod(next_val());
        else if (a == "--default-slew-ps") default_slew_ps = std::stod(next_val());
        else if (a == "--output-load-ff") output_load_ff = std::stod(next_val());
        else if (a == "--stdcell-leak-scale") stdcell_leak_scale = std::stod(next_val());
        else if (a == "--stdcell-leak-scale-lvt") stdcell_leak_scale_lvt = std::stod(next_val());
        else if (a == "--stdcell-leak-scale-slvt") stdcell_leak_scale_slvt = std::stod(next_val());
        else if (a == "--stdcell-leak-scale-rvt") stdcell_leak_scale_rvt = std::stod(next_val());
        else if (a == "--strict-vt") strict_vt = true;
        else if (a == "--no-sram-ce-gating") sram_ce_gating = false;
        else if (a == "--validate-libs") validate_libs = true;
        else if (a == "--validate-design") validate_design = true;
        else if (a == "--vt-override") vt_override = to_upper(next_val());
        else if (a == "--lib") libs.push_back(next_val());
        else if (a == "--vcd") vcd_path = next_val();
        else if (a == "--out-json") out_json = next_val();
        else if (a == "--out-cycles") out_cycles = next_val();
        else if (a == "--out-bins") out_bins = next_val();
        else if (a == "--inst-filter") inst_filter_path = next_val();
        else if (a == "--scope") {
            // Format: scope_prefix:netlist.v:design.spef[:slews.tsv]
            std::string spec = next_val();
            std::vector<std::string> parts;
            std::stringstream ss(spec);
            std::string tok;
            while (std::getline(ss, tok, ':')) parts.push_back(tok);
            if (parts.size() < 3) {
                std::cerr << "Bad --scope (need scope:v:spef[:slew]): " << spec << "\n";
                return 1;
            }
            ScopeSpec sc;
            sc.scope_prefix = parts[0];
            sc.verilog_path = parts[1];
            sc.spef_path = parts[2];
            if (parts.size() >= 4) sc.slew_path = parts[3];
            scopes.push_back(std::move(sc));
        } else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    if (libs.empty() || (!validate_libs && scopes.empty()) || (!validate_libs && !validate_design && vcd_path.empty())) {
        std::cerr << "Usage: vcd_timebased_power --vdd V --tclk-ps T --lib L ... --scope S:V:SPEF[:SLEW] ... --vcd FILE [--out-json J]\n"
                  << "   or: vcd_timebased_power --validate-libs --lib L ... [--out-json J]\n"
                  << "   or: vcd_timebased_power --validate-design --lib L ... --scope S:V:SPEF[:SLEW] ... [--out-json J]\n";
        return 1;
    }

    if (stdcell_leak_scale_lvt < 0.0) stdcell_leak_scale_lvt = stdcell_leak_scale;
    if (stdcell_leak_scale_slvt < 0.0) stdcell_leak_scale_slvt = stdcell_leak_scale;
    if (stdcell_leak_scale_rvt < 0.0) stdcell_leak_scale_rvt = stdcell_leak_scale;

    Design design;
    design.default_slew_ps = default_slew_ps;
    design.output_load_ff = output_load_ff;
    design.lib_db.vt_override = vt_override;
    design.lib_db.strict_vt = strict_vt;

    for (const auto& lp : libs) {
        if (!design.lib_db.load_lib(lp)) return 2;
    }

    if (validate_libs) {
        auto json_esc = [](const std::string& s) {
            std::string out;
            for (char c : s) {
                if (c == '"' || c == '\\') out.push_back('\\');
                out.push_back(c);
            }
            return out;
        };
        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n"
           << "  \"libs_loaded\": " << libs.size() << ",\n"
           << "  \"cells_loaded\": " << design.lib_db.cell_load_order.size() << ",\n"
           << "  \"n_warnings\": " << design.lib_db.warnings.size() << ",\n"
           << "  \"warnings\": [";
        for (size_t i = 0; i < design.lib_db.warnings.size(); ++i) {
            if (i) js << ", ";
            js << "\"" << json_esc(design.lib_db.warnings[i]) << "\"";
        }
        js << "],\n"
           << "  \"cells\": [\n";
        for (size_t i = 0; i < design.lib_db.cell_load_order.size(); ++i) {
            const LibCell& c = *design.lib_db.cells.at(design.lib_db.cell_load_order[i]);
            double clk_r = 0.0, clk_f = 0.0, clk_cap = 0.0, tot_in_cap = 0.0;
            for (const auto& p : c.pins) {
                if (!p.is_output) tot_in_cap += p.cap_ff;
                if (p.is_clock) {
                    clk_cap = p.cap_ff;
                    for (const auto& ip : p.ip_entries) {
                        if (ip.rise_power.valid) clk_r = ip.rise_power.lookup(default_slew_ps, 0.0);
                        if (ip.fall_power.valid) clk_f = ip.fall_power.lookup(default_slew_ps, 0.0);
                    }
                }
            }
            std::string ce_name = (c.ce_pin_idx >= 0) ? c.pins[c.ce_pin_idx].name : "";
            js << "    {\"name\": \"" << json_esc(c.name) << "\", "
               << "\"is_macro\": " << (c.is_macro ? "true" : "false") << ", "
               << "\"is_seq\": " << (c.is_seq ? "true" : "false") << ", "
               << "\"nom_voltage\": " << c.nom_voltage << ", "
               << "\"nom_temperature\": " << c.nom_temperature << ", "
               << "\"leakage_pw\": " << c.default_leakage_pw << ", "
               << "\"leakage_uw\": " << (c.default_leakage_pw * 1e-6) << ", "
               << "\"n_pins\": " << c.pins.size() << ", "
               << "\"n_buses\": " << c.buses.size() << ", "
               << "\"ce_pin\": \"" << json_esc(ce_name) << "\", "
               << "\"clk_rise_fj\": " << clk_r << ", "
               << "\"clk_fall_fj\": " << clk_f << ", "
               << "\"clk_total_fj\": " << (clk_r + clk_f) << ", "
               << "\"clk_cap_ff\": " << clk_cap << ", "
               << "\"total_input_cap_ff\": " << tot_in_cap << "}";
            if (i + 1 < design.lib_db.cell_load_order.size()) js << ",";
            js << "\n";
        }
        js << "  ]\n}\n";
        if (!out_json.empty()) {
            std::ofstream jf(out_json);
            jf << js.str();
        } else {
            std::cout << js.str();
        }
        return design.lib_db.warnings.empty() ? 0 : 1;
    }

    std::vector<std::string> scope_prefixes;
    for (const auto& sc : scopes) {
        scope_prefixes.push_back(sc.scope_prefix);
        if (!design.load_spef(sc.scope_prefix, sc.spef_path)) return 3;
        if (!design.load_verilog(sc.scope_prefix, sc.verilog_path)) return 4;
        if (!sc.slew_path.empty()) design.load_slews(sc.scope_prefix, sc.slew_path);
    }

    std::unordered_set<std::string> inst_filter;
    if (!inst_filter_path.empty()) {
        std::ifstream ff(inst_filter_path);
        std::string ln;
        while (std::getline(ff, ln)) {
            ln = canon_name(ln);
            if (!ln.empty()) inst_filter.insert(ln);
        }
    }
    design.finalize_graph(inst_filter);

    if (validate_design) {
        uint64_t n_cells_tot = 0, n_macro_cells = 0, n_seq_cells = 0, n_nets_tot = 0;
        uint64_t n_lvt_cells = 0, n_slvt_cells = 0, n_rvt_cells = 0;
        double tot_wire_pf = 0.0, tot_net_pf = 0.0, tot_leak_uw = 0.0, macro_leak_uw = 0.0;
        double lvt_leak_uw = 0.0, slvt_leak_uw = 0.0, rvt_leak_uw = 0.0;
        for (const auto& c : design.cells) {
            if (!c.in_filter) continue;
            ++n_cells_tot;
            if (c.lib->is_macro) ++n_macro_cells;
            if (c.lib->is_seq) ++n_seq_cells;
            double scale = c.lib->is_macro ? 1.0 :
                           (c.lib->vt_class == 1 ? stdcell_leak_scale_lvt :
                            c.lib->vt_class == 2 ? stdcell_leak_scale_slvt :
                            c.lib->vt_class == 3 ? stdcell_leak_scale_rvt : stdcell_leak_scale);
            double luw = c.cur_leak_pw * scale * 1e-6;
            tot_leak_uw += luw;
            if (c.lib->is_macro) macro_leak_uw += luw;
            else if (c.lib->vt_class == 1) { ++n_lvt_cells; lvt_leak_uw += luw; }
            else if (c.lib->vt_class == 2) { ++n_slvt_cells; slvt_leak_uw += luw; }
            else if (c.lib->vt_class == 3) { ++n_rvt_cells; rvt_leak_uw += luw; }
        }
        uint64_t n_vt_std = n_lvt_cells + n_slvt_cells + n_rvt_cells;
        double lvt_pct = (n_vt_std > 0) ? (100.0 * (double)n_lvt_cells / (double)n_vt_std) : 0.0;
        double slvt_pct = (n_vt_std > 0) ? (100.0 * (double)n_slvt_cells / (double)n_vt_std) : 0.0;
        double rvt_pct = (n_vt_std > 0) ? (100.0 * (double)n_rvt_cells / (double)n_vt_std) : 0.0;
        std::string power_vt_str = !vt_override.empty() ? vt_override :
                                   (n_lvt_cells > 0 && n_slvt_cells > 0) ? "MIXED_LVT_SLVT" :
                                   (n_slvt_cells > 0 && n_lvt_cells == 0) ? "SLVT" :
                                   (n_lvt_cells > 0 && n_slvt_cells == 0) ? "LVT" :
                                   (n_rvt_cells > 0) ? "RVT" : "UNKNOWN";
        for (const auto& n : design.nets) {
            if (!n.in_filter || n.full_name.rfind("__CONST", 0) == 0) continue;
            ++n_nets_tot;
            tot_wire_pf += n.wire_cap_ff * 1e-3;
            tot_net_pf += 0.5 * (n.c_rise_ff + n.c_fall_ff) * 1e-3;
        }
        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n"
           << "  \"cells_total\": " << n_cells_tot << ",\n"
           << "  \"cells_seq\": " << n_seq_cells << ",\n"
           << "  \"cells_macro\": " << n_macro_cells << ",\n"
           << "  \"lvt_cell_count\": " << n_lvt_cells << ",\n"
           << "  \"slvt_cell_count\": " << n_slvt_cells << ",\n"
           << "  \"rvt_cell_count\": " << n_rvt_cells << ",\n"
           << "  \"lvt_cell_pct\": " << lvt_pct << ",\n"
           << "  \"slvt_cell_pct\": " << slvt_pct << ",\n"
           << "  \"rvt_cell_pct\": " << rvt_pct << ",\n"
           << "  \"power_vt\": \"" << power_vt_str << "\",\n"
           << "  \"synthetic_vt_remap\": " << (!vt_override.empty() ? "true" : "false") << ",\n"
           << "  \"strict_vt\": " << (strict_vt ? "true" : "false") << ",\n"
           << "  \"nets_total\": " << n_nets_tot << ",\n"
           << "  \"spef_nets_loaded\": " << design.spef_nets_loaded << ",\n"
           << "  \"spef_nets_matched\": " << design.spef_nets_matched << ",\n"
           << "  \"slews_loaded\": " << design.slews_loaded << ",\n"
           << "  \"missing_lib_cells\": " << design.missing_lib_cells << ",\n"
           << "  \"lib_warnings\": " << design.lib_db.warnings.size() << ",\n"
           << "  \"vt_override\": \"" << vt_override << "\",\n"
           << "  \"stdcell_leak_scale\": " << stdcell_leak_scale << ",\n"
           << "  \"stdcell_leak_scale_lvt\": " << stdcell_leak_scale_lvt << ",\n"
           << "  \"stdcell_leak_scale_slvt\": " << stdcell_leak_scale_slvt << ",\n"
           << "  \"total_wire_cap_pf\": " << tot_wire_pf << ",\n"
           << "  \"total_net_cap_pf\": " << tot_net_pf << ",\n"
           << "  \"default_leak_uw\": " << tot_leak_uw << ",\n"
           << "  \"macro_leak_uw\": " << macro_leak_uw << ",\n"
           << "  \"lvt_leak_uw\": " << lvt_leak_uw << ",\n"
           << "  \"slvt_leak_uw\": " << slvt_leak_uw << "\n"
           << "}\n";
        if (!out_json.empty()) {
            std::ofstream jf(out_json);
            jf << js.str();
        } else {
            std::cout << js.str();
        }
        return (design.missing_lib_cells == 0 && design.lib_db.warnings.empty()) ? 0 : 1;
    }

    VcdPowerEngine eng(design);
    eng.vdd = vdd;
    eng.tclk_ps = tclk_ps;
    eng.tstart_ps = tstart_ps;
    eng.tend_ps = tend_ps;
    eng.bin_ps = bin_ps;
    eng.stdcell_leak_scale = stdcell_leak_scale;
    eng.stdcell_leak_scale_lvt = stdcell_leak_scale_lvt;
    eng.stdcell_leak_scale_slvt = stdcell_leak_scale_slvt;
    eng.stdcell_leak_scale_rvt = stdcell_leak_scale_rvt;
    eng.sram_ce_gating = sram_ce_gating;
    eng.init_bins();

    if (!eng.replay_vcd(vcd_path, scope_prefixes)) return 5;

    // Aggregate final metrics
    double eff_end_ps = std::min(eng.tend_ps, eng.vcd_max_time_ps);
    double window_ps = std::max(1.0, eff_end_ps - eng.tstart_ps);
    double n_cycles_eff = window_ps / tclk_ps;
    double tot_int_fj = eng.tot_e_int_comb_fj + eng.tot_e_int_seq_fj + eng.tot_e_int_clk_fj + eng.tot_e_macro_dyn_fj;
    double tot_dyn_fj = eng.tot_e_sw_fj + tot_int_fj;
    double tot_e_fj = tot_dyn_fj + eng.tot_e_leak_fj;

    // Power in mW: 1 fJ / 1 ps = 1e-15 J / 1e-12 s = 1e-3 W = 1 mW!
    double p_tot_mw = tot_e_fj / window_ps;
    double p_dyn_mw = tot_dyn_fj / window_ps;
    double p_sw_mw = eng.tot_e_sw_fj / window_ps;
    double p_int_mw = tot_int_fj / window_ps;
    double p_clk_mw = (eng.tot_e_sw_clk_fj + eng.tot_e_int_clk_fj) / window_ps;
    double p_macro_dyn_mw = eng.tot_e_macro_dyn_fj / window_ps;
    double p_leak_mw = eng.tot_e_leak_fj / window_ps;
    double p_macro_leak_uw = (eng.tot_e_macro_leak_fj / window_ps) * 1000.0;
    double p_lvt_leak_uw = (eng.tot_e_lvt_leak_fj / window_ps) * 1000.0;
    double p_slvt_leak_uw = (eng.tot_e_slvt_leak_fj / window_ps) * 1000.0;
    double p_glitch_mw = eng.tot_e_glitch_fj / window_ps;

    double e_tot_pj_cyc = (tot_e_fj / 1000.0) / n_cycles_eff;
    double e_dyn_pj_cyc = (tot_dyn_fj / 1000.0) / n_cycles_eff;
    double e_sw_pj_cyc = (eng.tot_e_sw_fj / 1000.0) / n_cycles_eff;
    double e_int_pj_cyc = (tot_int_fj / 1000.0) / n_cycles_eff;
    double e_clk_pj_cyc = ((eng.tot_e_sw_clk_fj + eng.tot_e_int_clk_fj) / 1000.0) / n_cycles_eff;
    double e_macro_dyn_pj_cyc = (eng.tot_e_macro_dyn_fj / 1000.0) / n_cycles_eff;
    double e_leak_pj_cyc = (eng.tot_e_leak_fj / 1000.0) / n_cycles_eff;
    double e_macro_leak_pj_cyc = (eng.tot_e_macro_leak_fj / 1000.0) / n_cycles_eff;
    double e_glitch_pj_cyc = (eng.tot_e_glitch_fj / 1000.0) / n_cycles_eff;

    double glitch_pct_of_dyn = (tot_dyn_fj > 0.0) ? (100.0 * eng.tot_e_glitch_fj / tot_dyn_fj) : 0.0;
    double glitch_pct_of_tot = (tot_e_fj > 0.0) ? (100.0 * eng.tot_e_glitch_fj / tot_e_fj) : 0.0;

    // Per-cycle peak power & PAPR (over complete cycles)
    int full_cycles = (int)std::floor(window_ps / tclk_ps);
    if (full_cycles > (int)eng.cycles.size()) full_cycles = (int)eng.cycles.size();
    double peak_cyc_mw = 0.0;
    double min_cyc_mw = 1e30;
    int peak_cyc_idx = 0;
    double sum_cyc_mw = 0.0;
    for (int ci = 0; ci < full_cycles; ++ci) {
        const auto& cs = eng.cycles[ci];
        double ce = cs.e_sw_fj + cs.e_int_comb_fj + cs.e_int_seq_fj + cs.e_int_clk_fj + cs.e_macro_dyn_fj + cs.e_leak_fj;
        double pmw = ce / tclk_ps;
        sum_cyc_mw += pmw;
        if (pmw > peak_cyc_mw) { peak_cyc_mw = pmw; peak_cyc_idx = ci; }
        if (pmw < min_cyc_mw) min_cyc_mw = pmw;
    }
    if (full_cycles == 0) min_cyc_mw = 0.0;
    double avg_cyc_mw = (full_cycles > 0) ? (sum_cyc_mw / full_cycles) : p_tot_mw;
    double papr = (avg_cyc_mw > 0.0) ? (peak_cyc_mw / avg_cyc_mw) : 1.0;

    // Peak sub-cycle I_dd(t) and di/dt
    double peak_bin_mw = 0.0;
    double peak_bin_ma = 0.0;
    double peak_didt_ma_per_ns = 0.0;
    double prev_ma = 0.0;
    for (size_t bi = 0; bi < eng.bin_e_dyn_fj.size(); ++bi) {
        double pmw = (eng.bin_e_dyn_fj[bi] / bin_ps) + p_leak_mw;
        double ma = pmw / vdd;
        if (pmw > peak_bin_mw) peak_bin_mw = pmw;
        if (ma > peak_bin_ma) peak_bin_ma = ma;
        if (bi > 0) {
            double didt = std::abs(ma - prev_ma) / (bin_ps * 1e-3); // mA / ns
            if (didt > peak_didt_ma_per_ns) peak_didt_ma_per_ns = didt;
        }
        prev_ma = ma;
    }

    // Count active filtered cells, nets, total wire/pin cap, VT breakdown, and effective toggle alpha
    uint64_t n_cells_active = 0, n_nets_active = 0, n_nets_nonclk = 0, n_nets_bound = 0;
    uint64_t n_lvt_active = 0, n_slvt_active = 0, n_rvt_active = 0;
    double total_wire_cap_pf = 0.0, total_net_cap_pf = 0.0;
    for (const auto& c : design.cells) {
        if (!c.in_filter) continue;
        ++n_cells_active;
        if (c.lib && !c.lib->is_macro) {
            if (c.lib->vt_class == 1) ++n_lvt_active;
            else if (c.lib->vt_class == 2) ++n_slvt_active;
            else if (c.lib->vt_class == 3) ++n_rvt_active;
        }
    }
    uint64_t n_vt_std_active = n_lvt_active + n_slvt_active + n_rvt_active;
    double lvt_cell_pct = (n_vt_std_active > 0) ? (100.0 * (double)n_lvt_active / (double)n_vt_std_active) : 0.0;
    double slvt_cell_pct = (n_vt_std_active > 0) ? (100.0 * (double)n_slvt_active / (double)n_vt_std_active) : 0.0;
    double rvt_cell_pct = (n_vt_std_active > 0) ? (100.0 * (double)n_rvt_active / (double)n_vt_std_active) : 0.0;
    std::string power_vt_str = !vt_override.empty() ? vt_override :
                               (n_lvt_active > 0 && n_slvt_active > 0) ? "MIXED_LVT_SLVT" :
                               (n_slvt_active > 0 && n_lvt_active == 0) ? "SLVT" :
                               (n_lvt_active > 0 && n_slvt_active == 0) ? "LVT" :
                               (n_rvt_active > 0) ? "RVT" : "UNKNOWN";
    for (const auto& n : design.nets) {
        if (!n.in_filter || n.full_name.rfind("__CONST", 0) == 0) continue;
        ++n_nets_active;
        if (!n.is_clock) ++n_nets_nonclk;
        if (n.vcd_bound) ++n_nets_bound;
        total_wire_cap_pf += n.wire_cap_ff * 1e-3;
        total_net_cap_pf += 0.5 * (n.c_rise_ff + n.c_fall_ff) * 1e-3;
    }
    double nonclk_trans = (double)(eng.tot_transitions - eng.tot_clk_transitions);
    double alpha_eff_nonclk = (n_nets_nonclk > 0 && n_cycles_eff > 0.0)
                                  ? (nonclk_trans / ((double)n_nets_nonclk * n_cycles_eff))
                                  : 0.0;
    double vcd_net_cov_pct = (n_nets_active > 0) ? (100.0 * (double)n_nets_bound / (double)n_nets_active) : 0.0;

    // Emit optional per-cycle CSV
    if (!out_cycles.empty()) {
        std::ofstream cf(out_cycles);
        cf << "cycle,t_ns,p_tot_mw,i_dd_ma,e_tot_pj,e_sw_pj,e_int_comb_pj,e_int_seq_pj,e_int_clk_pj,e_sw_clk_pj,e_leak_pj,e_glitch_pj,n_trans,n_glitch_trans\n";
        cf << std::fixed << std::setprecision(6);
        for (int ci = 0; ci < full_cycles; ++ci) {
            const auto& cs = eng.cycles[ci];
            double ce = cs.e_sw_fj + cs.e_int_comb_fj + cs.e_int_seq_fj + cs.e_int_clk_fj + cs.e_macro_dyn_fj + cs.e_leak_fj;
            double pmw = ce / tclk_ps;
            cf << ci << "," << ((tstart_ps + ci * tclk_ps) * 1e-3) << ","
               << pmw << "," << (pmw / vdd) << ","
               << (ce * 1e-3) << "," << (cs.e_sw_fj * 1e-3) << ","
               << (cs.e_int_comb_fj * 1e-3) << "," << (cs.e_int_seq_fj * 1e-3) << ","
               << (cs.e_int_clk_fj * 1e-3) << "," << (cs.e_sw_clk_fj * 1e-3) << ","
               << (cs.e_leak_fj * 1e-3) << "," << (cs.e_glitch_fj * 1e-3) << ","
               << cs.n_transitions << "," << cs.n_glitch_transitions << "\n";
        }
    }

    // Emit optional fine time-bin CSV
    if (!out_bins.empty()) {
        std::ofstream bf(out_bins);
        bf << "bin,t_ns,p_mw,i_dd_ma\n";
        bf << std::fixed << std::setprecision(6);
        for (size_t bi = 0; bi < eng.bin_e_dyn_fj.size(); ++bi) {
            double pmw = (eng.bin_e_dyn_fj[bi] / bin_ps) + p_leak_mw;
            bf << bi << "," << ((tstart_ps + bi * bin_ps) * 1e-3) << "," << pmw << "," << (pmw / vdd) << "\n";
        }
    }

    // Build JSON summary
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"vdd_v\": " << vdd << ",\n"
       << "  \"tclk_ps\": " << tclk_ps << ",\n"
       << "  \"freq_ghz\": " << (1000.0 / tclk_ps) << ",\n"
       << "  \"tstart_ps\": " << tstart_ps << ",\n"
       << "  \"tend_ps\": " << eff_end_ps << ",\n"
       << "  \"window_ps\": " << window_ps << ",\n"
       << "  \"n_cycles\": " << n_cycles_eff << ",\n"
       << "  \"full_cycles\": " << full_cycles << ",\n"
       << "  \"cells_active\": " << n_cells_active << ",\n"
       << "  \"nets_active\": " << n_nets_active << ",\n"
       << "  \"nets_vcd_bound\": " << n_nets_bound << ",\n"
       << "  \"vcd_net_coverage_pct\": " << vcd_net_cov_pct << ",\n"
       << "  \"spef_nets_loaded\": " << design.spef_nets_loaded << ",\n"
       << "  \"slews_loaded\": " << design.slews_loaded << ",\n"
       << "  \"missing_lib_cells\": " << design.missing_lib_cells << ",\n"
       << "  \"total_wire_cap_pf\": " << total_wire_cap_pf << ",\n"
       << "  \"total_net_cap_pf\": " << total_net_cap_pf << ",\n"
       << "  \"vcd_events_total\": " << eng.vcd_events_total << ",\n"
       << "  \"vcd_events_in_window\": " << eng.vcd_events_in_window << ",\n"
       << "  \"transitions_total\": " << eng.tot_transitions << ",\n"
       << "  \"transitions_clock\": " << eng.tot_clk_transitions << ",\n"
       << "  \"transitions_glitch\": " << eng.tot_glitch_transitions << ",\n"
       << "  \"alpha_eff_nonclk\": " << alpha_eff_nonclk << ",\n"
       << "  \"p_tot_mw\": " << p_tot_mw << ",\n"
       << "  \"p_dyn_mw\": " << p_dyn_mw << ",\n"
       << "  \"p_sw_mw\": " << p_sw_mw << ",\n"
       << "  \"p_int_mw\": " << p_int_mw << ",\n"
       << "  \"p_clk_mw\": " << p_clk_mw << ",\n"
       << "  \"p_macro_dyn_mw\": " << p_macro_dyn_mw << ",\n"
       << "  \"p_leak_mw\": " << p_leak_mw << ",\n"
       << "  \"p_leak_uw\": " << (p_leak_mw * 1000.0) << ",\n"
       << "  \"p_macro_leak_uw\": " << p_macro_leak_uw << ",\n"
       << "  \"p_lvt_leak_uw\": " << p_lvt_leak_uw << ",\n"
       << "  \"p_slvt_leak_uw\": " << p_slvt_leak_uw << ",\n"
       << "  \"lvt_cell_count\": " << n_lvt_active << ",\n"
       << "  \"slvt_cell_count\": " << n_slvt_active << ",\n"
       << "  \"rvt_cell_count\": " << n_rvt_active << ",\n"
       << "  \"lvt_cell_pct\": " << lvt_cell_pct << ",\n"
       << "  \"slvt_cell_pct\": " << slvt_cell_pct << ",\n"
       << "  \"rvt_cell_pct\": " << rvt_cell_pct << ",\n"
       << "  \"power_vt\": \"" << power_vt_str << "\",\n"
       << "  \"synthetic_vt_remap\": " << (!vt_override.empty() ? "true" : "false") << ",\n"
       << "  \"strict_vt\": " << (strict_vt ? "true" : "false") << ",\n"
       << "  \"p_glitch_mw\": " << p_glitch_mw << ",\n"
       << "  \"i_dd_avg_ma\": " << (p_tot_mw / vdd) << ",\n"
       << "  \"i_dd_peak_cyc_ma\": " << (peak_cyc_mw / vdd) << ",\n"
       << "  \"i_dd_peak_bin_ma\": " << peak_bin_ma << ",\n"
       << "  \"peak_didt_ma_per_ns\": " << peak_didt_ma_per_ns << ",\n"
       << "  \"p_peak_cyc_mw\": " << peak_cyc_mw << ",\n"
       << "  \"p_min_cyc_mw\": " << min_cyc_mw << ",\n"
       << "  \"peak_cyc_idx\": " << peak_cyc_idx << ",\n"
       << "  \"papr\": " << papr << ",\n"
       << "  \"e_tot_pj_per_cyc\": " << e_tot_pj_cyc << ",\n"
       << "  \"e_dyn_pj_per_cyc\": " << e_dyn_pj_cyc << ",\n"
       << "  \"e_sw_pj_per_cyc\": " << e_sw_pj_cyc << ",\n"
       << "  \"e_int_pj_per_cyc\": " << e_int_pj_cyc << ",\n"
       << "  \"e_int_comb_pj_per_cyc\": " << ((eng.tot_e_int_comb_fj * 1e-3) / n_cycles_eff) << ",\n"
       << "  \"e_int_seq_pj_per_cyc\": " << ((eng.tot_e_int_seq_fj * 1e-3) / n_cycles_eff) << ",\n"
       << "  \"e_int_clk_pj_per_cyc\": " << ((eng.tot_e_int_clk_fj * 1e-3) / n_cycles_eff) << ",\n"
       << "  \"e_sw_clk_pj_per_cyc\": " << ((eng.tot_e_sw_clk_fj * 1e-3) / n_cycles_eff) << ",\n"
       << "  \"e_clk_total_pj_per_cyc\": " << e_clk_pj_cyc << ",\n"
       << "  \"e_macro_dyn_pj_per_cyc\": " << e_macro_dyn_pj_cyc << ",\n"
       << "  \"e_leak_pj_per_cyc\": " << e_leak_pj_cyc << ",\n"
       << "  \"e_macro_leak_pj_per_cyc\": " << e_macro_leak_pj_cyc << ",\n"
       << "  \"sram_active_accesses\": " << eng.sram_active_accesses << ",\n"
       << "  \"sram_idle_clk_edges\": " << eng.sram_idle_clk_edges << ",\n"
       << "  \"stdcell_leak_scale\": " << stdcell_leak_scale << ",\n"
       << "  \"stdcell_leak_scale_lvt\": " << stdcell_leak_scale_lvt << ",\n"
       << "  \"stdcell_leak_scale_slvt\": " << stdcell_leak_scale_slvt << ",\n"
       << "  \"vt_override\": \"" << vt_override << "\",\n"
       << "  \"lib_warnings\": " << design.lib_db.warnings.size() << ",\n"
       << "  \"e_glitch_intra_pj_per_cyc\": " << e_glitch_pj_cyc << ",\n"
       << "  \"glitch_intra_pct_of_dyn\": " << glitch_pct_of_dyn << ",\n"
       << "  \"glitch_intra_pct_of_tot\": " << glitch_pct_of_tot << "\n"
       << "}\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
