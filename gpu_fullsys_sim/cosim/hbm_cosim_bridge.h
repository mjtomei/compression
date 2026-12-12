// =============================================================================
// hbm_cosim_bridge.h — Stage-1 dlopen() Verilator RTL Co-Sim Bridge &
// Stage-2 Memory Event Logger for Accel-Sim (GPGPU-Sim 4.2)
//
// Zero-regression guarantee:
//   - If HBM_COSIM_SO is unset/empty, dlopen() is NEVER called and
//     hbm_cosim_bridge_t::active() returns false.
//   - If HBM_COSIM_TRACE_OUT is unset/empty, zero trace I/O occurs.
//   - RAM footprint: < 8 MB even when preloading a full *_test_4kb.bin file.
// =============================================================================
#ifndef HBM_COSIM_BRIDGE_H
#define HBM_COSIM_BRIDGE_H

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "hbm_cosim_abi.h"

struct hbm_cosim_env_t {
  std::string so_path;
  std::string vcd_path;
  std::string weights_path;
  std::string data_bin_path;
  std::string trace_out_path;
  uint32_t n_way_interleave = 2;
  int rtl_mode = -1; // -1 = derive from HBM_COMP_MODE
  uint32_t tier_b_en = 1;
  uint32_t cfg_passthrough_all = 0;
  uint32_t codec_id = HBM_COSIM_CODEC_U0;
  uint64_t seed = 20261206ULL;
  uint32_t trace_pc = 0;
  uint64_t trace_max_events = 4096;

  static std::string env_str(const char *name) {
    const char *v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
  }
  static int env_int(const char *name, int def) {
    const char *v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
  }
  static uint64_t env_u64(const char *name, uint64_t def) {
    const char *v = std::getenv(name);
    return (v && *v) ? static_cast<uint64_t>(std::strtoull(v, nullptr, 10)) : def;
  }

  static hbm_cosim_env_t load() {
    hbm_cosim_env_t e;
    e.so_path = env_str("HBM_COSIM_SO");
    e.vcd_path = env_str("HBM_COSIM_VCD");
    e.weights_path = env_str("HBM_COSIM_WEIGHTS");
    e.data_bin_path = env_str("HBM_COSIM_DATA_BIN");
    e.trace_out_path = env_str("HBM_COSIM_TRACE_OUT");
    e.n_way_interleave = static_cast<uint32_t>(env_int("HBM_COSIM_N_WAY", 2));
    e.rtl_mode = env_int("HBM_COSIM_RTL_MODE", -1);
    e.tier_b_en = static_cast<uint32_t>(env_int("HBM_COSIM_TIER_B", 1));
    e.cfg_passthrough_all = static_cast<uint32_t>(env_int("HBM_COSIM_PT_ALL", 0));
    e.codec_id = static_cast<uint32_t>(env_int("HBM_COSIM_CODEC_ID", 0));
    e.seed = env_u64("HBM_COSIM_SEED", 20261206ULL);
    e.trace_pc = static_cast<uint32_t>(env_int("HBM_COSIM_TRACE_PC", 0));
    e.trace_max_events = env_u64("HBM_COSIM_TRACE_MAX_EVENTS", 4096);
    return e;
  }
};

class hbm_cosim_bridge_t {
 public:
  static hbm_cosim_bridge_t &instance() {
    static hbm_cosim_bridge_t inst;
    return inst;
  }

  void ensure_init(unsigned n_channels, int comp_mode, double f_ctrl_ghz) {
    std::lock_guard<std::mutex> lk(mu_);
    if (initialized_) return;
    initialized_ = true;
    env_ = hbm_cosim_env_t::load();

    // Optional real 256-bit GPU data-beat preload (capped at 16 MB for <4GB RAM safety)
    if (!env_.data_bin_path.empty()) {
      std::ifstream ifs(env_.data_bin_path, std::ios::binary | std::ios::ate);
      if (ifs) {
        std::streamsize sz = ifs.tellg();
        constexpr std::streamsize kMaxBytes = 16 * 1024 * 1024;
        if (sz > kMaxBytes) sz = kMaxBytes;
        sz = (sz / 32) * 32; // align to 256-bit (32B) beats
        if (sz >= 32) {
          data_buf_.resize(static_cast<size_t>(sz));
          ifs.seekg(0, std::ios::beg);
          ifs.read(reinterpret_cast<char *>(data_buf_.data()), sz);
          std::fprintf(stderr,
                       "[HBM_COSIM] Loaded %zu real 256-bit GPU data beats from %s\n",
                       data_buf_.size() / 32, env_.data_bin_path.c_str());
        }
      } else {
        std::fprintf(stderr, "[HBM_COSIM] WARNING: Failed to open HBM_COSIM_DATA_BIN=%s\n",
                     env_.data_bin_path.c_str());
      }
    }

    // Optional Stage-2 architectural event logger
    if (!env_.trace_out_path.empty()) {
      trace_fp_ = std::fopen(env_.trace_out_path.c_str(), "w");
      if (trace_fp_) {
        std::fprintf(stderr,
                     "[HBM_COSIM] Stage-2 event trace logger enabled -> %s (pc=%u, max=%llu)\n",
                     env_.trace_out_path.c_str(), env_.trace_pc,
                     static_cast<unsigned long long>(env_.trace_max_events));
      } else {
        std::fprintf(stderr, "[HBM_COSIM] WARNING: Cannot open HBM_COSIM_TRACE_OUT=%s\n",
                     env_.trace_out_path.c_str());
      }
    }

    // Stage-1 dlopen() of Verilator 5.055 C++ shared library
    if (env_.so_path.empty()) {
      return; // Zero-regression: Step 1 / Step 2 untouched
    }

    dl_handle_ = dlopen(env_.so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!dl_handle_) {
      std::fprintf(stderr, "[HBM_COSIM] FATAL: dlopen(%s) failed: %s\n",
                   env_.so_path.c_str(), dlerror());
      std::abort();
    }

    fn_create_ = reinterpret_cast<hbm_cosim_create_fn>(
        dlsym(dl_handle_, HBM_COSIM_SYM_CREATE));
    fn_destroy_ = reinterpret_cast<hbm_cosim_destroy_fn>(
        dlsym(dl_handle_, HBM_COSIM_SYM_DESTROY));
    fn_query_ = reinterpret_cast<hbm_cosim_query_txn_fn>(
        dlsym(dl_handle_, HBM_COSIM_SYM_QUERY_TXN));
    fn_stats_ = reinterpret_cast<hbm_cosim_get_stats_fn>(
        dlsym(dl_handle_, HBM_COSIM_SYM_GET_STATS));
    fn_reset_ = reinterpret_cast<hbm_cosim_reset_fn>(
        dlsym(dl_handle_, HBM_COSIM_SYM_RESET));

    if (!fn_create_ || !fn_destroy_ || !fn_query_) {
      std::fprintf(stderr,
                   "[HBM_COSIM] FATAL: %s missing required ABI symbols "
                   "(%s, %s, %s)\n",
                   env_.so_path.c_str(), HBM_COSIM_SYM_CREATE,
                   HBM_COSIM_SYM_DESTROY, HBM_COSIM_SYM_QUERY_TXN);
      dlclose(dl_handle_);
      dl_handle_ = nullptr;
      std::abort();
    }

    uint32_t rtl_mode = HBM_COSIM_MODE_4KB;
    if (env_.rtl_mode >= 0) {
      rtl_mode = static_cast<uint32_t>(env_.rtl_mode);
    } else if (comp_mode == 2 || env_.cfg_passthrough_all) {
      rtl_mode = HBM_COSIM_MODE_PASSTHROUGH;
    }

    hbm_cosim_init_t init{};
    init.abi_version = HBM_COSIM_ABI_VERSION;
    init.n_channels = n_channels;
    init.n_way_interleave = env_.n_way_interleave;
    init.mode_default = rtl_mode;
    init.tier_b_en = env_.tier_b_en;
    init.cfg_passthrough_all = (comp_mode == 2 || env_.cfg_passthrough_all) ? 1u : 0u;
    init.codec_id = env_.codec_id;
    init.f_ctrl_ghz = f_ctrl_ghz;
    init.seed = env_.seed;
    init.vcd_path = env_.vcd_path.empty() ? nullptr : env_.vcd_path.c_str();
    init.weights_path = env_.weights_path.empty() ? nullptr : env_.weights_path.c_str();

    rtl_handle_ = fn_create_(&init);
    if (!rtl_handle_) {
      std::fprintf(stderr, "[HBM_COSIM] FATAL: hbm_cosim_create() returned NULL\n");
      dlclose(dl_handle_);
      dl_handle_ = nullptr;
      std::abort();
    }

    active_ = true;
    std::fprintf(
        stderr,
        "[HBM_COSIM] STAGE-1 RTL ACTIVE: so=%s n_ch=%u n_way=%u rtl_mode=%u "
        "tier_b=%u pt_all=%u codec_id=%u f_ctrl=%.3fGHz\n",
        env_.so_path.c_str(), init.n_channels, init.n_way_interleave,
        init.mode_default, init.tier_b_en, init.cfg_passthrough_all,
        init.codec_id, init.f_ctrl_ghz);
  }

  bool active() const { return active_; }
  bool trace_enabled() const { return trace_fp_ != nullptr; }

  bool query_txn(const void *mf_key, uint32_t channel_id, uint64_t sm_cycle,
                 uint64_t byte_addr, uint32_t nbytes, bool is_write,
                 int comp_mode, hbm_cosim_resp_t *out_resp) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active_ || !fn_query_ || !rtl_handle_) return false;

    hbm_cosim_req_t req{};
    req.channel_id = channel_id;
    req.nbytes = nbytes;
    req.host_cycle = sm_cycle;
    req.byte_addr = byte_addr;
    req.is_write = is_write ? 1u : 0u;
    if (comp_mode == 2 || env_.cfg_passthrough_all) {
      req.user_ovr = 1u;
      req.user_mode = HBM_COSIM_MODE_PASSTHROUGH;
      uint32_t b = (nbytes + 31u) / 32u;
      if (b < 1u) b = 1u;
      if (b > 128u) b = 128u;
      req.pt_bursts = static_cast<uint8_t>(b);
    } else if (env_.rtl_mode >= 0) {
      req.user_ovr = 1u;
      req.user_mode = static_cast<uint8_t>(env_.rtl_mode);
      req.pt_bursts = static_cast<uint8_t>(std::max(1u, std::min(128u, (nbytes + 31u) / 32u)));
    } else {
      req.user_ovr = 0u;
      req.user_mode = HBM_COSIM_MODE_4KB;
      req.pt_bursts = static_cast<uint8_t>(std::max(1u, std::min(128u, (nbytes + 31u) / 32u)));
    }

    if (!data_buf_.empty()) {
      const size_t n_beats = data_buf_.size() / 32;
      const size_t idx = static_cast<size_t>((byte_addr >> 5) % n_beats);
      std::memcpy(req.data_256b, &data_buf_[idx * 32], 32);
      req.has_data_beat = 1u;
    }

    hbm_cosim_resp_t resp{};
    int rc = fn_query_(rtl_handle_, &req, &resp);
    if (rc != 0 || resp.status != 0) {
      std::fprintf(stderr,
                   "[HBM_COSIM] ERROR: query_txn rc=%d status=%u ch=%u addr=0x%llx\n",
                   rc, static_cast<unsigned>(resp.status), channel_id,
                   static_cast<unsigned long long>(byte_addr));
    }
    if (mf_key) {
      pending_resp_[mf_key] = resp;
    }
    if (out_resp) {
      *out_resp = resp;
    }
    return true;
  }

  bool take_pending_resp(const void *mf_key, hbm_cosim_resp_t *out_resp) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pending_resp_.find(mf_key);
    if (it == pending_resp_.end()) return false;
    if (out_resp) *out_resp = it->second;
    pending_resp_.erase(it);
    return true;
  }

  void erase_pending_resp(const void *mf_key) {
    std::lock_guard<std::mutex> lk(mu_);
    pending_resp_.erase(mf_key);
  }

  void log_trace_event(uint32_t channel_id, uint64_t sm_cycle, uint64_t dram_cycle,
                       uint64_t byte_addr, uint32_t nbytes, bool is_write,
                       int access_type, bool mtc_hit, uint32_t phys_bursts,
                       uint32_t ctrl_delay_cyc, uint32_t stall_cyc,
                       uint8_t inplace, uint8_t passthrough, uint8_t codec_clk_en) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!trace_fp_) return;
    if (channel_id != env_.trace_pc) return;
    if (trace_events_ >= env_.trace_max_events) return;
    trace_events_++;
    std::fprintf(
        trace_fp_,
        "{\"seq\":%llu,\"pc\":%u,\"sm_cyc\":%llu,\"dram_cyc\":%llu,"
        "\"addr\":\"0x%llx\",\"blk_512b\":%llu,\"nbytes\":%u,\"wr\":%u,"
        "\"acc\":%d,\"mtc_hit\":%u,\"phys_bursts\":%u,\"ctrl_cyc\":%u,"
        "\"stall_cyc\":%u,\"inplace\":%u,\"pt\":%u,\"clk_en\":%u}\n",
        static_cast<unsigned long long>(trace_events_ - 1), channel_id,
        static_cast<unsigned long long>(sm_cycle),
        static_cast<unsigned long long>(dram_cycle),
        static_cast<unsigned long long>(byte_addr),
        static_cast<unsigned long long>((byte_addr >> 9) & 0x1FFFFFULL),
        nbytes, is_write ? 1u : 0u, access_type, mtc_hit ? 1u : 0u,
        phys_bursts, ctrl_delay_cyc, stall_cyc,
        static_cast<unsigned>(inplace), static_cast<unsigned>(passthrough),
        static_cast<unsigned>(codec_clk_en));
  }

  ~hbm_cosim_bridge_t() {
    if (trace_fp_) {
      std::fclose(trace_fp_);
      trace_fp_ = nullptr;
    }
    if (active_ && rtl_handle_) {
      if (fn_stats_) {
        hbm_cosim_stats_t st{};
        fn_stats_(rtl_handle_, &st);
        double hit_rate = (st.mtc_hits + st.mtc_misses) > 0
                              ? static_cast<double>(st.mtc_hits) /
                                    static_cast<double>(st.mtc_hits + st.mtc_misses)
                              : 0.0;
        double avg_ctrl = st.total_txns > 0
                              ? static_cast<double>(st.total_ctrl_cycles) /
                                    static_cast<double>(st.total_txns)
                              : 0.0;
        double avg_stall = st.total_txns > 0
                               ? static_cast<double>(st.total_stall_cycles) /
                                     static_cast<double>(st.total_txns)
                               : 0.0;
        double eff_r = st.total_phys_bursts > 0
                           ? static_cast<double>(st.total_logical_bursts) /
                                 static_cast<double>(st.total_phys_bursts)
                           : 1.0;
        std::fprintf(
            stderr,
            "[HBM_COSIM_STATS] txns=%llu (rd=%llu wr=%llu) mtc_hit=%.4f "
            "inplace=%llu cross_class=%llu bypass=%llu pt=%llu compact=%llu "
            "avg_ctrl_cyc=%.2f avg_stall_cyc=%.2f eff_burst_ratio=%.4f "
            "rtl_cycles=%llu\n",
            static_cast<unsigned long long>(st.total_txns),
            static_cast<unsigned long long>(st.read_txns),
            static_cast<unsigned long long>(st.write_txns), hit_rate,
            static_cast<unsigned long long>(st.inplace_reuses),
            static_cast<unsigned long long>(st.cross_class_reallocs),
            static_cast<unsigned long long>(st.bypass_txns),
            static_cast<unsigned long long>(st.passthrough_txns),
            static_cast<unsigned long long>(st.compact_reqs),
            avg_ctrl, avg_stall, eff_r,
            static_cast<unsigned long long>(st.rtl_sim_cycles));
      }
      if (fn_destroy_) fn_destroy_(rtl_handle_);
      rtl_handle_ = nullptr;
    }
    // Intentionally skip dlclose() during static teardown: Verilator 5.055
    // registers __cxa_atexit handlers inside the shared library that execute
    // after ~hbm_cosim_bridge_t(); the OS reclaims the mapping cleanly on exit.
    dl_handle_ = nullptr;
  }

 private:
  hbm_cosim_bridge_t() = default;
  std::mutex mu_;
  bool initialized_ = false;
  bool active_ = false;
  hbm_cosim_env_t env_{};
  void *dl_handle_ = nullptr;
  void *rtl_handle_ = nullptr;
  hbm_cosim_create_fn fn_create_ = nullptr;
  hbm_cosim_destroy_fn fn_destroy_ = nullptr;
  hbm_cosim_query_txn_fn fn_query_ = nullptr;
  hbm_cosim_get_stats_fn fn_stats_ = nullptr;
  hbm_cosim_reset_fn fn_reset_ = nullptr;
  std::vector<uint8_t> data_buf_;
  std::unordered_map<const void *, hbm_cosim_resp_t> pending_resp_;
  FILE *trace_fp_ = nullptr;
  uint64_t trace_events_ = 0;
};

#endif /* HBM_COSIM_BRIDGE_H */
