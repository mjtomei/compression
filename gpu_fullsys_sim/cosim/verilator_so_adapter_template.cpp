// =============================================================================
// verilator_so_adapter_template.cpp
//
// Drop-in Stage-1 adapter bridging %54's Verilator 5.055 compiled RTL shared
// library (pc_hbm3e_ctrl_cap_bw + pc_codec_lane_arbiter + pc_hbm3e_nway_glue_n2
// + compiled SRAMs + final GPU-weight-baked codec) to Accel-Sim's hbm_cosim_abi.h.
//
// Usage once %54 drops their Verilator header/path:
//   g++ -O3 -std=c++17 -shared -fPIC verilator_so_adapter.cpp \
//       -I<VERILATOR_COSIM_DIR> -L<VERILATOR_COSIM_DIR> -l<VERILATOR_LIB> \
//       -Wl,-rpath,<VERILATOR_COSIM_DIR> -o libhbm_cosim_verilator_final.so
// =============================================================================
#include "hbm_cosim_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// TODO(link-%54): #include "<%54_verilator_cosim_header.h>"

namespace {
struct VerilatorAdapterCtx {
  hbm_cosim_init_t cfg{};
  hbm_cosim_stats_t stats{};
  void *verilator_inst = nullptr;
};
} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) {
    std::fprintf(stderr, "[VERILATOR_ADAPTER] ABI version mismatch\n");
    return nullptr;
  }
  auto *ctx = new VerilatorAdapterCtx();
  ctx->cfg = *init;
  // TODO(link-%54): Instantiate %54's Verilator top (e.g. Vpc_hbm3e_cosim_top),
  // assert rst_n for 4 cycles, program CSR RMT (csr_mode, csr_tier_b,
  // cfg_passthrough_all), and open optional VCD trace if init->vcd_path != NULL.
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<VerilatorAdapterCtx *>(handle);
  // TODO(link-%54): Close VCD & destroy Verilator instance.
  delete ctx;
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req,
                        hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<VerilatorAdapterCtx *>(handle);
  std::memset(resp, 0, sizeof(*resp));
  // TODO(link-%54):
  //   1. Drive host_req_valid, host_req_wr, host_req_blk_addr = (byte_addr >> 9),
  //      host_req_user_ovr, host_req_user_mode, host_req_pt_bursts, and
  //      host_wdata[255:0] (from req->data_256b if req->has_data_beat).
  //   2. Tick Verilator clock while host_req_ready == 0 -> count stall_cycles.
  //   3. Tick Verilator clock until host_resp_valid == 1 -> record
  //      ctrl_delay_cycles, host_resp_bursts -> phys_bursts,
  //      host_resp_mtc_hit, host_resp_inplace, host_resp_bypass,
  //      host_resp_passthrough, codec_clk_en, compact_req, host_req_routed_sub,
  //      and hbm_cmd_addr.
  //   4. Update ctx->stats.
  (void)ctx;
  resp->status = 1; // Unlinked template guard
  return -2;
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  *stats = static_cast<VerilatorAdapterCtx *>(handle)->stats;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<VerilatorAdapterCtx *>(handle);
  std::memset(&ctx->stats, 0, sizeof(ctx->stats));
  // TODO(link-%54): Pulse rst_n low for 4 cycles in Verilator.
}

} // extern "C"
