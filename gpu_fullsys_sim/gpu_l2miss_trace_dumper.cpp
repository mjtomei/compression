// =============================================================================
// gpu_l2miss_trace_dumper.cpp — Zero-Overhead Binary L2-Miss Trace Extractor
//
// Loaded via HBM_COSIM_SO into accel-sim.out (with HBM_COMP_MODE=2 Pass-Through)
// so EVERY single real GPU L2-miss mem_fetch across ALL channels is dumped to
// HBM_TRACE_BIN_OUT as packed 16-byte records:
//   struct GpuL2MissRec { uint64_t byte_addr; uint32_t sm_cyc; uint16_t nbytes;
//                         uint8_t pc; uint8_t is_write; };
// =============================================================================
#include "cosim/hbm_cosim_abi.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct __attribute__((packed)) GpuL2MissRec {
  uint64_t byte_addr;
  uint32_t sm_cyc;
  uint16_t nbytes;
  uint8_t pc;
  uint8_t is_write;
};
static_assert(sizeof(GpuL2MissRec) == 16, "GpuL2MissRec must be 16 bytes");

struct DumperCtx {
  FILE *fp = nullptr;
  std::vector<GpuL2MissRec> buf;
  uint64_t total_recs = 0;
  uint64_t reads = 0;
  uint64_t writes = 0;
  hbm_cosim_stats_t stats{};
};

static void flush_buf(DumperCtx *ctx) {
  if (ctx->fp && !ctx->buf.empty()) {
    std::fwrite(ctx->buf.data(), sizeof(GpuL2MissRec), ctx->buf.size(), ctx->fp);
    ctx->buf.clear();
  }
}

} // namespace

extern "C" {

void *hbm_cosim_create(const hbm_cosim_init_t *init) {
  if (!init || init->abi_version != HBM_COSIM_ABI_VERSION) return nullptr;
  auto *ctx = new DumperCtx();
  ctx->buf.reserve(4096);
  const char *out_path = std::getenv("HBM_TRACE_BIN_OUT");
  if (out_path && *out_path) {
    ctx->fp = std::fopen(out_path, "wb");
    if (!ctx->fp) {
      std::fprintf(stderr, "[TRACE_DUMPER] Failed to open %s\n", out_path);
      delete ctx;
      return nullptr;
    }
  }
  return ctx;
}

void hbm_cosim_destroy(void *handle) {
  if (!handle) return;
  auto *ctx = static_cast<DumperCtx *>(handle);
  flush_buf(ctx);
  if (ctx->fp) {
    std::fclose(ctx->fp);
    ctx->fp = nullptr;
  }
  std::fprintf(stderr,
               "[TRACE_DUMPER_DONE] recs=%llu reads=%llu writes=%llu\n",
               static_cast<unsigned long long>(ctx->total_recs),
               static_cast<unsigned long long>(ctx->reads),
               static_cast<unsigned long long>(ctx->writes));
  std::fflush(stderr);
  delete ctx;
}

int hbm_cosim_query_txn(void *handle, const hbm_cosim_req_t *req,
                        hbm_cosim_resp_t *resp) {
  if (!handle || !req || !resp) return -1;
  auto *ctx = static_cast<DumperCtx *>(handle);
  std::memset(resp, 0, sizeof(*resp));

  GpuL2MissRec rec{};
  rec.byte_addr = req->byte_addr;
  rec.sm_cyc = static_cast<uint32_t>(req->host_cycle & 0xFFFFFFFFu);
  rec.nbytes = static_cast<uint16_t>(req->nbytes);
  rec.pc = static_cast<uint8_t>(req->channel_id & 0xFFu);
  rec.is_write = req->is_write ? 1u : 0u;
  ctx->buf.push_back(rec);
  if (ctx->buf.size() >= 4096) flush_buf(ctx);

  ctx->total_recs++;
  if (req->is_write) ctx->writes++;
  else ctx->reads++;

  uint32_t log_b = (req->nbytes + 31u) / 32u;
  if (log_b < 1u) log_b = 1u;
  resp->ctrl_delay_cycles = 0u;
  resp->phys_bursts = log_b;
  resp->passthrough = 1u;
  resp->codec_clk_en = 0u;
  ctx->stats.total_txns++;
  ctx->stats.total_logical_bursts += log_b;
  ctx->stats.total_phys_bursts += log_b;
  return 0;
}

void hbm_cosim_get_stats(void *handle, hbm_cosim_stats_t *stats) {
  if (!handle || !stats) return;
  *stats = static_cast<DumperCtx *>(handle)->stats;
}

void hbm_cosim_reset(void *handle) {
  if (!handle) return;
  std::memset(&static_cast<DumperCtx *>(handle)->stats, 0, sizeof(hbm_cosim_stats_t));
}

} // extern "C"
