// dr_memtrace_llc.cpp
// High-speed DynamoRIO client for capturing REAL data-bearing LLC memory traces
// (64B / 128B / 256B aligned live process payloads + exact instruction counts).
//
// Pipeline:
//   App Memory Refs -> Inline TLS buffer -> BB-end flush ->
//   Inline L1D (32KB, 8-way, 64B, LRU, WB) -> Inline L2 (256KB, 8-way, 64B, LRU, WB) ->
//   On L2 Miss (LLC Fill) or L2 Dirty Eviction (LLC Writeback):
//     dr_safe_read(line_addr & ~255ULL, 256) -> Binary LlcTraceRec (280 bytes).
//
// Options (passed via -c libdr_memtrace_llc.so -- <options>):
//   -out <path>         Output binary trace path (default: trace.llctrc)
//   -skip <N>           Warmup instructions to skip before tracing (default: 5000000)
//   -max <M>            Max LLC trace records to emit before clean exit (default: 1000000)
//   -max_insns <I>      Max total instructions after skip before clean exit (default: 500000000)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "dr_api.h"
#include "drmgr.h"
#include "drreg.h"
#include "drutil.h"
#include "drx.h"

namespace {

constexpr uint32_t TRACE_MAGIC_0 = 0x43544C4C; // "LLTC"
constexpr uint32_t TRACE_MAGIC_1 = 0x31304352; // "RC01"

constexpr int L1_SETS = 64;   // 64 * 8 * 64B = 32 KB
constexpr int L1_WAYS = 8;
constexpr int L2_SETS = 512;  // 512 * 8 * 64B = 256 KB
constexpr int L2_WAYS = 8;

constexpr int MAX_NUM_MEM_REFS = 8192;

enum RefType : uint16_t {
    REF_READ = 0,
    REF_WRITE = 1,
};

struct MemRef {
    uint16_t type;
    uint16_t size;
    uint32_t pad;
    uint64_t addr;
};

#pragma pack(push, 1)
struct LlcTraceHeader {
    uint32_t magic0;
    uint32_t magic1;
    uint32_t version;
    uint32_t record_size;
    uint32_t l1_kb;
    uint32_t l1_ways;
    uint32_t l2_kb;
    uint32_t l2_ways;
    uint64_t skip_insns;
    uint64_t reserved[3];
};

struct LlcTraceRec {
    uint64_t instr_count; // Cumulative instructions since tracing started (post-skip)
    uint64_t line_addr;   // 64B-aligned virtual address
    uint32_t flags;       // bit 0: is_writeback, bit 1: is_write_miss, bits 8..15: subline64
    uint32_t valid_mask;  // bit 0..3: 64B subline readable; bit 4: fallback used
    uint8_t  data[256];   // Full 256B-aligned superline [line_addr & ~255 .. +255]
};
#pragma pack(pop)

static_assert(sizeof(LlcTraceHeader) == 64, "Header must be 64 bytes");
static_assert(sizeof(LlcTraceRec) == 280, "Record must be 280 bytes");

struct L1Way {
    uint64_t tag = 0; // line_addr >> 6
    uint64_t lru = 0;
    bool valid = false;
    bool dirty = false;
};

struct L2Way {
    uint64_t tag = 0;
    uint64_t lru = 0;
    bool valid = false;
    bool dirty = false;
    uint8_t cached_super[256]; // Fallback if page unmapped before dirty eviction
};

struct PerThread {
    byte *seg_base = nullptr;
    MemRef *buf_base = nullptr;
};

// Global config
static std::string g_out_path = "trace.llctrc";
static uint64_t g_skip_insns = 5000000ULL;
static uint64_t g_max_records = 1000000ULL;
static uint64_t g_max_roi_insns = 500000000ULL;

// Global state
static void *g_mutex = nullptr;
static FILE *g_fp = nullptr;
static bool g_finished = false;
static bool g_roi_started = false;

static volatile uint64_t g_total_insns = 0;
static uint64_t g_roi_start_insns = 0;
static uint64_t g_lru_clock = 1;
static uint64_t g_l1_accesses = 0;
static uint64_t g_l1_misses = 0;
static uint64_t g_l2_accesses = 0;
static uint64_t g_l2_misses = 0;
static uint64_t g_l2_writebacks = 0;
static uint64_t g_records_written = 0;
static uint64_t g_unmapped_fallbacks = 0;
static uint64_t g_unmapped_zero = 0;

static L1Way g_l1[L1_SETS][L1_WAYS];
static L2Way g_l2[L2_SETS][L2_WAYS];

// Buffered file output (2 MB buffer -> minimal syscalls)
constexpr size_t OUT_BUF_RECS = 4096;
static LlcTraceRec g_out_buf[OUT_BUF_RECS];
static size_t g_out_buf_cnt = 0;

// TLS slots
enum {
    TLS_OFFS_BUF_PTR = 0,
    TLS_SLOT_COUNT = 1,
};
static reg_id_t g_tls_seg;
static uint g_tls_offs;
static int g_tls_idx;

#define TLS_SLOT(tls_base, enum_val) (void **)((byte *)(tls_base) + g_tls_offs + (enum_val))
#define BUF_PTR(tls_base) *(MemRef **)TLS_SLOT(tls_base, TLS_OFFS_BUF_PTR)
#define MINSERT instrlist_meta_preinsert

static void flush_out_buf_locked() {
    if (g_fp && g_out_buf_cnt > 0) {
        fwrite(g_out_buf, sizeof(LlcTraceRec), g_out_buf_cnt, g_fp);
        g_out_buf_cnt = 0;
    }
}

static void write_meta_and_close_locked() {
    if (g_finished) return;
    g_finished = true;
    flush_out_buf_locked();
    if (g_fp) {
        fflush(g_fp);
        fclose(g_fp);
        g_fp = nullptr;
    }
    uint64_t roi_insns = (g_roi_started && g_total_insns >= g_roi_start_insns)
                             ? (g_total_insns - g_roi_start_insns)
                             : 0;
    std::string meta_path = g_out_path + ".meta.json";
    FILE *mf = fopen(meta_path.c_str(), "w");
    if (mf) {
        fprintf(mf,
                "{\n"
                "  \"trace_path\": \"%s\",\n"
                "  \"skip_insns\": %llu,\n"
                "  \"total_insns\": %llu,\n"
                "  \"roi_insns\": %llu,\n"
                "  \"l1_accesses\": %llu,\n"
                "  \"l1_misses\": %llu,\n"
                "  \"l2_accesses\": %llu,\n"
                "  \"l2_misses\": %llu,\n"
                "  \"l2_writebacks\": %llu,\n"
                "  \"records_written\": %llu,\n"
                "  \"l2_mpki\": %.4f,\n"
                "  \"unmapped_fallbacks\": %llu,\n"
                "  \"unmapped_zero\": %llu\n"
                "}\n",
                g_out_path.c_str(),
                (unsigned long long)g_skip_insns,
                (unsigned long long)g_total_insns,
                (unsigned long long)roi_insns,
                (unsigned long long)g_l1_accesses,
                (unsigned long long)g_l1_misses,
                (unsigned long long)g_l2_accesses,
                (unsigned long long)g_l2_misses,
                (unsigned long long)g_l2_writebacks,
                (unsigned long long)g_records_written,
                roi_insns > 0 ? (1000.0 * (double)g_l2_misses / (double)roi_insns) : 0.0,
                (unsigned long long)g_unmapped_fallbacks,
                (unsigned long long)g_unmapped_zero);
        fclose(mf);
    }
}

static uint32_t read_superline_safe(uint64_t line_addr, uint8_t out[256], const uint8_t *fallback) {
    uint64_t super_addr = line_addr & ~255ULL;
    size_t nread = 0;
    // Since 256 divides 4096, super_addr..super_addr+255 never crosses a 4KB page boundary.
    if (dr_safe_read((const void *)super_addr, 256, out, &nread) && nread == 256) {
        return 0xFu;
    }
    if (fallback != nullptr) {
        memcpy(out, fallback, 256);
        g_unmapped_fallbacks++;
        return 0x1Fu;
    }
    memset(out, 0, 256);
    g_unmapped_zero++;
    return 0u;
}

static void emit_llc_record_locked(uint64_t line_addr, bool is_writeback, bool is_write_miss,
                                   const uint8_t *fallback, uint8_t *save_into_l2) {
    if (g_finished || g_records_written >= g_max_records) return;
    LlcTraceRec &rec = g_out_buf[g_out_buf_cnt];
    rec.instr_count = g_total_insns - g_roi_start_insns;
    rec.line_addr = line_addr;
    uint32_t sub64 = (uint32_t)((line_addr >> 6) & 3ULL);
    rec.flags = (is_writeback ? 1u : 0u) | (is_write_miss ? 2u : 0u) | (sub64 << 8);
    rec.valid_mask = read_superline_safe(line_addr, rec.data, fallback);
    if (save_into_l2) {
        memcpy(save_into_l2, rec.data, 256);
    }
    g_out_buf_cnt++;
    g_records_written++;
    if (g_out_buf_cnt >= OUT_BUF_RECS) {
        flush_out_buf_locked();
    }
}

static void l2_writeback_from_l1_locked(uint64_t line_addr) {
    uint64_t tag = line_addr >> 6;
    int set = (int)(tag & (L2_SETS - 1));
    for (int w = 0; w < L2_WAYS; w++) {
        if (g_l2[set][w].valid && g_l2[set][w].tag == tag) {
            g_l2[set][w].dirty = true;
            g_l2[set][w].lru = ++g_lru_clock;
            return;
        }
    }
    // Not in L2 (non-inclusive eviction) -> write directly to LLC
    g_l2_writebacks++;
    emit_llc_record_locked(line_addr, true, false, nullptr, nullptr);
}

static void access_l1_l2_locked(uint64_t addr, bool is_write) {
    uint64_t line_addr = addr & ~63ULL;
    uint64_t tag = line_addr >> 6;
    g_l1_accesses++;

    // 1. Probe L1D
    int l1_set = (int)(tag & (L1_SETS - 1));
    int l1_vic = 0;
    uint64_t min_lru = UINT64_MAX;
    for (int w = 0; w < L1_WAYS; w++) {
        if (g_l1[l1_set][w].valid && g_l1[l1_set][w].tag == tag) {
            g_l1[l1_set][w].lru = ++g_lru_clock;
            if (is_write) g_l1[l1_set][w].dirty = true;
            return;
        }
        if (!g_l1[l1_set][w].valid) {
            l1_vic = w;
            min_lru = 0;
        } else if (g_l1[l1_set][w].lru < min_lru) {
            min_lru = g_l1[l1_set][w].lru;
            l1_vic = w;
        }
    }

    // L1D miss!
    g_l1_misses++;
    if (g_l1[l1_set][l1_vic].valid && g_l1[l1_set][l1_vic].dirty) {
        l2_writeback_from_l1_locked(g_l1[l1_set][l1_vic].tag << 6);
    }

    // 2. Probe L2
    g_l2_accesses++;
    int l2_set = (int)(tag & (L2_SETS - 1));
    int l2_hit = -1;
    int l2_vic = 0;
    uint64_t l2_min_lru = UINT64_MAX;
    for (int w = 0; w < L2_WAYS; w++) {
        if (g_l2[l2_set][w].valid && g_l2[l2_set][w].tag == tag) {
            l2_hit = w;
            break;
        }
        if (!g_l2[l2_set][w].valid) {
            l2_vic = w;
            l2_min_lru = 0;
        } else if (g_l2[l2_set][w].lru < l2_min_lru) {
            l2_min_lru = g_l2[l2_set][w].lru;
            l2_vic = w;
        }
    }

    if (l2_hit >= 0) {
        g_l2[l2_set][l2_hit].lru = ++g_lru_clock;
    } else {
        // L2 miss -> LLC access!
        g_l2_misses++;
        if (g_l2[l2_set][l2_vic].valid && g_l2[l2_set][l2_vic].dirty) {
            g_l2_writebacks++;
            uint64_t vic_addr = g_l2[l2_set][l2_vic].tag << 6;
            emit_llc_record_locked(vic_addr, true, false, g_l2[l2_set][l2_vic].cached_super, nullptr);
        }
        g_l2[l2_set][l2_vic].valid = true;
        g_l2[l2_set][l2_vic].tag = tag;
        g_l2[l2_set][l2_vic].dirty = false;
        g_l2[l2_set][l2_vic].lru = ++g_lru_clock;
        emit_llc_record_locked(line_addr, false, is_write, nullptr, g_l2[l2_set][l2_vic].cached_super);
    }

    // Install in L1D
    g_l1[l1_set][l1_vic].valid = true;
    g_l1[l1_set][l1_vic].tag = tag;
    g_l1[l1_set][l1_vic].dirty = is_write;
    g_l1[l1_set][l1_vic].lru = ++g_lru_clock;
}

static void clean_call_flush(void) {
    void *drcontext = dr_get_current_drcontext();
    PerThread *pt = (PerThread *)drmgr_get_tls_field(drcontext, g_tls_idx);
    MemRef *buf_ptr = BUF_PTR(pt->seg_base);

    // Fast path during warmup skip (no lock!)
    if (g_total_insns < g_skip_insns) {
        BUF_PTR(pt->seg_base) = pt->buf_base;
        return;
    }

    dr_mutex_lock(g_mutex);
    if (!g_roi_started) {
        g_roi_started = true;
        g_roi_start_insns = g_total_insns;
    }
    if (!g_finished) {
        for (MemRef *r = pt->buf_base; r < buf_ptr; r++) {
            uint64_t a0 = r->addr;
            uint64_t a1 = (r->size > 1) ? (r->addr + r->size - 1) : r->addr;
            access_l1_l2_locked(a0, r->type == REF_WRITE);
            if ((a1 >> 6) != (a0 >> 6)) {
                access_l1_l2_locked(a1, r->type == REF_WRITE);
            }
            if (g_records_written >= g_max_records) break;
        }
        bool hit_limit = (g_records_written >= g_max_records) ||
                         ((g_total_insns - g_roi_start_insns) >= g_max_roi_insns);
        if (hit_limit) {
            write_meta_and_close_locked();
            dr_mutex_unlock(g_mutex);
            BUF_PTR(pt->seg_base) = pt->buf_base;
            dr_exit_process(0);
            return;
        }
    }
    dr_mutex_unlock(g_mutex);
    BUF_PTR(pt->seg_base) = pt->buf_base;
}

// Inline instrumentation helpers (from DynamoRIO memtrace_simple)
static void insert_load_buf_ptr(void *drcontext, instrlist_t *ilist, instr_t *where, reg_id_t reg_ptr) {
    dr_insert_read_raw_tls(drcontext, ilist, where, g_tls_seg, g_tls_offs + TLS_OFFS_BUF_PTR, reg_ptr);
}

static void insert_update_buf_ptr(void *drcontext, instrlist_t *ilist, instr_t *where, reg_id_t reg_ptr, int adjust) {
    MINSERT(ilist, where, XINST_CREATE_add(drcontext, opnd_create_reg(reg_ptr), OPND_CREATE_INT16(adjust)));
    dr_insert_write_raw_tls(drcontext, ilist, where, g_tls_seg, g_tls_offs + TLS_OFFS_BUF_PTR, reg_ptr);
}

static void insert_save_addr(void *drcontext, instrlist_t *ilist, instr_t *where, opnd_t ref,
                             reg_id_t reg_ptr, reg_id_t reg_addr) {
    bool ok = drutil_insert_get_mem_addr(drcontext, ilist, where, ref, reg_addr, reg_ptr);
    DR_ASSERT(ok);
    insert_load_buf_ptr(drcontext, ilist, where, reg_ptr);
    MINSERT(ilist, where,
            XINST_CREATE_store(drcontext, OPND_CREATE_MEMPTR(reg_ptr, offsetof(MemRef, addr)),
                               opnd_create_reg(reg_addr)));
}

static void insert_save_u16(void *drcontext, instrlist_t *ilist, instr_t *where, reg_id_t base,
                            reg_id_t scratch, int offset, uint16_t val) {
    scratch = reg_resize_to_opsz(scratch, OPSZ_2);
    MINSERT(ilist, where, XINST_CREATE_load_int(drcontext, opnd_create_reg(scratch), OPND_CREATE_INT16(val)));
    MINSERT(ilist, where,
            XINST_CREATE_store_2bytes(drcontext, OPND_CREATE_MEM16(base, offset), opnd_create_reg(scratch)));
}

static void instrument_mem(void *drcontext, instrlist_t *ilist, instr_t *where, opnd_t ref, bool is_write) {
    reg_id_t reg_ptr, reg_tmp;
    if (drreg_reserve_register(drcontext, ilist, where, NULL, &reg_ptr) != DRREG_SUCCESS ||
        drreg_reserve_register(drcontext, ilist, where, NULL, &reg_tmp) != DRREG_SUCCESS) {
        DR_ASSERT(false);
        return;
    }
    insert_save_addr(drcontext, ilist, where, ref, reg_ptr, reg_tmp);
    insert_save_u16(drcontext, ilist, where, reg_ptr, reg_tmp, offsetof(MemRef, type),
                    is_write ? REF_WRITE : REF_READ);
    insert_save_u16(drcontext, ilist, where, reg_ptr, reg_tmp, offsetof(MemRef, size),
                    (uint16_t)drutil_opnd_mem_size_in_bytes(ref, where));
    insert_update_buf_ptr(drcontext, ilist, where, reg_ptr, (int)sizeof(MemRef));
    if (drreg_unreserve_register(drcontext, ilist, where, reg_ptr) != DRREG_SUCCESS ||
        drreg_unreserve_register(drcontext, ilist, where, reg_tmp) != DRREG_SUCCESS) {
        DR_ASSERT(false);
    }
}

static dr_emit_flags_t event_bb_app2app(void *drcontext, void *tag, instrlist_t *bb,
                                        bool for_trace, bool translating) {
    drutil_expand_rep_string(drcontext, bb);
    drx_expand_scatter_gather(drcontext, bb, NULL);
    return DR_EMIT_DEFAULT;
}

static dr_emit_flags_t event_bb_analysis(void *drcontext, void *tag, instrlist_t *bb,
                                         bool for_trace, bool translating, void **user_data) {
    uintptr_t num_insns = 0;
    uintptr_t has_mem = 0;
    for (instr_t *in = instrlist_first_app(bb); in != NULL; in = instr_get_next_app(in)) {
        num_insns++;
        if (instr_reads_memory(in) || instr_writes_memory(in)) {
            has_mem = 1;
        }
    }
    *user_data = (void *)((num_insns << 1) | has_mem);
    return DR_EMIT_DEFAULT;
}

static dr_emit_flags_t event_app_instruction(void *drcontext, void *tag, instrlist_t *bb,
                                             instr_t *where, bool for_trace, bool translating,
                                             void *user_data) {
    uintptr_t packed = (uintptr_t)user_data;
    uint32_t num_insns = (uint32_t)(packed >> 1);
    bool has_mem = (packed & 1u) != 0;

    // 1. At first instruction of BB, add exact instruction count inline!
    if (drmgr_is_first_instr(drcontext, where) && num_insns > 0) {
        drx_insert_counter_update(drcontext, bb, where,
                                  (dr_spill_slot_t)(SPILL_SLOT_MAX + 1),
                                  (void *)&g_total_insns, (int)num_insns,
                                  DRX_COUNTER_64BIT);
    }

    // 2. Instrument memory operands
    instr_t *instr_op = drmgr_orig_app_instr_for_operands(drcontext);
    if (instr_op != NULL && (instr_reads_memory(instr_op) || instr_writes_memory(instr_op))) {
        for (int i = 0; i < instr_num_srcs(instr_op); i++) {
            const opnd_t src = instr_get_src(instr_op, i);
            if (opnd_is_memory_reference(src)) {
                instrument_mem(drcontext, bb, where, src, false);
            }
        }
        for (int i = 0; i < instr_num_dsts(instr_op); i++) {
            const opnd_t dst = instr_get_dst(instr_op, i);
            if (opnd_is_memory_reference(dst)) {
                instrument_mem(drcontext, bb, where, dst, true);
            }
        }
    }

    // 3. At last instruction of BB, flush buffer if this BB touched memory
    if (drmgr_is_last_instr(drcontext, where) && has_mem) {
        dr_insert_clean_call(drcontext, bb, where, (void *)clean_call_flush, false, 0);
    }

    return DR_EMIT_DEFAULT;
}

static void event_thread_init(void *drcontext) {
    PerThread *pt = (PerThread *)dr_thread_alloc(drcontext, sizeof(PerThread));
    drmgr_set_tls_field(drcontext, g_tls_idx, pt);
    pt->seg_base = (byte *)dr_get_dr_segment_base(g_tls_seg);
    pt->buf_base = (MemRef *)dr_raw_mem_alloc(sizeof(MemRef) * MAX_NUM_MEM_REFS,
                                              DR_MEMPROT_READ | DR_MEMPROT_WRITE, NULL);
    DR_ASSERT(pt->seg_base != nullptr && pt->buf_base != nullptr);
    BUF_PTR(pt->seg_base) = pt->buf_base;
}

static void event_thread_exit(void *drcontext) {
    PerThread *pt = (PerThread *)drmgr_get_tls_field(drcontext, g_tls_idx);
    if (pt) {
        dr_raw_mem_free(pt->buf_base, sizeof(MemRef) * MAX_NUM_MEM_REFS);
        dr_thread_free(drcontext, pt, sizeof(PerThread));
    }
}

static void event_exit(void) {
    dr_mutex_lock(g_mutex);
    write_meta_and_close_locked();
    dr_mutex_unlock(g_mutex);

    dr_raw_tls_cfree(g_tls_offs, TLS_SLOT_COUNT);
    drmgr_unregister_tls_field(g_tls_idx);
    dr_mutex_destroy(g_mutex);
    drx_exit();
    drutil_exit();
    drreg_exit();
    drmgr_exit();
}

static void parse_args(int argc, const char *argv[]) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-out") == 0 && i + 1 < argc) {
            g_out_path = argv[++i];
        } else if (strcmp(argv[i], "-skip") == 0 && i + 1 < argc) {
            g_skip_insns = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "-max") == 0 && i + 1 < argc) {
            g_max_records = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "-max_insns") == 0 && i + 1 < argc) {
            g_max_roi_insns = strtoull(argv[++i], nullptr, 10);
        }
    }
}

} // namespace

DR_EXPORT void dr_client_main(client_id_t id, int argc, const char *argv[]) {
    dr_set_client_name("LLC Data-Bearing Memory Tracer", "local");
    parse_args(argc, argv);

    drreg_options_t ops = { sizeof(ops), 3, false };
    if (!drmgr_init() || drreg_init(&ops) != DRREG_SUCCESS || !drutil_init() || !drx_init()) {
        DR_ASSERT(false);
    }

    g_mutex = dr_mutex_create();
    g_fp = fopen(g_out_path.c_str(), "wb");
    if (!g_fp) {
        dr_fprintf(STDERR, "dr_memtrace_llc: ERROR cannot open %s\n", g_out_path.c_str());
        dr_abort();
    }
    LlcTraceHeader hdr = {};
    hdr.magic0 = TRACE_MAGIC_0;
    hdr.magic1 = TRACE_MAGIC_1;
    hdr.version = 1;
    hdr.record_size = sizeof(LlcTraceRec);
    hdr.l1_kb = (L1_SETS * L1_WAYS * 64) / 1024;
    hdr.l1_ways = L1_WAYS;
    hdr.l2_kb = (L2_SETS * L2_WAYS * 64) / 1024;
    hdr.l2_ways = L2_WAYS;
    hdr.skip_insns = g_skip_insns;
    fwrite(&hdr, sizeof(hdr), 1, g_fp);

    drmgr_register_exit_event(event_exit);
    if (!drmgr_register_thread_init_event(event_thread_init) ||
        !drmgr_register_thread_exit_event(event_thread_exit) ||
        !drmgr_register_bb_app2app_event(event_bb_app2app, NULL) ||
        !drmgr_register_bb_instrumentation_event(event_bb_analysis, event_app_instruction, NULL)) {
        DR_ASSERT(false);
    }

    g_tls_idx = drmgr_register_tls_field();
    DR_ASSERT(g_tls_idx != -1);
    if (!dr_raw_tls_calloc(&g_tls_seg, &g_tls_offs, TLS_SLOT_COUNT, 0)) {
        DR_ASSERT(false);
    }
}
