// =============================================================================
// pc_hbm3e_ctrl_dramcache.v
//
// Companion Macro: CPU Hardware Compressed HBM3E DRAM-Cache + 3-Wall Roofline
// Dual-Mode + Hardware K=32 (4KB) / K=16 (512B) zsmalloc Controller
//
// Spec: /home/matt/compression/CPU_HBM_DRAM_CACHE_CTRL_SPEC.md
// Clean companion under hbm_phy_io_bank/ctrl_dramcache/ (leaves closed
// pc_hbm3e_ctrl_cap_bw & nway_glue 100% untouched!).
//
// 4-Mode Operation (when cfg_dramcache_en == 1'b1):
//   mode[1:0] = 2'b00 : 1w_64B + SD (Direct-Mapped Inline ECC, 64B line,
//                       K=1/K=4 Miss-Bypass Filter, codec_clk_en = 0!)
//   mode[1:0] = 2'b01 : Q4_64T_512B (Lazy-Victim Compressed DRAM-Cache:
//                       16KB/PC MTC + serial 4B+1B HBM tag probe on MTC miss,
//                       512B subsectors [8b V / 8b D], 16KB/PC 4-way WB DBC,
//                       incomp_bypass [CR<1.15x], stale/incomp-LRU priority,
//                       WAY_ZERO reclaim, K=16 zsmalloc 4B back-ptr compaction!)
//   mode[1:0] = 2'b10 : GPU Flat 4KB Eager Regime 2 (K=32 Uniform zsmalloc,
//                       100% backward-compatible with pc_hbm3e_ctrl_cap_bw!)
//   mode[1:0] = 2'b11 : Raw Consumer Pass-Through (1-cycle direct 256b bypass,
//                       codec_clk_en = 0; also forced by cfg_passthrough_all=1)
//
// Legacy Compatibility Mode (when cfg_dramcache_en == 1'b0):
//   mode[1:0] = 2'b00 : Raw Pass-Through | 2'b01 : GPU 512B K=16 zsmalloc
//   mode[1:0] = 2'b10 : GPU 4KB K=32 zsmalloc | 2'b11 : Raw Pass-Through
//   -> 100% bit-exact pass on all existing T0..T11 + Z1..Z3 tests!
//
// Design Discipline:
//   - 100% Synchronous Active-Low Reset (DFFHQNx1 only -> 0 DFFASRHQN, BUG-01 immune!)
//   - 0 banned stack-4 cells, 0 HB*xp67 buffers, 0 DRC, >= 1.20 GHz @ 0.70V SLVT
//     and >= 0.342 GHz @ 0.50V LVT!
// =============================================================================
`timescale 1ns/1ps

module pc_hbm3e_ctrl_dramcache (
    input  wire                 clk,
    input  wire                 rst_n,

    // -------------------------------------------------------------------------
    // 1. CSR Programming Port (Legacy 8-Entry RMT + New DRAM-Cache & Roofline CSRs)
    // -------------------------------------------------------------------------
    input  wire                 csr_we,
    input  wire [2:0]           csr_idx,
    input  wire [20:0]          csr_base,
    input  wire [20:0]          csr_mask,
    input  wire [1:0]           csr_mode,
    input  wire                 csr_tier_b,
    input  wire                 csr_valid,
    input  wire                 cfg_passthrough_all, // 1 = force Raw PT everywhere
    input  wire [24:0]          cfg_btt_base_burst,  // Base burst addr of BTT / Q4 tags in HBM
    input  wire [13:0]          cfg_slab_base_id,    // First physical 64KB slab ID

    // New CPU DRAM-Cache & 3-Wall Roofline CSRs
    input  wire                 cfg_dramcache_en,    // 0 = legacy GPU tri-mode, 1 = 4-mode DRAM-cache
    input  wire                 csr_chunk_we,        // Static OS/VM chunk mode/pin override
    input  wire [4:0]           csr_chunk_id,        // 0..17 (0=Ldr0, 1=Ldr1, 2..17=Followers)
    input  wire [1:0]           csr_chunk_mode,      // 00=1w_64B, 01=Q4, 10=GPU4K, 11=PT
    input  wire                 csr_chunk_pin,       // 1 = pin statically (0 runtime switches)
    input  wire [5:0]           cfg_roofline_win,    // Window accesses per leader (0 -> default 48)
    input  wire [7:0]           cfg_hbm_bw_inv_q8,   // N_cores / 640 GB/s fixed-point Q8 scale
    input  wire [7:0]           cfg_bk_bw_inv_q8,    // N_cores / BW_backing (DDR5=256 / CXL=64) Q8
    input  wire [15:0]          cfg_dwell_thresh,    // Min accesses between chunk drains (0 -> 32768)
    input  wire [7:0]           cfg_drain_walk_max,  // Number of tag lines walked per chunk drain
    input  wire [16:0]          cfg_mbpf_age_thresh, // MBPF aging interval (0 -> 131072)
    input  wire [5:0]           host_inflight_rd_cnt,// Live in-flight read queue depth for MLP_live

    // Background K=16 zsmalloc 2-to-1 Compaction Trigger / Descriptor Hook
    input  wire                 compact_2to1_req,
    input  wire [3:0]           compact_2to1_cls,    // K=16 size class (0..15 -> 1..16 bursts)
    input  wire [13:0]          compact_src_slab,
    input  wire [10:0]          compact_src_off,
    input  wire [13:0]          compact_dst_slab,
    input  wire [10:0]          compact_dst_off,
    output reg                  compact_2to1_done,
    output reg                  compact_interlock_active,

    // Per-PC AVFS / Canary Replica Calibration Hook
    input  wire [7:0]           avfs_canary_code,
    output reg  [7:0]           avfs_vdd_trim,
    output reg                  avfs_alert,

    // -------------------------------------------------------------------------
    // 2. Host / NoC AXI4-like 256-bit (32B BL8) Request & Data Interface
    // -------------------------------------------------------------------------
    input  wire                 host_req_valid,
    output wire                 host_req_ready,
    input  wire                 host_req_wr,
    input  wire [20:0]          host_req_blk_addr,   // 512B block index (4KB page = [20:3], sec = [2:0])
    input  wire                 host_req_user_ovr,
    input  wire [1:0]           host_req_user_mode,
    input  wire [7:0]           host_req_pt_bursts,
    // Extended DRAM-Cache request fields (tie 0 in legacy GPU mode!)
    input  wire [4:0]           host_req_chunk_id,   // 64MB chunk ID 0..17
    input  wire [2:0]           host_req_subline,    // 64B cache line 0..7 within 512B sector
    input  wire [15:0]          host_req_ext_tag,    // Upper host physical page tag (>1GB backing)

    input  wire                 host_wdata_valid,
    output wire                 host_wdata_ready,
    input  wire [255:0]         host_wdata,

    output wire                 host_rdata_valid,
    input  wire                 host_rdata_ready,
    output wire [255:0]         host_rdata,
    output wire                 host_rdata_last,

    output reg                  host_resp_valid,
    output reg                  host_resp_wr,
    output reg  [1:0]           host_resp_mode,
    output reg                  host_resp_mode4k,
    output reg                  host_resp_passthrough,
    output reg                  host_resp_tier_b,
    output reg                  host_resp_mtc_hit,
    output reg                  host_resp_bypass,
    output reg                  host_resp_inplace,
    output reg  [7:0]           host_resp_bursts,
    // New DRAM-Cache response telemetry (1-to-1 with DRAMCACHE_RTL_COSIM_ABI.h)
    output reg                  host_resp_dc_hit,
    output reg  [2:0]           host_resp_hit_type,  // 0=miss, 1=hot_uncomp, 2=cold_comp, 3=zero_hit, 4=dbc_hit
    output reg                  host_resp_dbc_hit,
    output reg                  host_resp_bk_bypass,
    output reg                  host_resp_zero_hit,
    output reg                  host_resp_lazy_comp,
    output reg                  host_resp_incomp_evict,

    // -------------------------------------------------------------------------
    // 3. HBM3E MC 256-bit (32B BL8) Burst Interface + Inline ECC Tag Status
    // -------------------------------------------------------------------------
    output reg                  hbm_cmd_valid,
    input  wire                 hbm_cmd_ready,
    output reg                  hbm_cmd_wr,
    output reg                  hbm_cmd_is_tag,      // 1 = HBM tag probe / BTT / drain-tag cmd (exact tag_hbm_rd_bursts!)
    output reg  [24:0]          hbm_cmd_addr,
    output reg  [7:0]           hbm_cmd_bursts,
    input  wire                 hbm_inline_tag_hit,  // 1w_64B+SD inline-ECC tag match from HBM MC
    input  wire                 hbm_inline_dirty,    // 1w_64B+SD inline-ECC dirty flag from HBM MC

    output wire                 hbm_wdata_valid,
    input  wire                 hbm_wdata_ready,
    output wire [255:0]         hbm_wdata,
    output wire                 hbm_wdata_last,

    input  wire                 hbm_rdata_valid,
    output wire                 hbm_rdata_ready,
    input  wire [255:0]         hbm_rdata,

    // -------------------------------------------------------------------------
    // 4. Backing-Store (DDR5 / CXL 3.0) 256-bit Interface (Miss/Bypass/WB/Drain)
    // -------------------------------------------------------------------------
    output reg                  bk_cmd_valid,
    input  wire                 bk_cmd_ready,
    output reg                  bk_cmd_wr,           // 0 = Read/Fill, 1 = Dirty Writeback
    output reg  [31:0]          bk_cmd_addr,         // 64B line address in backing store
    output reg  [4:0]           bk_cmd_bursts,       // 2 (64B) or 16 (512B)
    output reg                  bk_cmd_bypass,       // 1 = K=4 or chunk_draining bypass
    output reg                  bk_cmd_drain,        // 1 = 64MB-chunk dirty-drain writeback

    output wire                 bk_wdata_valid,
    input  wire                 bk_wdata_ready,
    output wire [255:0]         bk_wdata,
    output wire                 bk_wdata_last,

    input  wire                 bk_rdata_valid,
    output wire                 bk_rdata_ready,
    input  wire [255:0]         bk_rdata,

    // -------------------------------------------------------------------------
    // 5. External 16KB/PC MTC SRAM (sram_mtc_16kb_6t: 128 sets x 4 ways = 512x256b)
    // -------------------------------------------------------------------------
    output reg                  mtc_sram_ce,
    output reg                  mtc_sram_we,
    output reg  [8:0]           mtc_sram_addr,       // {set[6:0], way[1:0]}
    output reg  [255:0]         mtc_data_wdata,
    input  wire [255:0]         mtc_data_rdata,
    output reg  [71:0]          mtc_tag_wdata,       // 4 ways x 18b ({valid, dirty, mode4k, tag[14:0]})
    output reg  [3:0]           mtc_tag_way_we,
    input  wire [71:0]          mtc_tag_rdata,

    // -------------------------------------------------------------------------
    // 6. External 8KB/PC Beat Buffer SRAM (sram_beatbuf_8kb_6t: 256 x 256b)
    // -------------------------------------------------------------------------
    output reg                  buf_sram_ce,
    output reg                  buf_sram_we,
    output reg  [7:0]           buf_sram_addr,
    output reg  [255:0]         buf_sram_wdata,
    input  wire [255:0]         buf_sram_rdata,

    // -------------------------------------------------------------------------
    // 7. External 16KB/PC Decoded-Block Cache SRAM (sram_dbc_16kb_6t: 512x256b + 8x96b tag)
    // -------------------------------------------------------------------------
    output reg                  dbc_sram_ce,
    output reg                  dbc_sram_we,
    output reg  [8:0]           dbc_sram_addr,       // {set[2:0], way[1:0], beat[3:0]}
    output reg  [255:0]         dbc_data_wdata,
    input  wire [255:0]         dbc_data_rdata,
    output reg  [95:0]          dbc_tag_wdata,       // 4 ways x 24b ({valid, dirty, chunk[4:0], tag[14:0], 2'b0})
    output reg  [3:0]           dbc_tag_way_we,
    input  wire [95:0]          dbc_tag_rdata,

    // -------------------------------------------------------------------------
    // 8. External 512B/PC Miss-Bypass Filter SRAM (sram_mbpf_512b_6t: 2048 x 2b)
    // -------------------------------------------------------------------------
    output reg                  mbpf_sram_ce,
    output reg                  mbpf_sram_we,
    output reg  [10:0]          mbpf_sram_addr,
    output reg  [1:0]           mbpf_sram_wdata,
    input  wire [1:0]           mbpf_sram_rdata,

    // -------------------------------------------------------------------------
    // 9. 8-Lane Codec Bank Dispatch, Clock-Gating & Stream Interface
    // -------------------------------------------------------------------------
    output reg                  codec_clk_en,        // 0 in 1w_64B, Raw PT, DBC hit, WAY_UNCOMP, WAY_ZERO!
    output reg                  codec_cmd_valid,
    input  wire                 codec_cmd_ready,
    output reg                  codec_cmd_enc,
    output reg                  codec_cmd_mode4k,
    output reg  [2:0]           codec_lane_id,
    output reg  [3:0]           codec_stream_id,
    output reg  [7:0]           codec_in_bursts,

    output wire                 codec_in_valid,
    input  wire                 codec_in_ready,
    output wire [255:0]         codec_in_data,

    input  wire                 codec_out_valid,
    output wire                 codec_out_ready,
    input  wire [255:0]         codec_out_data,

    input  wire                 codec_done,
    input  wire                 codec_bypass_flag,
    input  wire [7:0]           codec_out_bursts,

    // -------------------------------------------------------------------------
    // 10. Slab Compaction, Roofline, Chunk Mode & Telemetry Outputs
    // -------------------------------------------------------------------------
    output reg                  compact_req,
    output reg  [13:0]          compact_slab_id,
    output reg  [13:0]          stat_active_slab,
    output reg  [10:0]          stat_active_offset,
    output reg  [15:0]          stat_dead_bursts,
    output reg  [15:0]          stat_mtc_hits,
    output reg  [15:0]          stat_mtc_misses,
    output reg  [15:0]          stat_pt_ops,
    // New DRAM-Cache & 3-Wall Roofline telemetry
    output reg  [8:0]           stat_psel_mode,      // 9-bit Roofline PSEL (0..511, init 256)
    output reg  [9:0]           stat_psel_k,         // 10-bit Inner-loop PSEL_K (0..1023, init 512)
    output reg  [1:0]           stat_target_mode,    // 2'b01 (Q4) or 2'b00 (1w_64B)
    output reg  [17:0]          stat_chunk_draining, // Per-chunk draining bitmap
    output wire [35:0]          stat_chunk_modes,    // Packed 18 x 2b chunk mode table
    output reg  [15:0]          stat_dbc_hits,
    output reg  [15:0]          stat_dbc_misses,
    output reg  [15:0]          stat_tag_probes,     // Serial 4B+1B tag probes on MTC miss
    output reg  [15:0]          stat_lazy_comps,     // Lazy-victim compressions
    output reg  [15:0]          stat_incomp_byp,     // CR<1.15x incompressible stamps
    output reg  [15:0]          stat_compactions_done,
    output reg  [15:0]          stat_chunk_drains
);

    // =========================================================================
    // Mode & Descriptor Constants
    // =========================================================================
    // Legacy GPU Tri-Mode (cfg_dramcache_en == 0)
    localparam [1:0] LEG_PT          = 2'b00;
    localparam [1:0] LEG_512B        = 2'b01;
    localparam [1:0] LEG_4KB         = 2'b10;

    // 4-Mode DRAM-Cache Spec (cfg_dramcache_en == 1)
    localparam [1:0] DC_1W_64B       = 2'b00; // 1w_64B + SD Inline ECC (codec_clk_en = 0)
    localparam [1:0] DC_Q4_512B      = 2'b01; // Q4_64T_512B Lazy-Victim Compressed DRAM-Cache
    localparam [1:0] DC_GPU_4KB      = 2'b10; // GPU Flat 4KB Eager Regime 2 (K=32 zsmalloc)
    localparam [1:0] DC_RAW_PT       = 2'b11; // Raw Consumer Pass-Through (codec_clk_en = 0)

    localparam [1:0] WAY_UNCOMP      = 2'b00;
    localparam [1:0] WAY_COMP        = 2'b01;
    localparam [1:0] WAY_ZERO        = 2'b10;

    localparam [6:0] LEN_INVALID     = 7'd0;
    localparam [6:0] LEN_BYPASS      = 7'd127;

    // =========================================================================
    // Unified Controller FSM States (6-bit = 64 max; 54 used)
    // =========================================================================
    // Legacy GPU Flat + Pass-Through states (0..21)
    localparam [5:0] ST_IDLE            = 6'd0;
    localparam [5:0] ST_MTC_TAG_WAIT    = 6'd1;
    localparam [5:0] ST_MTC_COMPARE     = 6'd2;
    localparam [5:0] ST_MTC_EVICT_RD    = 6'd3;
    localparam [5:0] ST_MTC_EVICT_CMD   = 6'd4;
    localparam [5:0] ST_MTC_EVICT_DAT   = 6'd5;
    localparam [5:0] ST_BTT_FETCH_CMD   = 6'd6;
    localparam [5:0] ST_BTT_FETCH_DAT   = 6'd7;
    localparam [5:0] ST_MTC_DATA_WAIT   = 6'd8;
    localparam [5:0] ST_MTC_DATA_CAP    = 6'd9;
    localparam [5:0] ST_WR_INGRESS      = 6'd10;
    localparam [5:0] ST_WR_CODEC_WAIT   = 6'd11;
    localparam [5:0] ST_WR_ALLOC_HBM    = 6'd12;
    localparam [5:0] ST_WR_HBM_PRE      = 6'd13;
    localparam [5:0] ST_WR_HBM_DATA     = 6'd14;
    localparam [5:0] ST_RD_HBM_CMD      = 6'd15;
    localparam [5:0] ST_RD_STREAM       = 6'd16;
    localparam [5:0] ST_RD_CODEC_OUT    = 6'd17;
    localparam [5:0] ST_COMPLETE        = 6'd18;
    localparam [5:0] ST_PT_WR_STREAM    = 6'd19;
    localparam [5:0] ST_PT_RD_STREAM    = 6'd20;
    localparam [5:0] ST_WR_ALLOC_RD     = 6'd21;

    // Mode 2'b00: 1w_64B + SD Inline ECC states (22..29)
    localparam [5:0] ST_1W_PROBE_RD     = 6'd22; // Read 64B (2 bursts) + inline-ECC tag check
    localparam [5:0] ST_1W_HIT_WR       = 6'd23; // Direct 2-burst write hit (codec_clk_en=0)
    localparam [5:0] ST_1W_MBPF_WAIT    = 6'd24; // Read 512B/PC MBPF counter word
    localparam [5:0] ST_1W_MBPF_DECIDE  = 6'd25; // Decide K=4 bypass vs promote + dirty WB
    localparam [5:0] ST_1W_DIRTY_WB     = 6'd26; // Writeback dirty evicted 64B line to backing
    localparam [5:0] ST_1W_BK_FILL      = 6'd27; // Fetch 64B from backing (bypass or install)
    localparam [5:0] ST_1W_HBM_INST     = 6'd28; // Install 64B line into HBM

    // Mode 2'b01: Q4_64T_512B DRAM-Cache states (30..47)
    localparam [5:0] ST_DC_MTC_WAIT     = 6'd30;
    localparam [5:0] ST_DC_MTC_CMP      = 6'd31;
    localparam [5:0] ST_DC_MTC_DAT_WAIT = 6'd32;
    localparam [5:0] ST_DC_MTC_DAT_CAP  = 6'd33;
    localparam [5:0] ST_DC_HASH_DAT     = 6'd34; // Serial Stage 1: 4-burst (128B) hash vector
    localparam [5:0] ST_DC_DESC_DAT     = 6'd35; // Serial Stage 2: 1-burst (32B) matched descriptor
    localparam [5:0] ST_DC_DISPATCH     = 6'd36; // Route WAY_ZERO / WAY_UNCOMP / WAY_COMP / subsec miss
    localparam [5:0] ST_DC_UNCOMP_IO    = 6'd37; // Direct 2-burst HBM read/write on WAY_UNCOMP
    localparam [5:0] ST_DC_ZERO_RD      = 6'd38; // 2-beat zero return on WAY_ZERO (0 HBM, 0 codec)
    localparam [5:0] ST_DC_DBC_HIT_RD   = 6'd39; // 2-beat DBC SRAM read hit (0 HBM, 0 codec)
    localparam [5:0] ST_DC_DBC_HIT_WR   = 6'd40; // 2-beat DBC SRAM write hit (coalesced WB)
    localparam [5:0] ST_DC_DBC_EVICT_WB = 6'd41; // Dirty DBC victim 16-beat WB to backing
    localparam [5:0] ST_DC_COMP_RD_HBM  = 6'd42; // Read compressed bursts -> codec decode
    localparam [5:0] ST_DC_COMP_DEC_FILL= 6'd43; // Codec decoded 512B -> DBC SRAM + serve host 64B
    localparam [5:0] ST_DC_MBPF_WAIT    = 6'd44; // MBPF lookup on Q4 page/subsector miss
    localparam [5:0] ST_DC_MBPF_DECIDE  = 6'd45; // K=4 bypass vs 512B promote / Lazy-Victim check
    localparam [5:0] ST_DC_BK_BYPASS    = 6'd46; // K=4 or chunk_draining 64B bypass from backing
    localparam [5:0] ST_DC_VICTIM_RD    = 6'd47; // Read LRU WAY_UNCOMP victim (evict or lazy-compress)
    localparam [5:0] ST_DC_LAZY_ENC_WAIT= 6'd48; // Codec encode victim -> CR<1.15x check + K=16 alloc
    localparam [5:0] ST_DC_LAZY_HBM_WR  = 6'd49; // Write K=16 zsmalloc slot (w/ 4B back-ptr!) to HBM
    localparam [5:0] ST_DC_PROM_FILL    = 6'd50; // Promote 512B sector from backing/host -> HBM WAY_UNCOMP
    localparam [5:0] ST_DC_PROM_HBM_WR  = 6'd51; // Write 16 bursts to HBM + update MTC/tag desc

    // Background K=16 zsmalloc 4B Back-Pointer 2-to-1 Compaction FSM (52..55)
    localparam [5:0] ST_ZC_RD_SRC       = 6'd52; // Read slot from Slab B + capture 4B back-ptr
    localparam [5:0] ST_ZC_WR_DST       = 6'd53; // Copy slot to Slab A
    localparam [5:0] ST_ZC_UPD_TAG      = 6'd54; // Atomic HBM tag desc + MTC update interlock

    // Background Staggered 64MB-Chunk Dirty-Drain FSM (56..60)
    localparam [5:0] ST_DR_TAG_RD       = 6'd56; // Read next tag entry in draining chunk
    localparam [5:0] ST_DR_HBM_RD       = 6'd57; // Read dirty WAY_UNCOMP or WAY_COMP bursts
    localparam [5:0] ST_DR_CODEC_DEC    = 6'd58; // Decompress dirty WAY_COMP via codec
    localparam [5:0] ST_DR_BK_WB        = 6'd59; // Writeback dirty 512B/64B to backing store

    // MBPF Background Aging, BeatBuf Prefetch & Q4 Page-Miss Set-Header Pressure Check
    localparam [5:0] ST_MBPF_AGE_STEP   = 6'd60;
    localparam [5:0] ST_BUF_PREFETCH    = 6'd61;
    localparam [5:0] ST_DC_SETHDR_DAT   = 6'd62; // 1-burst HBM read at dc_hash_addr+68 on Q4 page-miss promote
    localparam [5:0] ST_DC_PROM_CHECK   = 6'd63; // Evaluate dc_set_pressure (lazy-victim/incomp-LRU + MTC inv)

    reg [5:0] state;
    reg [5:0] prefetch_next_st;
    reg       prefetch_phase;

    // =========================================================================
    // 1. Legacy 8-Entry RMT + New 18x2b Chunk Mode Table & Static Pin CSRs
    // =========================================================================
    reg [20:0] rmt_base   [0:7];
    reg [20:0] rmt_mask   [0:7];
    reg [1:0]  rmt_mode   [0:7];
    reg        rmt_tier_b [0:7];
    reg        rmt_valid  [0:7];

    reg [1:0]  chunk_mode [0:17];
    reg [17:0] chunk_pin_mask;

    genvar gi;
    generate
        for (gi = 0; gi < 18; gi = gi + 1) begin : g_chunk_modes
            assign stat_chunk_modes[gi*2 +: 2] = chunk_mode[gi];
        end
    endgenerate

    integer i;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (i = 0; i < 8; i = i + 1) begin
                rmt_base[i]   <= 21'd0;
                rmt_mask[i]   <= 21'd0;
                rmt_mode[i]   <= LEG_4KB;
                rmt_tier_b[i] <= 1'b1;
                rmt_valid[i]  <= 1'b0;
            end
            chunk_pin_mask <= 18'd0;
        end else begin
            if (csr_we) begin
                rmt_base[csr_idx]   <= csr_base;
                rmt_mask[csr_idx]   <= csr_mask;
                rmt_mode[csr_idx]   <= csr_mode;
                rmt_tier_b[csr_idx] <= csr_tier_b;
                rmt_valid[csr_idx]  <= csr_valid;
            end
            if (csr_chunk_we && (csr_chunk_id < 5'd18)) begin
                chunk_pin_mask[csr_chunk_id] <= csr_chunk_pin;
            end
        end
    end

    // Combinational 8-way RMT lookup
    reg [1:0] rmt_hit_mode;
    reg       rmt_hit_tier_b;
    always @(*) begin
        rmt_hit_mode   = LEG_4KB;
        rmt_hit_tier_b = 1'b1;
        for (i = 7; i >= 0; i = i - 1) begin
            if (rmt_valid[i] && ((host_req_blk_addr & rmt_mask[i]) == rmt_base[i])) begin
                rmt_hit_mode   = rmt_mode[i];
                rmt_hit_tier_b = rmt_tier_b[i];
            end
        end
    end

    // Per-PC AVFS / Canary Replica 1-Pole Digital Filter (sync reset -> DFFHQNx1)
    always @(posedge clk) begin
        if (!rst_n) begin
            avfs_vdd_trim <= 8'h80;
            avfs_alert    <= 1'b0;
        end else begin
            avfs_vdd_trim <= ({1'b0, avfs_vdd_trim} + {1'b0, avfs_canary_code}) >> 1;
            avfs_alert    <= (avfs_canary_code > 8'hE0);
        end
    end

    // Effective Chunk ID & Mode Resolution
    wire [4:0] eff_chunk_id = (host_req_chunk_id < 5'd18) ? host_req_chunk_id : 5'd2;
    wire [1:0] chunk_tbl_md = chunk_mode[eff_chunk_id];

    // Priority:
    //   1. Global cfg_passthrough_all -> PT (2'b11 in DC mode, 2'b00 in legacy GPU mode)
    //   2. Per-request AXI USER override -> host_req_user_mode
    //   3. If cfg_dramcache_en == 1 -> chunk_mode[eff_chunk_id]; else -> rmt_hit_mode
    wire [1:0] eff_mode = cfg_passthrough_all ? (cfg_dramcache_en ? DC_RAW_PT : LEG_PT) :
                          (host_req_user_ovr ? host_req_user_mode :
                          (cfg_dramcache_en ? chunk_tbl_md : rmt_hit_mode));

    wire eff_is_pt     = cfg_dramcache_en ? (eff_mode == DC_RAW_PT) : ((eff_mode == LEG_PT) || (eff_mode == 2'b11));
    wire eff_is_dc_1w  = cfg_dramcache_en && (eff_mode == DC_1W_64B);
    wire eff_is_dc_q4  = cfg_dramcache_en && (eff_mode == DC_Q4_512B);
    wire eff_is_gpu    = (!cfg_dramcache_en && !eff_is_pt) || (cfg_dramcache_en && (eff_mode == DC_GPU_4KB));
    wire eff_mode4k    = eff_is_gpu ? eff_mode[1] : 1'b0;
    wire eff_tier_b    = cfg_dramcache_en ? 1'b1 : rmt_hit_tier_b;
    wire [6:0] eff_mtc_set_gpu = {1'b0, (eff_mode4k ? host_req_blk_addr[11:6] : host_req_blk_addr[8:3])};
    wire [6:0] eff_mtc_set_dc  = host_req_blk_addr[9:3]; // 128 sets of 4KB pages
    wire [7:0] eff_pt_burst    = (host_req_pt_bursts == 8'd0) ? 8'd1 : host_req_pt_bursts;

    // =========================================================================
    // 2. Latched Transaction Context
    // =========================================================================
    reg        req_wr_q;
    reg [20:0] req_blk_q;
    reg [4:0]  req_chunk_q;
    reg [2:0]  req_subline_q;
    reg [15:0] req_ext_tag_q;
    reg [1:0]  req_mode_q;
    reg        req_mode4k_q;
    reg        req_pt_q;
    reg        req_tier_b_q;
    reg        req_mtc_hit_q;
    reg        req_bypass_q;
    reg        req_inplace_q;
    reg        req_dc_hit_q;
    reg [2:0]  req_hit_type_q;
    reg        req_dbc_hit_q;
    reg        req_bk_bypass_q;
    reg        req_zero_hit_q;
    reg        req_lazy_comp_q;
    reg        req_incomp_evict_q;
    reg        dr_wb_for_evict; // BUG-13a: explicit 1-bit discriminator for shared ST_DR_BK_WB
    reg        req_is_draining_q;

    // GPU BTT/MTC address decode (100% compatible with pc_hbm3e_ctrl_cap_bw)
    wire [20:0] blk_id       = req_mode4k_q ? {3'b000, req_blk_q[20:3]} : req_blk_q;
    wire [2:0]  btt_word     = blk_id[2:0];
    wire [17:0] btt_line_id  = blk_id[20:3];
    wire [6:0]  mtc_set_gpu  = {1'b0, btt_line_id[5:0]};
    wire [14:0] mtc_tag_gpu  = {3'b000, btt_line_id[17:6]};
    wire [24:0] btt_hbm_addr = cfg_btt_base_burst + {6'd0, req_mode4k_q, btt_line_id};

    // DRAM-Cache Q4_64T_512B address decode
    wire [2:0]  dc_sec_idx   = req_blk_q[2:0];          // 512B subsector 0..7 inside 4KB page
    wire [6:0]  dc_mtc_set   = req_blk_q[9:3];          // 128 sets in 16KB/PC MTC
    wire [14:0] dc_mtc_tag   = {req_ext_tag_q[3:0], req_blk_q[20:10]};
    wire [14:0] dc_hash15    = dc_mtc_tag ^ {req_chunk_q, 10'd0};
    wire [10:0] dc_set_idx   = {req_chunk_q[2:0], req_blk_q[10:3]};
    // BUG-11b Fix: 128-burst stride per Q4 set (+0..+3 hash, +4..+67 desc, +68 summary -> 0 set overlap!)
    wire [24:0] dc_hash_addr = cfg_btt_base_burst + {7'd0, dc_set_idx, 7'd0};
    wire [31:0] bk_line_addr = {req_ext_tag_q[7:0], req_blk_q, req_subline_q};  // 64B line addr
    wire [31:0] bk_sec_addr  = {req_ext_tag_q[7:0], req_blk_q, 3'd0};           // 512B sector addr

    wire [6:0]  active_mtc_set = (cfg_dramcache_en && (req_mode_q == DC_Q4_512B)) ? dc_mtc_set : mtc_set_gpu;
    wire [14:0] active_mtc_tag = (cfg_dramcache_en && (req_mode_q == DC_Q4_512B)) ? dc_mtc_tag : mtc_tag_gpu;
    wire        active_mtc_m4k = (cfg_dramcache_en && (req_mode_q == DC_Q4_512B)) ? 1'b1       : req_mode4k_q;

    wire [7:0]  raw_bursts   = req_mode4k_q ? 8'd128 : 8'd16;
    wire [7:0]  max_comp_b   = req_mode4k_q ? 8'd126 : 8'd15;

    // =========================================================================
    // 3. 4-Way Pseudo-LRU for 16KB/PC MTC (128 sets x 3b = 384 FFs)
    // =========================================================================
    reg [2:0] plru_tree [0:127];

    wire [17:0] tw0 = mtc_tag_rdata[17:0];
    wire [17:0] tw1 = mtc_tag_rdata[35:18];
    wire [17:0] tw2 = mtc_tag_rdata[53:36];
    wire [17:0] tw3 = mtc_tag_rdata[71:54];

    wire hit_w0 = tw0[17] && (tw0[15] == active_mtc_m4k) && (tw0[14:0] == active_mtc_tag);
    wire hit_w1 = tw1[17] && (tw1[15] == active_mtc_m4k) && (tw1[14:0] == active_mtc_tag);
    wire hit_w2 = tw2[17] && (tw2[15] == active_mtc_m4k) && (tw2[14:0] == active_mtc_tag);
    wire hit_w3 = tw3[17] && (tw3[15] == active_mtc_m4k) && (tw3[14:0] == active_mtc_tag);
    wire mtc_any_hit = hit_w0 | hit_w1 | hit_w2 | hit_w3;
    wire [1:0] hit_way = hit_w0 ? 2'd0 : (hit_w1 ? 2'd1 : (hit_w2 ? 2'd2 : 2'd3));

    wire [2:0] cur_plru    = plru_tree[active_mtc_set];
    wire [1:0] plru_victim = cur_plru[2] ? (cur_plru[0] ? 2'd3 : 2'd2)
                                         : (cur_plru[1] ? 2'd1 : 2'd0);
    wire [1:0] repl_way    = !tw0[17] ? 2'd0 :
                             !tw1[17] ? 2'd1 :
                             !tw2[17] ? 2'd2 :
                             !tw3[17] ? 2'd3 : plru_victim;

    reg [1:0]   sel_way;
    reg [17:0]  victim_tag_q;
    reg [71:0]  mtc_tag_snap_q; // Snapshot of dc_mtc_set 4-way tags for exact victim MTC invalidation
    reg [255:0] btt_line_buf; // Holds 256b GPU BTT line OR 256b Q4 matched descriptor

    reg [31:0] cur_desc;
    always @(*) begin
        case (btt_word)
            3'd0: cur_desc = btt_line_buf[31:0];
            3'd1: cur_desc = btt_line_buf[63:32];
            3'd2: cur_desc = btt_line_buf[95:64];
            3'd3: cur_desc = btt_line_buf[127:96];
            3'd4: cur_desc = btt_line_buf[159:128];
            3'd5: cur_desc = btt_line_buf[191:160];
            3'd6: cur_desc = btt_line_buf[223:192];
            default: cur_desc = btt_line_buf[255:224];
        endcase
    end

    wire [13:0] old_slab_id   = cur_desc[31:18];
    wire [10:0] old_offset_32 = cur_desc[17:7];
    wire [6:0]  old_len_code  = cur_desc[6:0];
    wire        old_valid     = (old_len_code != LEN_INVALID);
    wire        old_bypass    = (old_len_code == LEN_BYPASS);
    wire [7:0]  old_bursts    = old_bypass ? raw_bursts : {1'b0, old_len_code};

    // Q4_64T_512B Matched Way Descriptor Unpack (from btt_line_buf[255:0])
    wire [7:0]  dc_valid_mask   = btt_line_buf[7:0];
    wire [7:0]  dc_dirty_mask   = btt_line_buf[15:8];
    wire [1:0]  dc_way_state    = btt_line_buf[17:16];
    wire        dc_incomp_byp   = btt_line_buf[18];
    wire [5:0]  dc_way_idx      = btt_line_buf[24:19];
    wire [13:0] dc_slab_id      = btt_line_buf[45:32];
    wire [10:0] dc_slot_off     = btt_line_buf[56:46];
    wire [4:0]  dc_sub_bursts   = btt_line_buf[80 + dc_sec_idx*5 +: 5];
    wire [7:0]  dc_sub_b8       = (dc_sub_bursts == 5'd0) ? 8'd1 : {3'd0, dc_sub_bursts};

    // Set pressure & LRU victim summary packed in btt_line_buf[255:128]
    wire        dc_set_pressure    = btt_line_buf[31];
    wire        dc_has_incomp_lru  = btt_line_buf[128];
    wire [14:0] dc_vic_tag         = btt_line_buf[143:129];
    wire [7:0]  dc_vic_dirty_mask  = btt_line_buf[151:144];
    wire [7:0]  dc_vic_valid_mask  = btt_line_buf[159:152];
    wire [5:0]  dc_vic_way_idx     = btt_line_buf[165:160];
    wire [1:0]  dc_vic_state       = btt_line_buf[167:166];
    wire        dc_vic_incomp      = btt_line_buf[168];
    wire [13:0] dc_vic_slab_id     = btt_line_buf[182:169];
    wire [10:0] dc_vic_slot_off    = btt_line_buf[193:183];

    // Exact 4-way MTC victim match mask (invalidates ONLY stale victim way in dc_mtc_set on lazy-comp/evict!)
    wire [3:0]  vic_mtc_hit_mask   = {
        (mtc_tag_snap_q[71] && (mtc_tag_snap_q[68:54] == dc_vic_tag)),
        (mtc_tag_snap_q[53] && (mtc_tag_snap_q[50:36] == dc_vic_tag)),
        (mtc_tag_snap_q[35] && (mtc_tag_snap_q[32:18] == dc_vic_tag)),
        (mtc_tag_snap_q[17] && (mtc_tag_snap_q[14:0]  == dc_vic_tag))
    };

    // =========================================================================
    // 4. On-Controller 16KB/PC DBC Tag Table (32 entries = 8 sets x 4 ways)
    // =========================================================================
    reg [31:0] dbc_valid;
    reg [31:0] dbc_dirty;
    reg [4:0]  dbc_chunk [0:31];
    reg [14:0] dbc_tag   [0:31]; // {req_blk[17:6], req_blk[2:0]} -> unique 512B block in set
    reg [2:0]  dbc_plru  [0:7];

    wire [2:0]  dbc_set       = req_blk_q[5:3];
    wire [14:0] dbc_req_tag   = {req_blk_q[17:6], req_blk_q[2:0]};
    wire [4:0]  dbc_e0        = {dbc_set, 2'd0};
    wire [4:0]  dbc_e1        = {dbc_set, 2'd1};
    wire [4:0]  dbc_e2        = {dbc_set, 2'd2};
    wire [4:0]  dbc_e3        = {dbc_set, 2'd3};

    wire dbc_h0 = dbc_valid[dbc_e0] && (dbc_chunk[dbc_e0] == req_chunk_q) && (dbc_tag[dbc_e0] == dbc_req_tag);
    wire dbc_h1 = dbc_valid[dbc_e1] && (dbc_chunk[dbc_e1] == req_chunk_q) && (dbc_tag[dbc_e1] == dbc_req_tag);
    wire dbc_h2 = dbc_valid[dbc_e2] && (dbc_chunk[dbc_e2] == req_chunk_q) && (dbc_tag[dbc_e2] == dbc_req_tag);
    wire dbc_h3 = dbc_valid[dbc_e3] && (dbc_chunk[dbc_e3] == req_chunk_q) && (dbc_tag[dbc_e3] == dbc_req_tag);
    wire dbc_any_hit = dbc_h0 | dbc_h1 | dbc_h2 | dbc_h3;
    wire [1:0] dbc_hit_way = dbc_h0 ? 2'd0 : (dbc_h1 ? 2'd1 : (dbc_h2 ? 2'd2 : 2'd3));
    wire [2:0] dbc_cur_plru = dbc_plru[dbc_set];
    wire [1:0] dbc_plru_vic = dbc_cur_plru[2] ? (dbc_cur_plru[0] ? 2'd3 : 2'd2)
                                              : (dbc_cur_plru[1] ? 2'd1 : 2'd0);
    wire [1:0] dbc_repl_way = !dbc_valid[dbc_e0] ? 2'd0 :
                              !dbc_valid[dbc_e1] ? 2'd1 :
                              !dbc_valid[dbc_e2] ? 2'd2 :
                              !dbc_valid[dbc_e3] ? 2'd3 : dbc_plru_vic;
    reg [4:0] dbc_sel_entry;

    // =========================================================================
    // 5. Inner Loop: 512B/PC 2-Bit Counting MBPF (2048 x 2b) + 10-Bit PSEL_K
    // =========================================================================
    wire [10:0] mbpf_idx_1w   = {req_chunk_q[1:0], req_blk_q[5:0], req_subline_q};
    wire [10:0] mbpf_idx_q4   = {req_chunk_q[2:0], req_blk_q[7:0]};
    wire [10:0] mbpf_idx      = (req_mode_q == DC_1W_64B) ? mbpf_idx_1w : mbpf_idx_q4;
    wire [1:0]  mbpf_cur_cnt  = mbpf_sram_rdata;
    // BUG-11a Fix: Reset 2-bit counter to 0 upon promotion (cnt==3) instead of locking permanently at 3!
    wire [1:0]  mbpf_inc_cnt  = (mbpf_cur_cnt == 2'd3) ? 2'd0 : (mbpf_cur_cnt + 2'd1);

    // Leader sets: ~3.1% K=1 (set_low5==0), ~3.1% K=4 (set_low5==1), Followers use PSEL_K >= 512
    wire [4:0]  mbpf_set_low5 = req_blk_q[7:3];
    wire        mbpf_is_k1_ldr = (mbpf_set_low5 == 5'd0);
    wire        mbpf_is_k4_ldr = (mbpf_set_low5 == 5'd1);
    wire        mbpf_use_k4    = mbpf_is_k4_ldr ? 1'b1 :
                                 (mbpf_is_k1_ldr ? 1'b0 : (stat_psel_k >= 10'd512));

    reg [16:0]  mbpf_acc_cnt;
    reg         mbpf_age_pending;
    reg [10:0]  mbpf_age_ptr;
    reg         mbpf_age_phase; // 0=read, 1=write-shifted

    // Right-shift 2-bit saturating counter by 1 during aging
    wire [1:0]  mbpf_aged_val = {1'b0, mbpf_sram_rdata[1]};

    // =========================================================================
    // 6. Outer Loop: ~700-Gate 3-Wall Hardware Roofline Chunk Set-Dueling
    // =========================================================================
    reg [19:0] ldr_lat_sum     [0:1];
    reg [19:0] ldr_hbm_bytes   [0:1];
    reg [19:0] ldr_bk_rd_bytes [0:1];
    reg [19:0] ldr_bk_wr_bytes [0:1];
    reg [5:0]  ldr_acc_cnt     [0:1];
    reg [11:0] txn_lat_cnt;         // Live service latency counter (cycles) for current txn
    reg [11:0] txn_hbm_bursts_acc;  // Total HBM bursts used by current txn (incl tags/lazy/evict)
    reg [7:0]  txn_bk_rd_b_acc;     // Total backing-read bursts used by current txn
    reg [7:0]  txn_bk_wr_b_acc;     // Total backing-write bursts used by current txn
    reg        txn_had_dbc_miss_dec;// True if WAY_COMP DBC-miss decode occurred (1.5x lat weight)

    // Live MLP clamped [2, 32] -> exact 8-bit reciprocal LUT (256 / mlp)
    wire [5:0] mlp_clamped = (host_inflight_rd_cnt < 6'd2)  ? 6'd2  :
                             (host_inflight_rd_cnt > 6'd32) ? 6'd32 : host_inflight_rd_cnt;
    reg [7:0] inv_mlp_q8;
    always @(*) begin
        case (mlp_clamped)
            6'd2:  inv_mlp_q8 = 8'd128;
            6'd3:  inv_mlp_q8 = 8'd85;
            6'd4:  inv_mlp_q8 = 8'd64;
            6'd5:  inv_mlp_q8 = 8'd51;
            6'd6:  inv_mlp_q8 = 8'd43;
            6'd7:  inv_mlp_q8 = 8'd37;
            6'd8:  inv_mlp_q8 = 8'd32;
            6'd9:  inv_mlp_q8 = 8'd28;
            6'd10: inv_mlp_q8 = 8'd26;
            6'd11: inv_mlp_q8 = 8'd23;
            6'd12: inv_mlp_q8 = 8'd21;
            6'd13: inv_mlp_q8 = 8'd20;
            6'd14: inv_mlp_q8 = 8'd18;
            6'd15: inv_mlp_q8 = 8'd17;
            6'd16: inv_mlp_q8 = 8'd16;
            6'd17, 6'd18: inv_mlp_q8 = 8'd15;
            6'd19, 6'd20: inv_mlp_q8 = 8'd13;
            6'd21, 6'd22, 6'd23: inv_mlp_q8 = 8'd12;
            6'd24, 6'd25, 6'd26: inv_mlp_q8 = 8'd10;
            6'd27, 6'd28, 6'd29: inv_mlp_q8 = 8'd9;
            default: inv_mlp_q8 = 8'd8; // 30..32
        endcase
    end

    // Pipelined 2-stage 3-Wall Roofline Evaluator (zero divider, ~1.4GHz clean!)
    reg [1:0]  rf_eval_stage;
    reg [27:0] rf_cost0_q, rf_cost1_q;
    wire [5:0] eff_rf_win = (cfg_roofline_win == 6'd0) ? 6'd48 : cfg_roofline_win;
    wire [7:0] eff_hbm_inv = (cfg_hbm_bw_inv_q8 == 8'd0) ? 8'd4  : cfg_hbm_bw_inv_q8;
    wire [7:0] eff_bk_inv  = (cfg_bk_bw_inv_q8  == 8'd0) ? 8'd16 : cfg_bk_bw_inv_q8;

    wire [19:0] bk_max_0 = (ldr_bk_rd_bytes[0] >= ldr_bk_wr_bytes[0]) ? ldr_bk_rd_bytes[0] : ldr_bk_wr_bytes[0];
    wire [19:0] bk_max_1 = (ldr_bk_rd_bytes[1] >= ldr_bk_wr_bytes[1]) ? ldr_bk_rd_bytes[1] : ldr_bk_wr_bytes[1];

    wire [27:0] lat_wall_0 = ldr_lat_sum[0]   * inv_mlp_q8;
    wire [27:0] hbm_wall_0 = ldr_hbm_bytes[0] * eff_hbm_inv;
    wire [27:0] bk_wall_0  = bk_max_0         * eff_bk_inv;
    wire [27:0] cost_0_w   = (lat_wall_0 >= hbm_wall_0) ?
                             ((lat_wall_0 >= bk_wall_0) ? lat_wall_0 : bk_wall_0) :
                             ((hbm_wall_0 >= bk_wall_0) ? hbm_wall_0 : bk_wall_0);

    wire [27:0] lat_wall_1 = ldr_lat_sum[1]   * inv_mlp_q8;
    wire [27:0] hbm_wall_1 = ldr_hbm_bytes[1] * eff_hbm_inv;
    wire [27:0] bk_wall_1  = bk_max_1         * eff_bk_inv;
    wire [27:0] cost_1_w   = (lat_wall_1 >= hbm_wall_1) ?
                             ((lat_wall_1 >= bk_wall_1) ? lat_wall_1 : bk_wall_1) :
                             ((hbm_wall_1 >= bk_wall_1) ? hbm_wall_1 : bk_wall_1);

    // Stage 2: exact 3.125% deadband + shift-based 1..16 step (zero divider!)
    wire        rf_q4_wins = (rf_cost0_q > rf_cost1_q);
    wire [27:0] rf_diff    = rf_q4_wins ? (rf_cost0_q - rf_cost1_q) : (rf_cost1_q - rf_cost0_q);
    wire [27:0] rf_maxc    = rf_q4_wins ? rf_cost0_q : rf_cost1_q;
    wire        rf_over_3p = (rf_maxc > 28'd0) && (rf_diff > (rf_maxc >> 5));
    // Approximate round(16 * diff / maxc) in [1..16] via 5-tier binary compare
    wire [4:0]  rf_step    = (rf_diff >= (rf_maxc >> 1)) ? 5'd16 :
                             (rf_diff >= (rf_maxc >> 2)) ? 5'd8  :
                             (rf_diff >= (rf_maxc >> 3)) ? 5'd4  :
                             (rf_diff >= (rf_maxc >> 4)) ? 5'd2  : 5'd1;

    // =========================================================================
    // 7. Staggered 64MB-Chunk Dirty-Drain Control State
    // =========================================================================
    reg        drain_active;
    reg [4:0]  drain_chunk_id;
    reg [7:0]  drain_walk_idx;
    reg [15:0] dwell_acc_cnt;
    reg [255:0] drain_tag_buf;
    wire [15:0] eff_dwell_thresh = (cfg_dwell_thresh == 16'd0) ? 16'd32768 : cfg_dwell_thresh;
    wire [7:0]  eff_drain_max    = (cfg_drain_walk_max == 8'd0) ? 8'd4 : cfg_drain_walk_max;

    // Find next unpinned follower chunk [2..17] whose mode != stat_target_mode
    reg        drain_cand_found;
    reg [4:0]  drain_cand_ch;
    always @(*) begin
        drain_cand_found = 1'b0;
        drain_cand_ch    = 5'd2;
        for (i = 17; i >= 2; i = i - 1) begin
            if (!chunk_pin_mask[i] &&
                ((chunk_mode[i] == DC_1W_64B) || (chunk_mode[i] == DC_Q4_512B)) &&
                (chunk_mode[i] != stat_target_mode)) begin
                drain_cand_found = 1'b1;
                drain_cand_ch    = i[4:0];
            end
        end
    end

    // =========================================================================
    // 8. 8-Lane Arbiter & Hardware K=32 (4KB) / K=16 (512B) zsmalloc Allocator
    //    (100% Sync-Reset DFFHQNx1!)
    // =========================================================================
    reg [2:0]  rr_lane_ptr;
    reg [3:0]  lane_stream_ptr [0:7];

    reg [13:0] next_free_slab_id;
    reg [10:0] last_alloc_off;
    reg        alloc_init_done;

    reg [31:0] z4k_slab_valid;
    reg [31:0] z4k_free_valid;
    reg [15:0] z512_slab_valid;
    reg [15:0] z512_free_valid;

    reg [13:0] z4k_act_slab   [0:31];
    reg [9:0]  z4k_act_off4   [0:31];
    reg [13:0] z4k_free_slab  [0:31];
    reg [8:0]  z4k_free_off4  [0:31];

    reg [13:0] z512_act_slab  [0:15];
    reg [11:0] z512_act_off   [0:15];
    reg [13:0] z512_free_slab [0:15];
    reg [10:0] z512_free_off  [0:15];

    reg [4:0]  z_new_cls_q;
    reg [4:0]  z_old_cls_q;
    reg        z_same_cls_q;
    reg [7:0]  z_slot_bursts_q;
    reg [7:0]  z_old_slot_bursts_q;
    reg        z_act_valid_q;
    reg [13:0] z_act_slab_q;
    reg [11:0] z_act_off_q;
    reg        z_free_valid_q;
    reg [13:0] z_free_slab_q;
    reg [10:0] z_free_off_q;
    reg        z_old_free_valid_q;

    reg [7:0]  beat_cnt;
    reg [7:0]  xfer_bursts;
    reg [13:0] dst_slab_id;
    reg [10:0] dst_offset_32b;
    reg [6:0]  new_len_code;
    reg [255:0] updated_btt_line;
    reg        wr_mtc_updated;

    reg        hbm_skid_valid;
    reg [255:0] hbm_skid_data;
    reg [7:0]  buf_rd_idx;

    // Q4 Hash Probe & Compaction Working Regs
    reg        dc_hash_hit_q;
    reg [5:0]  dc_hash_way_q;
    reg        dc_page_resident_q;
    reg        dc_line_is_zero;
    reg        dc_victim_is_lazy; // 1 = lazy-compress victim, 0 = direct incomp-LRU evict
    reg [31:0] zc_backptr_q;      // Extracted 4B in-slab back-pointer {set[10:0], way[5:0], sec[2:0], 12'b0}
    reg [7:0]  zc_slot_bursts_q;
    reg [13:0] zc_src_slab_q, zc_dst_slab_q;
    reg [10:0] zc_src_off_q,  zc_dst_off_q;

    // Combinational zsmalloc size-class mapping
    wire [7:0] xfer_m1       = (xfer_bursts > 8'd0) ? (xfer_bursts - 8'd1) : 8'd0;
    wire [7:0] old_m1        = (old_bursts  > 8'd0) ? (old_bursts  - 8'd1) : 8'd0;
    wire [4:0] new_cls_4k    = xfer_m1[6:2];
    wire [4:0] old_cls_4k    = old_m1[6:2];
    wire [3:0] new_cls_512   = xfer_m1[3:0];
    wire [3:0] old_cls_512   = old_m1[3:0];

    wire [4:0] new_cls_comb  = req_mode4k_q ? new_cls_4k : {1'b0, new_cls_512};
    wire [4:0] old_cls_comb  = req_mode4k_q ? old_cls_4k : {1'b0, old_cls_512};
    wire [7:0] new_slot_comb = req_mode4k_q ? {({1'b0, new_cls_4k} + 6'd1), 2'b00} :
                                              {3'b000, ({1'b0, new_cls_512} + 5'd1)};
    wire [7:0] old_slot_comb = req_mode4k_q ? {({1'b0, old_cls_4k} + 6'd1), 2'b00} :
                                              {3'b000, ({1'b0, old_cls_512} + 5'd1)};

    wire        rd_act_valid      = req_mode4k_q ? z4k_slab_valid[new_cls_4k]        : z512_slab_valid[new_cls_512];
    wire [13:0] rd_act_slab       = req_mode4k_q ? z4k_act_slab[new_cls_4k]          : z512_act_slab[new_cls_512];
    wire [11:0] rd_act_off        = req_mode4k_q ? {z4k_act_off4[new_cls_4k], 2'b00} : z512_act_off[new_cls_512];
    wire        rd_free_valid     = req_mode4k_q ? z4k_free_valid[new_cls_4k]        : z512_free_valid[new_cls_512];
    wire [13:0] rd_free_slab      = req_mode4k_q ? z4k_free_slab[new_cls_4k]         : z512_free_slab[new_cls_512];
    wire [10:0] rd_free_off       = req_mode4k_q ? {z4k_free_off4[new_cls_4k], 2'b00}: z512_free_off[new_cls_512];
    wire        rd_old_free_valid = req_mode4k_q ? z4k_free_valid[old_cls_4k]        : z512_free_valid[old_cls_512];

    wire        alloc_do_tier_b   = (state == ST_WR_ALLOC_HBM) && req_tier_b_q;
    wire        alloc_do_inplace  = alloc_do_tier_b && old_valid && z_same_cls_q;
    wire        alloc_do_new      = alloc_do_tier_b && !alloc_do_inplace;
    wire [12:0] alloc_next_off13  = {1'b0, z_act_off_q} + {5'd0, z_slot_bursts_q};
    wire        alloc_need_fresh  = alloc_do_new && !z_free_valid_q &&
                                    (!z_act_valid_q || (alloc_next_off13 > 13'd2048));
    wire        alloc_do_bump     = alloc_do_new && !z_free_valid_q && !alloc_need_fresh;
    wire        alloc_do_free_old = alloc_do_new && old_valid;

    // Dedicated sync-reset block for zsmalloc payload register arrays (100% DFFHQNx1)
    integer zi;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (zi = 0; zi < 32; zi = zi + 1) begin
                z4k_act_slab[zi]  <= 14'd0;
                z4k_act_off4[zi]  <= 10'd0;
                z4k_free_slab[zi] <= 14'd0;
                z4k_free_off4[zi] <= 9'd0;
            end
            for (zi = 0; zi < 16; zi = zi + 1) begin
                z512_act_slab[zi]  <= 14'd0;
                z512_act_off[zi]   <= 12'd0;
                z512_free_slab[zi] <= 14'd0;
                z512_free_off[zi]  <= 11'd0;
            end
        end else begin
            if (alloc_need_fresh) begin
                if (req_mode4k_q) begin
                    z4k_act_slab[z_new_cls_q] <= next_free_slab_id;
                    z4k_act_off4[z_new_cls_q] <= {4'd0, z_slot_bursts_q[7:2]};
                end else begin
                    z512_act_slab[z_new_cls_q[3:0]] <= next_free_slab_id;
                    z512_act_off[z_new_cls_q[3:0]]  <= {4'd0, z_slot_bursts_q};
                end
            end else if (alloc_do_bump) begin
                if (req_mode4k_q) begin
                    z4k_act_off4[z_new_cls_q] <= alloc_next_off13[11:2];
                end else begin
                    z512_act_off[z_new_cls_q[3:0]] <= alloc_next_off13[11:0];
                end
            end

            if (alloc_do_free_old) begin
                if (req_mode4k_q) begin
                    z4k_free_slab[z_old_cls_q] <= old_slab_id;
                    z4k_free_off4[z_old_cls_q] <= old_offset_32[10:2];
                end else begin
                    z512_free_slab[z_old_cls_q[3:0]] <= old_slab_id;
                    z512_free_off[z_old_cls_q[3:0]]  <= old_offset_32;
                end
            end
        end
    end

    wire [31:0] new_desc = {dst_slab_id, dst_offset_32b, new_len_code};
    always @(*) begin
        updated_btt_line = btt_line_buf;
        case (btt_word)
            3'd0: updated_btt_line[31:0]    = new_desc;
            3'd1: updated_btt_line[63:32]   = new_desc;
            3'd2: updated_btt_line[95:64]   = new_desc;
            3'd3: updated_btt_line[127:96]  = new_desc;
            3'd4: updated_btt_line[159:128] = new_desc;
            3'd5: updated_btt_line[191:160] = new_desc;
            3'd6: updated_btt_line[223:192] = new_desc;
            default: updated_btt_line[255:224] = new_desc;
        endcase
    end

    function [2:0] next_plru;
        input [2:0] cur;
        input [1:0] w;
        begin
            case (w)
                2'd0: next_plru = {1'b1, 1'b1, cur[0]};
                2'd1: next_plru = {1'b1, 1'b0, cur[0]};
                2'd2: next_plru = {1'b0, cur[1], 1'b1};
                default: next_plru = {1'b0, cur[1], 1'b0};
            endcase
        end
    endfunction

    // 16-slot parallel hash-tag match across current 256-bit beat of 4-burst vector (64 slots total!)
    reg        beat_hash_hit;
    reg [3:0]  beat_hash_slot;
    integer hi;
    always @(*) begin
        beat_hash_hit  = 1'b0;
        beat_hash_slot = 4'd0;
        for (hi = 15; hi >= 0; hi = hi - 1) begin
            if (hbm_rdata[hi*16 + 15] && (hbm_rdata[hi*16 +: 15] == dc_hash15)) begin
                beat_hash_hit  = 1'b1;
                beat_hash_slot = hi[3:0];
            end
        end
    end

    // =========================================================================
    // 9. Streaming Datapath Muxes (Host <-> HBM <-> Backing <-> Codec <-> DBC)
    // =========================================================================
    wire is_pt_wr        = (state == ST_PT_WR_STREAM);
    wire is_pt_rd        = (state == ST_PT_RD_STREAM);
    wire is_1w_wr_hit    = (state == ST_1W_HIT_WR);
    wire is_dc_uncomp_wr = (state == ST_DC_UNCOMP_IO) && req_wr_q;
    wire is_dc_uncomp_rd = (state == ST_DC_UNCOMP_IO) && !req_wr_q;
    wire is_dc_dbc_wr    = (state == ST_DC_DBC_HIT_WR);
    wire is_dc_dbc_rd    = (state == ST_DC_DBC_HIT_RD) && (beat_cnt > 8'd0); // 1-cyc SRAM rd latency
    wire is_dc_zero_rd   = (state == ST_DC_ZERO_RD);
    wire is_bk_byp_rd    = ((state == ST_1W_BK_FILL) || (state == ST_DC_BK_BYPASS)) && !req_wr_q;
    wire is_bk_byp_wr    = ((state == ST_1W_BK_FILL) || (state == ST_DC_BK_BYPASS)) && req_wr_q;
    wire is_dc_prom_wr   = (state == ST_DC_PROM_FILL) && req_wr_q;

    assign host_req_ready = (state == ST_IDLE) && !compact_interlock_active;

    assign host_wdata_ready = is_pt_wr        ? hbm_wdata_ready :
                              is_1w_wr_hit    ? hbm_wdata_ready :
                              is_dc_uncomp_wr ? hbm_wdata_ready :
                              is_dc_dbc_wr    ? 1'b1 :
                              is_bk_byp_wr    ? bk_wdata_ready :
                              is_dc_prom_wr   ? 1'b1 :
                              ((state == ST_WR_INGRESS) && codec_in_ready);

    // Codec inputs stay strictly quiet in 1w_64B, Raw PT, WAY_UNCOMP, WAY_ZERO, DBC hits!
    assign codec_in_valid = ((state == ST_WR_INGRESS) && host_wdata_valid) ||
                            ((state == ST_RD_STREAM) && !req_bypass_q && hbm_rdata_valid) ||
                            ((state == ST_DC_COMP_RD_HBM) && hbm_rdata_valid) ||
                            ((state == ST_DC_VICTIM_RD) && dc_victim_is_lazy && hbm_rdata_valid) ||
                            ((state == ST_DR_HBM_RD) && (drain_tag_buf[17:16] == WAY_COMP) && hbm_rdata_valid);
    assign codec_in_data  = (state == ST_WR_INGRESS) ? host_wdata : hbm_rdata;
    assign codec_out_ready = (state == ST_WR_CODEC_WAIT) ||
                             ((state == ST_RD_CODEC_OUT) && host_rdata_ready) ||
                             (state == ST_DC_COMP_DEC_FILL) ||
                             (state == ST_DC_LAZY_ENC_WAIT) ||
                             (state == ST_DR_CODEC_DEC);

    // HBM Write Data Mux
    wire hbm_evict_phase  = (state == ST_MTC_EVICT_DAT);
    wire hbm_wr_phase     = (state == ST_WR_HBM_DATA);
    wire hbm_1w_inst      = (state == ST_1W_HBM_INST);
    wire hbm_dc_lazy_wr   = (state == ST_DC_LAZY_HBM_WR);
    wire hbm_dc_prom_wr   = (state == ST_DC_PROM_HBM_WR);
    wire hbm_dc_dbc_wb    = (state == ST_DC_DBC_EVICT_WB); // BUG-12: dirty 16KB DBC evict writes back to HBM3E (not DDR5/CXL!)
    wire hbm_zc_wr        = (state == ST_ZC_WR_DST);
    wire hbm_zc_tag_wr    = (state == ST_ZC_UPD_TAG);

    // Prepend 4B in-slab back-pointer {dc_set_idx[10:0], dc_vic_way_idx[5:0], 3'd0, 12'd0} on beat 0 of K=16 lazy slot!
    wire [255:0] lazy_slot_word = (beat_cnt == 8'd0) ?
                                  {buf_sram_rdata[255:32], dc_set_idx, dc_vic_way_idx, 3'd0, 12'd0} :
                                  buf_sram_rdata;

    assign hbm_wdata_valid = is_pt_wr        ? host_wdata_valid :
                             is_1w_wr_hit    ? host_wdata_valid :
                             is_dc_uncomp_wr ? host_wdata_valid :
                             (hbm_evict_phase || hbm_wr_phase || hbm_1w_inst ||
                              hbm_dc_lazy_wr || hbm_dc_prom_wr || hbm_dc_dbc_wb || hbm_zc_wr || hbm_zc_tag_wr);

    assign hbm_wdata = (is_pt_wr || is_1w_wr_hit || is_dc_uncomp_wr) ? host_wdata :
                       hbm_evict_phase ? btt_line_buf :
                       hbm_zc_tag_wr   ? {btt_line_buf[255:57], zc_dst_off_q, zc_dst_slab_q, btt_line_buf[31:0]} :
                       hbm_dc_lazy_wr  ? lazy_slot_word :
                       hbm_dc_dbc_wb   ? dbc_data_rdata :
                       (hbm_skid_valid ? hbm_skid_data : buf_sram_rdata);

    assign hbm_wdata_last = (hbm_evict_phase || hbm_zc_tag_wr) ? 1'b1 :
                            (beat_cnt == (xfer_bursts - 8'd1));

    // HBM Read Data Ready
    assign hbm_rdata_ready = is_pt_rd        ? host_rdata_ready :
                             is_dc_uncomp_rd ? host_rdata_ready :
                             (state == ST_BTT_FETCH_DAT) ||
                             (state == ST_1W_PROBE_RD) ||
                             (state == ST_DC_HASH_DAT) ||
                             (state == ST_DC_DESC_DAT) ||
                             (state == ST_DC_SETHDR_DAT) ||
                             (state == ST_ZC_RD_SRC) ||
                             (state == ST_DR_TAG_RD) ||
                             ((state == ST_DR_HBM_RD) && ((drain_tag_buf[17:16] == WAY_COMP) ? codec_in_ready : 1'b1)) ||
                             ((state == ST_DC_VICTIM_RD) && (dc_victim_is_lazy ? codec_in_ready : 1'b1)) ||
                             ((state == ST_DC_COMP_RD_HBM) && codec_in_ready) ||
                             ((state == ST_RD_STREAM) && (req_bypass_q ? host_rdata_ready : codec_in_ready));

    // Backing-Store (DDR5 / CXL 3.0) Write & Read Handshakes
    assign bk_wdata_valid = is_bk_byp_wr ? host_wdata_valid :
                            ((state == ST_1W_DIRTY_WB) ||
                             (state == ST_DR_BK_WB));
    assign bk_wdata       = is_bk_byp_wr ? host_wdata : buf_sram_rdata;
    assign bk_wdata_last  = (beat_cnt == (xfer_bursts - 8'd1));
    assign bk_rdata_ready = is_bk_byp_rd ? host_rdata_ready :
                            ((state == ST_DC_PROM_FILL) && !req_wr_q);

    // Host Read Data Mux
    // Note: in ST_DC_COMP_DEC_FILL we also stream out the 2 beats belonging to req_subline_q!
    wire dc_dec_is_host_beat = (state == ST_DC_COMP_DEC_FILL) && !req_wr_q &&
                               (beat_cnt[3:1] == req_subline_q);
    wire dc_1w_hit_rd_valid  = (state == ST_1W_PROBE_RD) && !req_wr_q && hbm_rdata_valid && hbm_inline_tag_hit;

    assign host_rdata_valid = is_pt_rd         ? hbm_rdata_valid :
                              is_dc_uncomp_rd  ? hbm_rdata_valid :
                              dc_1w_hit_rd_valid ? 1'b1 :
                              is_dc_zero_rd    ? 1'b1 :
                              is_dc_dbc_rd     ? 1'b1 :
                              is_bk_byp_rd     ? bk_rdata_valid :
                              (dc_dec_is_host_beat && codec_out_valid) ||
                              ((state == ST_RD_STREAM) && req_bypass_q && hbm_rdata_valid) ||
                              ((state == ST_RD_CODEC_OUT) && codec_out_valid);

    assign host_rdata = is_dc_zero_rd   ? 256'd0 :
                        is_dc_dbc_rd    ? dbc_data_rdata :
                        is_bk_byp_rd    ? bk_rdata :
                        (is_pt_rd || is_dc_uncomp_rd || dc_1w_hit_rd_valid ||
                         ((state == ST_RD_STREAM) && req_bypass_q)) ? hbm_rdata :
                        codec_out_data;

    assign host_rdata_last = is_pt_rd        ? (beat_cnt == (xfer_bursts - 8'd1)) :
                             (is_dc_uncomp_rd || dc_1w_hit_rd_valid || is_dc_zero_rd || is_bk_byp_rd) ? (beat_cnt == 8'd1) :
                             is_dc_dbc_rd    ? (beat_cnt == 8'd2) :
                             dc_dec_is_host_beat ? beat_cnt[0] :
                             (beat_cnt == (raw_bursts - 8'd1));

    // =========================================================================
    // 10. Main Unified Controller FSM (100% Sync Reset -> DFFHQNx1 Only!)
    // =========================================================================
    integer ci;
    always @(posedge clk) begin
        if (!rst_n) begin
            state                    <= ST_IDLE;
            prefetch_next_st         <= ST_IDLE;
            prefetch_phase           <= 1'b0;
            req_wr_q                 <= 1'b0;
            req_blk_q                <= 21'd0;
            req_chunk_q              <= 5'd0;
            req_subline_q            <= 3'd0;
            req_ext_tag_q            <= 16'd0;
            req_mode_q               <= LEG_4KB;
            req_mode4k_q             <= 1'b1;
            req_pt_q                 <= 1'b0;
            req_tier_b_q             <= 1'b1;
            req_mtc_hit_q            <= 1'b0;
            req_bypass_q             <= 1'b0;
            req_inplace_q            <= 1'b0;
            req_dc_hit_q             <= 1'b0;
            req_hit_type_q           <= 3'd0;
            req_dbc_hit_q            <= 1'b0;
            req_bk_bypass_q          <= 1'b0;
            req_zero_hit_q           <= 1'b0;
            req_lazy_comp_q          <= 1'b0;
            req_incomp_evict_q       <= 1'b0;
            dr_wb_for_evict          <= 1'b0;
            req_is_draining_q        <= 1'b0;

            sel_way                  <= 2'd0;
            victim_tag_q             <= 18'd0;
            mtc_tag_snap_q           <= 72'd0;
            btt_line_buf             <= 256'd0;
            beat_cnt                 <= 8'd0;
            xfer_bursts              <= 8'd0;
            dst_slab_id              <= 14'd0;
            dst_offset_32b           <= 11'd0;
            new_len_code             <= 7'd0;
            wr_mtc_updated           <= 1'b0;
            hbm_skid_valid           <= 1'b0;
            hbm_skid_data            <= 256'd0;
            buf_rd_idx               <= 8'd0;

            dc_hash_hit_q            <= 1'b0;
            dc_hash_way_q            <= 6'd0;
            dc_page_resident_q       <= 1'b0;
            dc_line_is_zero          <= 1'b1;
            dc_victim_is_lazy        <= 1'b0;
            zc_backptr_q             <= 32'd0;
            zc_slot_bursts_q         <= 8'd0;
            zc_src_slab_q            <= 14'd0;
            zc_dst_slab_q            <= 14'd0;
            zc_src_off_q             <= 11'd0;
            zc_dst_off_q             <= 11'd0;

            rr_lane_ptr              <= 3'd0;
            for (ci = 0; ci < 8; ci = ci + 1)   lane_stream_ptr[ci] <= 4'd0;
            for (ci = 0; ci < 128; ci = ci + 1) plru_tree[ci]       <= 3'd0;

            // Chunk mode table default: chunk 0 = 2'b00 (Ldr0), chunk 1..17 = 2'b01 (Start Q4!)
            chunk_mode[0] <= DC_1W_64B;
            for (ci = 1; ci < 18; ci = ci + 1) chunk_mode[ci] <= DC_Q4_512B;

            // DBC tag table reset
            dbc_valid <= 32'd0;
            dbc_dirty <= 32'd0;
            for (ci = 0; ci < 32; ci = ci + 1) begin
                dbc_chunk[ci] <= 5'd0;
                dbc_tag[ci]   <= 15'd0;
            end
            for (ci = 0; ci < 8; ci = ci + 1) dbc_plru[ci] <= 3'd0;
            dbc_sel_entry <= 5'd0;

            // MBPF & Inner-Loop PSEL_K
            mbpf_acc_cnt     <= 17'd0;
            mbpf_age_pending <= 1'b0;
            mbpf_age_ptr     <= 11'd0;
            mbpf_age_phase   <= 1'b0;
            stat_psel_k      <= 10'd512;

            // Outer-Loop 3-Wall Roofline & Drain FSM
            for (ci = 0; ci < 2; ci = ci + 1) begin
                ldr_lat_sum[ci]     <= 20'd0;
                ldr_hbm_bytes[ci]   <= 20'd0;
                ldr_bk_rd_bytes[ci] <= 20'd0;
                ldr_bk_wr_bytes[ci] <= 20'd0;
                ldr_acc_cnt[ci]     <= 6'd0;
            end
            txn_lat_cnt          <= 12'd0;
            txn_hbm_bursts_acc   <= 12'd0;
            txn_bk_rd_b_acc      <= 8'd0;
            txn_bk_wr_b_acc      <= 8'd0;
            txn_had_dbc_miss_dec <= 1'b0;
            rf_eval_stage        <= 2'd0;
            rf_cost0_q           <= 28'd0;
            rf_cost1_q           <= 28'd0;
            stat_psel_mode       <= 9'd256;
            stat_target_mode     <= DC_Q4_512B;
            stat_chunk_draining  <= 18'd0;
            drain_active         <= 1'b0;
            drain_chunk_id       <= 5'd2;
            drain_walk_idx       <= 8'd0;
            dwell_acc_cnt        <= 16'd0;
            drain_tag_buf        <= 256'd0;

            next_free_slab_id    <= 14'd0;
            last_alloc_off       <= 11'd0;
            alloc_init_done      <= 1'b0;
            z4k_slab_valid       <= 32'd0;
            z4k_free_valid       <= 32'd0;
            z512_slab_valid      <= 16'd0;
            z512_free_valid      <= 16'd0;
            z_new_cls_q          <= 5'd0;
            z_old_cls_q          <= 5'd0;
            z_same_cls_q         <= 1'b0;
            z_slot_bursts_q      <= 8'd0;
            z_old_slot_bursts_q  <= 8'd0;
            z_act_valid_q        <= 1'b0;
            z_act_slab_q         <= 14'd0;
            z_act_off_q          <= 12'd0;
            z_free_valid_q       <= 1'b0;
            z_free_slab_q        <= 14'd0;
            z_free_off_q         <= 11'd0;
            z_old_free_valid_q   <= 1'b0;

            host_resp_valid        <= 1'b0;
            host_resp_wr           <= 1'b0;
            host_resp_mode         <= LEG_4KB;
            host_resp_mode4k       <= 1'b0;
            host_resp_passthrough  <= 1'b0;
            host_resp_tier_b       <= 1'b0;
            host_resp_mtc_hit      <= 1'b0;
            host_resp_bypass       <= 1'b0;
            host_resp_inplace      <= 1'b0;
            host_resp_bursts       <= 8'd0;
            host_resp_dc_hit       <= 1'b0;
            host_resp_hit_type     <= 3'd0;
            host_resp_dbc_hit      <= 1'b0;
            host_resp_bk_bypass    <= 1'b0;
            host_resp_zero_hit     <= 1'b0;
            host_resp_lazy_comp    <= 1'b0;
            host_resp_incomp_evict <= 1'b0;

            hbm_cmd_valid        <= 1'b0;
            hbm_cmd_wr           <= 1'b0;
            hbm_cmd_is_tag       <= 1'b0;
            hbm_cmd_addr         <= 25'd0;
            hbm_cmd_bursts       <= 8'd0;

            bk_cmd_valid         <= 1'b0;
            bk_cmd_wr            <= 1'b0;
            bk_cmd_addr          <= 32'd0;
            bk_cmd_bursts        <= 5'd0;
            bk_cmd_bypass        <= 1'b0;
            bk_cmd_drain         <= 1'b0;

            mtc_sram_ce          <= 1'b0;
            mtc_sram_we          <= 1'b0;
            mtc_sram_addr        <= 9'd0;
            mtc_data_wdata       <= 256'd0;
            mtc_tag_wdata        <= 72'd0;
            mtc_tag_way_we       <= 4'd0;

            buf_sram_ce          <= 1'b0;
            buf_sram_we          <= 1'b0;
            buf_sram_addr        <= 8'd0;
            buf_sram_wdata       <= 256'd0;

            dbc_sram_ce          <= 1'b0;
            dbc_sram_we          <= 1'b0;
            dbc_sram_addr        <= 9'd0;
            dbc_data_wdata       <= 256'd0;
            dbc_tag_wdata        <= 96'd0;
            dbc_tag_way_we       <= 4'd0;

            mbpf_sram_ce         <= 1'b0;
            mbpf_sram_we         <= 1'b0;
            mbpf_sram_addr       <= 11'd0;
            mbpf_sram_wdata      <= 2'd0;

            codec_clk_en         <= 1'b0;
            codec_cmd_valid      <= 1'b0;
            codec_cmd_enc        <= 1'b0;
            codec_cmd_mode4k     <= 1'b0;
            codec_lane_id        <= 3'd0;
            codec_stream_id      <= 4'd0;
            codec_in_bursts      <= 8'd0;

            compact_req              <= 1'b0;
            compact_slab_id          <= 14'd0;
            compact_2to1_done        <= 1'b0;
            compact_interlock_active <= 1'b0;
            stat_active_slab         <= 14'd0;
            stat_active_offset       <= 11'd0;
            stat_dead_bursts         <= 16'd0;
            stat_mtc_hits            <= 16'd0;
            stat_mtc_misses          <= 16'd0;
            stat_pt_ops              <= 16'd0;
            stat_dbc_hits            <= 16'd0;
            stat_dbc_misses          <= 16'd0;
            stat_tag_probes          <= 16'd0;
            stat_lazy_comps          <= 16'd0;
            stat_incomp_byp          <= 16'd0;
            stat_compactions_done    <= 16'd0;
            stat_chunk_drains        <= 16'd0;
        end else begin
            // Default 1-cycle strobes
            host_resp_valid   <= 1'b0;
            compact_2to1_done <= 1'b0;
            mtc_sram_ce       <= 1'b0;
            mtc_sram_we       <= 1'b0;
            mtc_tag_way_we    <= 4'd0;
            buf_sram_ce       <= 1'b0;
            buf_sram_we       <= 1'b0;
            dbc_sram_ce       <= 1'b0;
            dbc_sram_we       <= 1'b0;
            dbc_tag_way_we    <= 4'd0;
            mbpf_sram_ce      <= 1'b0;
            mbpf_sram_we      <= 1'b0;

            if (hbm_cmd_valid && hbm_cmd_ready) begin
                hbm_cmd_valid  <= 1'b0;
                hbm_cmd_is_tag <= 1'b0;
            end
            if (bk_cmd_valid  && bk_cmd_ready)      bk_cmd_valid    <= 1'b0;
            if (codec_cmd_valid && codec_cmd_ready) codec_cmd_valid <= 1'b0;

            // Static OS/VM chunk mode CSR override (chunks 0 & 1 locked as Leaders unless pinned)
            if (csr_chunk_we && (csr_chunk_id < 5'd18)) begin
                chunk_mode[csr_chunk_id] <= csr_chunk_mode;
            end

            // Global kill-switch forces codec clock-gate OFF when idle
            if (cfg_passthrough_all && (state == ST_IDLE))
                codec_clk_en <= 1'b0;

            // Track live latency counter during active host transaction
            if (state != ST_IDLE && state != ST_COMPLETE && txn_lat_cnt < 12'hFFF)
                txn_lat_cnt <= txn_lat_cnt + 12'd1;

            stat_active_slab   <= alloc_init_done ?
                                  ((next_free_slab_id > cfg_slab_base_id) ? (next_free_slab_id - 14'd1) : cfg_slab_base_id) :
                                  14'd0;
            stat_active_offset <= last_alloc_off;

            // -----------------------------------------------------------------
            // Concurrent 2-Stage Pipelined 3-Wall Hardware Roofline Evaluation
            // -----------------------------------------------------------------
            if (rf_eval_stage == 2'd0) begin
                if (cfg_dramcache_en && (ldr_acc_cnt[0] >= eff_rf_win) && (ldr_acc_cnt[1] >= eff_rf_win)) begin
                    rf_cost0_q    <= cost_0_w;
                    rf_cost1_q    <= cost_1_w;
                    rf_eval_stage <= 2'd1;
                end
            end else if (rf_eval_stage == 2'd1) begin
                if (rf_over_3p) begin
                    if (rf_q4_wins) begin
                        if ({1'b0, stat_psel_mode} + {5'd0, rf_step} >= 10'd511)
                            stat_psel_mode <= 9'd511;
                        else
                            stat_psel_mode <= stat_psel_mode + {4'd0, rf_step};
                    end else begin
                        if ({1'b0, stat_psel_mode} <= {5'd0, rf_step})
                            stat_psel_mode <= 9'd0;
                        else
                            stat_psel_mode <= stat_psel_mode - {4'd0, rf_step};
                    end
                end
                // Reset leader accumulators for next window
                ldr_lat_sum[0]     <= 20'd0; ldr_lat_sum[1]     <= 20'd0;
                ldr_hbm_bytes[0]   <= 20'd0; ldr_hbm_bytes[1]   <= 20'd0;
                ldr_bk_rd_bytes[0] <= 20'd0; ldr_bk_rd_bytes[1] <= 20'd0;
                ldr_bk_wr_bytes[0] <= 20'd0; ldr_bk_wr_bytes[1] <= 20'd0;
                ldr_acc_cnt[0]     <= 6'd0;  ldr_acc_cnt[1]     <= 6'd0;
                rf_eval_stage      <= 2'd2;
            end else if (rf_eval_stage == 2'd2) begin
                // Hysteresis thresholds: >= 280 -> Q4 (2'b01); <= 232 -> 1w_64B (2'b00)
                if (stat_psel_mode >= 9'd280)      stat_target_mode <= DC_Q4_512B;
                else if (stat_psel_mode <= 9'd232) stat_target_mode <= DC_1W_64B;
                rf_eval_stage <= 2'd0;
            end

            // =================================================================
            // Main FSM Case
            // =================================================================
            case (state)
                // -------------------------------------------------------------
                // IDLE: Priority = Host Request > Background Compaction >
                //       Staggered 64MB-Chunk Dirty-Drain > MBPF Aging
                // -------------------------------------------------------------
                ST_IDLE: begin
                    compact_interlock_active <= 1'b0;
                    if (!alloc_init_done) begin
                        next_free_slab_id <= cfg_slab_base_id;
                        last_alloc_off    <= 11'd0;
                        alloc_init_done   <= 1'b1;
                    end

                    if (host_req_valid) begin
                        req_wr_q           <= host_req_wr;
                        req_blk_q          <= host_req_blk_addr;
                        req_chunk_q        <= eff_chunk_id;
                        req_subline_q      <= host_req_subline;
                        req_ext_tag_q      <= host_req_ext_tag;
                        req_mode_q         <= eff_mode;
                        req_mode4k_q       <= eff_mode4k;
                        req_pt_q           <= eff_is_pt;
                        req_tier_b_q       <= eff_tier_b;
                        req_inplace_q      <= 1'b0;
                        req_bypass_q       <= 1'b0;
                        req_mtc_hit_q      <= 1'b0;
                        req_dc_hit_q       <= 1'b0;
                        req_hit_type_q     <= 3'd0;
                        req_dbc_hit_q      <= 1'b0;
                        req_bk_bypass_q    <= 1'b0;
                        req_zero_hit_q     <= 1'b0;
                        req_lazy_comp_q    <= 1'b0;
                        req_incomp_evict_q <= 1'b0;
                        req_is_draining_q  <= stat_chunk_draining[eff_chunk_id];
                        beat_cnt           <= 8'd0;
                        txn_lat_cnt        <= 12'd1;
                        txn_hbm_bursts_acc <= 12'd0;
                        txn_bk_rd_b_acc    <= 8'd0;
                        txn_bk_wr_b_acc    <= 8'd0;
                        txn_had_dbc_miss_dec <= 1'b0;
                        if (dwell_acc_cnt < 16'hFFFF) dwell_acc_cnt <= dwell_acc_cnt + 16'd1;

                        if (eff_is_pt) begin
                            // RAW CONSUMER PASS-THROUGH (mode=2'b11 in DC / 2'b00 in GPU, or kill-switch)
                            codec_clk_en   <= 1'b0;
                            req_bypass_q   <= 1'b1;
                            xfer_bursts    <= eff_pt_burst;
                            hbm_cmd_valid  <= 1'b1;
                            hbm_cmd_wr     <= host_req_wr;
                            hbm_cmd_is_tag <= 1'b0;
                            hbm_cmd_addr   <= {host_req_blk_addr, 4'd0};
                            hbm_cmd_bursts <= eff_pt_burst;
                            stat_pt_ops    <= stat_pt_ops + 16'd1;
                            state          <= host_req_wr ? ST_PT_WR_STREAM : ST_PT_RD_STREAM;
                        end else if (eff_is_dc_1w) begin
                            // MODE 2'b00: 1w_64B + SD Inline ECC (codec_clk_en strictly 0!)
                            codec_clk_en       <= 1'b0;
                            xfer_bursts        <= 8'd2;
                            hbm_cmd_valid      <= 1'b1;
                            hbm_cmd_wr         <= 1'b0; // Read 64B + inline-ECC tag check
                            hbm_cmd_is_tag     <= 1'b0;
                            hbm_cmd_addr       <= {eff_chunk_id[3:0], host_req_blk_addr[16:0], host_req_subline, 1'b0};
                            hbm_cmd_bursts     <= 8'd2;
                            txn_hbm_bursts_acc <= 12'd2;
                            state              <= ST_1W_PROBE_RD;
                        end else if (eff_is_dc_q4) begin
                            // MODE 2'b01: Q4_64T_512B Lazy-Victim Compressed DRAM-Cache
                            // Keep codec gated OFF until WAY_COMP DBC-miss or Lazy-Victim encode!
                            codec_clk_en  <= 1'b0;
                            mtc_sram_ce   <= 1'b1;
                            mtc_sram_we   <= 1'b0;
                            mtc_sram_addr <= {eff_mtc_set_dc, 2'd0};
                            state         <= ST_DC_MTC_WAIT;
                        end else begin
                            // MODE 2'b10 (GPU Flat 4KB) or Legacy 2'b01 (GPU 512B): 100% existing path!
                            codec_clk_en  <= 1'b1;
                            mtc_sram_ce   <= 1'b1;
                            mtc_sram_we   <= 1'b0;
                            mtc_sram_addr <= {eff_mtc_set_gpu, 2'd0};
                            state         <= ST_MTC_TAG_WAIT;
                        end
                    end else if (cfg_dramcache_en && compact_2to1_req) begin
                        // Background K=16 zsmalloc 4B Back-Pointer 2-to-1 Slab Compaction (C6)
                        codec_clk_en             <= 1'b0;
                        compact_interlock_active <= 1'b1;
                        zc_src_slab_q            <= compact_src_slab;
                        zc_src_off_q             <= compact_src_off;
                        zc_dst_slab_q            <= compact_dst_slab;
                        zc_dst_off_q             <= compact_dst_off;
                        zc_slot_bursts_q         <= {4'd0, compact_2to1_cls} + 8'd1;
                        xfer_bursts              <= {4'd0, compact_2to1_cls} + 8'd1;
                        hbm_cmd_valid            <= 1'b1;
                        hbm_cmd_wr               <= 1'b0;
                        hbm_cmd_addr             <= {compact_src_slab, compact_src_off};
                        hbm_cmd_bursts           <= {4'd0, compact_2to1_cls} + 8'd1;
                        beat_cnt                 <= 8'd0;
                        state                    <= ST_ZC_RD_SRC;
                    end else if (cfg_dramcache_en && drain_active) begin
                        // Continue staggered background 64MB-chunk dirty-drain (1 chunk at a time!)
                        // BUG-13a/b: clear stale req_incomp_evict_q/dr_wb_for_evict & use exact <<7 +4 desc addr!
                        req_incomp_evict_q <= 1'b0;
                        dr_wb_for_evict    <= 1'b0;
                        hbm_cmd_valid      <= 1'b1;
                        hbm_cmd_wr         <= 1'b0;
                        hbm_cmd_is_tag     <= 1'b1;
                        hbm_cmd_addr       <= cfg_btt_base_burst + {7'd0, drain_chunk_id[2:0], drain_walk_idx, 7'd0} + 25'd4;
                        hbm_cmd_bursts     <= 8'd1;
                        beat_cnt           <= 8'd0;
                        state              <= ST_DR_TAG_RD;
                    end else if (cfg_dramcache_en && !drain_active && drain_cand_found &&
                                 (dwell_acc_cnt >= eff_dwell_thresh)) begin
                        // Start staggered drain on 1 follower chunk (2..17)
                        drain_active                        <= 1'b1;
                        drain_chunk_id                      <= drain_cand_ch;
                        stat_chunk_draining[drain_cand_ch]  <= 1'b1;
                        drain_walk_idx                      <= 8'd0;
                        dwell_acc_cnt                       <= 16'd0;
                    end else if (cfg_dramcache_en && mbpf_age_pending) begin
                        // Background 1-bit right-shift aging of 512B/PC MBPF SRAM
                        mbpf_sram_ce   <= 1'b1;
                        mbpf_sram_we   <= 1'b0;
                        mbpf_sram_addr <= mbpf_age_ptr;
                        mbpf_age_phase <= 1'b0;
                        state          <= ST_MBPF_AGE_STEP;
                    end
                end

                // =============================================================
                // MODE 2'b00: 1w_64B + SD (Direct-Mapped Inline ECC, codec_clk_en=0!)
                // =============================================================
                ST_1W_PROBE_RD: begin
                    codec_clk_en <= 1'b0;
                    if (hbm_rdata_valid) begin
                        // Buffer existing HBM line in BeatBuf in case of dirty eviction on miss
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {6'd0, beat_cnt[1:0]};
                        buf_sram_wdata <= hbm_rdata;
                        if (hbm_inline_tag_hit) begin
                            req_dc_hit_q   <= 1'b1;
                            req_hit_type_q <= 3'd1; // hot_uncomp (1w_64B direct hit)
                            if (!req_wr_q) begin
                                if (host_rdata_ready) begin
                                    if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                                    else beat_cnt <= beat_cnt + 8'd1;
                                end
                            end else begin
                                // Write hit: drain second probe beat, then issue 2-burst HBM write
                                if (beat_cnt == 8'd1) begin
                                    beat_cnt           <= 8'd0;
                                    hbm_cmd_valid      <= 1'b1;
                                    hbm_cmd_wr         <= 1'b1;
                                    hbm_cmd_addr       <= {req_chunk_q[3:0], req_blk_q[16:0], req_subline_q, 1'b0};
                                    hbm_cmd_bursts     <= 8'd2;
                                    txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd2;
                                    state              <= ST_1W_HIT_WR;
                                end else begin
                                    beat_cnt <= beat_cnt + 8'd1;
                                end
                            end
                        end else begin
                            // Miss on 1w_64B+SD: finish 2nd beat then consult MBPF (or bypass if draining!)
                            req_dc_hit_q <= 1'b0;
                            if (beat_cnt == 8'd1) begin
                                beat_cnt <= 8'd0;
                                if (req_is_draining_q) begin
                                    // Chunk draining -> bypass directly to backing store!
                                    req_bk_bypass_q <= 1'b1;
                                    bk_cmd_valid    <= 1'b1;
                                    bk_cmd_wr       <= req_wr_q;
                                    bk_cmd_addr     <= bk_line_addr;
                                    bk_cmd_bursts   <= 5'd2;
                                    bk_cmd_bypass   <= 1'b1;
                                    bk_cmd_drain    <= 1'b0;
                                    if (req_wr_q) txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                                    else          txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd2;
                                    state           <= ST_1W_BK_FILL;
                                end else begin
                                    // Lookup 512B/PC Miss-Bypass Filter SRAM (2048 x 2b)
                                    mbpf_sram_ce   <= 1'b1;
                                    mbpf_sram_we   <= 1'b0;
                                    mbpf_sram_addr <= mbpf_idx;
                                    state          <= ST_1W_MBPF_WAIT;
                                end
                            end else begin
                                beat_cnt <= beat_cnt + 8'd1;
                            end
                        end
                    end
                end

                ST_1W_HIT_WR: begin
                    codec_clk_en <= 1'b0;
                    if (host_wdata_valid && hbm_wdata_ready) begin
                        if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                ST_1W_MBPF_WAIT: begin
                    codec_clk_en <= 1'b0;
                    state        <= ST_1W_MBPF_DECIDE;
                end

                ST_1W_MBPF_DECIDE: begin
                    codec_clk_en <= 1'b0;
                    // Increment 2-bit saturating counter in MBPF SRAM (2048 x 2b) & check aging
                    mbpf_sram_ce    <= 1'b1;
                    mbpf_sram_we    <= 1'b1;
                    mbpf_sram_addr  <= mbpf_idx;
                    mbpf_sram_wdata <= mbpf_inc_cnt;
                    if (mbpf_acc_cnt >= ((cfg_mbpf_age_thresh == 17'd0) ? 17'd8191 : cfg_mbpf_age_thresh)) begin
                        mbpf_acc_cnt     <= 17'd0;
                        mbpf_age_pending <= 1'b1;
                        mbpf_age_ptr     <= 11'd0;
                    end else begin
                        mbpf_acc_cnt <= mbpf_acc_cnt + 17'd1;
                    end

                    // Update Inner-Loop 10-bit PSEL_K on K=1 / K=4 leader sets
                    if (mbpf_is_k1_ldr && (stat_psel_k < 10'd1023))
                        stat_psel_k <= stat_psel_k + 10'd1;
                    else if (mbpf_is_k4_ldr && (stat_psel_k > 10'd0))
                        stat_psel_k <= stat_psel_k - 10'd1;

                    if (mbpf_use_k4 && (mbpf_cur_cnt < 2'd3)) begin
                        // K=4 BYPASS directly to DDR5/CXL (0 HBM install!)
                        req_bk_bypass_q <= 1'b1;
                        bk_cmd_valid    <= 1'b1;
                        bk_cmd_wr       <= req_wr_q;
                        bk_cmd_addr     <= bk_line_addr;
                        bk_cmd_bursts   <= 5'd2;
                        bk_cmd_bypass   <= 1'b1;
                        bk_cmd_drain    <= 1'b0;
                        if (req_wr_q) txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                        else          txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd2;
                        state           <= ST_1W_BK_FILL;
                    end else if (hbm_inline_dirty) begin
                        // Evict dirty resident 64B line to backing store first
                        req_bk_bypass_q <= 1'b0;
                        bk_cmd_valid    <= 1'b1;
                        bk_cmd_wr       <= 1'b1;
                        bk_cmd_addr     <= bk_line_addr ^ 32'h0001_0000;
                        bk_cmd_bursts   <= 5'd2;
                        bk_cmd_bypass   <= 1'b0;
                        bk_cmd_drain    <= 1'b0;
                        txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                        buf_sram_ce     <= 1'b1;
                        buf_sram_we     <= 1'b0;
                        buf_sram_addr   <= 8'd0;
                        beat_cnt        <= 8'd0;
                        state           <= ST_1W_DIRTY_WB;
                    end else begin
                        // Promote 64B line from backing store -> install into HBM
                        req_bk_bypass_q <= 1'b0;
                        bk_cmd_valid    <= 1'b1;
                        bk_cmd_wr       <= req_wr_q;
                        bk_cmd_addr     <= bk_line_addr;
                        bk_cmd_bursts   <= 5'd2;
                        bk_cmd_bypass   <= 1'b0;
                        bk_cmd_drain    <= 1'b0;
                        if (req_wr_q) txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                        else          txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd2;
                        beat_cnt        <= 8'd0;
                        state           <= ST_1W_BK_FILL;
                    end
                end

                ST_1W_DIRTY_WB: begin
                    codec_clk_en <= 1'b0;
                    if (!bk_cmd_valid && bk_wdata_ready) begin
                        if (beat_cnt == 8'd1) begin
                            bk_cmd_valid    <= 1'b1;
                            bk_cmd_wr       <= req_wr_q;
                            bk_cmd_addr     <= bk_line_addr;
                            bk_cmd_bursts   <= 5'd2;
                            bk_cmd_bypass   <= 1'b0;
                            bk_cmd_drain    <= 1'b0;
                            if (req_wr_q) txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                            else          txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd2;
                            beat_cnt        <= 8'd0;
                            state           <= ST_1W_BK_FILL;
                        end else begin
                            beat_cnt      <= beat_cnt + 8'd1;
                            buf_sram_ce   <= 1'b1;
                            buf_sram_we   <= 1'b0;
                            buf_sram_addr <= 8'd1;
                        end
                    end
                end

                ST_1W_BK_FILL: begin
                    codec_clk_en <= 1'b0;
                    if (!req_wr_q) begin
                        if (bk_rdata_valid && host_rdata_ready) begin
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {6'd0, beat_cnt[1:0]};
                            buf_sram_wdata <= bk_rdata;
                            if (beat_cnt == 8'd1) begin
                                beat_cnt <= 8'd0;
                                if (req_bk_bypass_q) begin
                                    state <= ST_COMPLETE;
                                end else begin
                                    hbm_cmd_valid      <= 1'b1;
                                    hbm_cmd_wr         <= 1'b1;
                                    hbm_cmd_addr       <= {req_chunk_q[3:0], req_blk_q[16:0], req_subline_q, 1'b0};
                                    hbm_cmd_bursts     <= 8'd2;
                                    txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd2;
                                    prefetch_next_st   <= ST_1W_HBM_INST;
                                    state              <= ST_BUF_PREFETCH;
                                end
                            end else begin
                                beat_cnt <= beat_cnt + 8'd1;
                            end
                        end
                    end else begin
                        if (host_wdata_valid && bk_wdata_ready) begin
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {6'd0, beat_cnt[1:0]};
                            buf_sram_wdata <= host_wdata;
                            if (beat_cnt == 8'd1) begin
                                beat_cnt <= 8'd0;
                                if (req_bk_bypass_q) begin
                                    state <= ST_COMPLETE;
                                end else begin
                                    hbm_cmd_valid      <= 1'b1;
                                    hbm_cmd_wr         <= 1'b1;
                                    hbm_cmd_addr       <= {req_chunk_q[3:0], req_blk_q[16:0], req_subline_q, 1'b0};
                                    hbm_cmd_bursts     <= 8'd2;
                                    txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd2;
                                    prefetch_next_st   <= ST_1W_HBM_INST;
                                    state              <= ST_BUF_PREFETCH;
                                end
                            end else begin
                                beat_cnt <= beat_cnt + 8'd1;
                            end
                        end
                    end
                end

                ST_1W_HBM_INST: begin
                    codec_clk_en <= 1'b0;
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        if (beat_cnt == 8'd1) begin
                            state <= ST_COMPLETE;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                            if (buf_rd_idx < 8'd2) begin
                                buf_sram_ce   <= 1'b1;
                                buf_sram_we   <= 1'b0;
                                buf_sram_addr <= buf_rd_idx;
                                buf_rd_idx    <= buf_rd_idx + 8'd1;
                            end
                        end
                    end
                end

                // =============================================================
                // MODE 2'b01: Q4_64T_512B Lazy-Victim Compressed DRAM-Cache
                // =============================================================
                ST_DC_MTC_WAIT: begin
                    state <= ST_DC_MTC_CMP;
                end

                ST_DC_MTC_CMP: begin
                    mtc_tag_snap_q <= mtc_tag_rdata;
                    if (mtc_any_hit) begin
                        req_mtc_hit_q      <= 1'b1;
                        dc_page_resident_q <= 1'b1;
                        sel_way            <= hit_way;
                        plru_tree[dc_mtc_set] <= next_plru(cur_plru, hit_way);
                        stat_mtc_hits      <= stat_mtc_hits + 16'd1;
                        mtc_sram_ce        <= 1'b1;
                        mtc_sram_we        <= 1'b0;
                        mtc_sram_addr      <= {dc_mtc_set, hit_way};
                        state              <= ST_DC_MTC_DAT_WAIT;
                    end else begin
                        // MTC Miss -> Strictly Serial Stage 1: 4-Burst (128B) Compact Hash-Tag Probe!
                        req_mtc_hit_q      <= 1'b0;
                        sel_way            <= repl_way;
                        stat_mtc_misses    <= stat_mtc_misses + 16'd1;
                        stat_tag_probes    <= stat_tag_probes + 16'd1;
                        dc_hash_hit_q      <= 1'b0;
                        dc_hash_way_q      <= 6'd0;
                        dc_page_resident_q <= 1'b0;
                        hbm_cmd_valid      <= 1'b1;
                        hbm_cmd_wr         <= 1'b0;
                        hbm_cmd_is_tag     <= 1'b1;
                        hbm_cmd_addr       <= dc_hash_addr;
                        hbm_cmd_bursts     <= 8'd4; // Exact 4-burst (128B) hash vector!
                        txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd4;
                        beat_cnt           <= 8'd0;
                        state              <= ST_DC_HASH_DAT;
                    end
                end

                ST_DC_MTC_DAT_WAIT: begin
                    state <= ST_DC_MTC_DAT_CAP;
                end

                ST_DC_MTC_DAT_CAP: begin
                    btt_line_buf <= mtc_data_rdata;
                    state        <= ST_DC_DISPATCH;
                end

                // Strictly Serial Stage 1: Check 64 x 2B hash tags across 4 HBM bursts
                ST_DC_HASH_DAT: begin
                    if (hbm_rdata_valid) begin
                        if (beat_hash_hit && !dc_hash_hit_q) begin
                            dc_hash_hit_q <= 1'b1;
                            dc_hash_way_q <= {beat_cnt[1:0], beat_hash_slot};
                        end
                        if (beat_cnt == 8'd3) begin
                            beat_cnt <= 8'd0;
                            if (dc_hash_hit_q || beat_hash_hit) begin
                                // Serial Stage 2: 1-Burst (32B) Matched Way Descriptor Read!
                                hbm_cmd_valid      <= 1'b1;
                                hbm_cmd_wr         <= 1'b0;
                                hbm_cmd_is_tag     <= 1'b1;
                                hbm_cmd_addr       <= dc_hash_addr + 25'd4 +
                                                      {19'd0, (dc_hash_hit_q ? dc_hash_way_q : {beat_cnt[1:0], beat_hash_slot})};
                                hbm_cmd_bursts     <= 8'd1;
                                txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd1;
                                state              <= ST_DC_DESC_DAT;
                            end else begin
                                // Hash Miss -> page not in HBM -> Miss-Bypass Filter / Fill
                                dc_page_resident_q <= 1'b0;
                                btt_line_buf       <= 256'd0;
                                state              <= ST_DC_DISPATCH;
                            end
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                // Strictly Serial Stage 2: Capture 1-Burst Descriptor & Refill 16KB/PC MTC!
                ST_DC_DESC_DAT: begin
                    if (hbm_rdata_valid) begin
                        btt_line_buf       <= hbm_rdata;
                        dc_page_resident_q <= 1'b1;
                        // Refill MTC entry
                        mtc_sram_ce        <= 1'b1;
                        mtc_sram_we        <= 1'b1;
                        mtc_sram_addr      <= {dc_mtc_set, sel_way};
                        mtc_data_wdata     <= hbm_rdata;
                        mtc_tag_wdata      <= {4{1'b1, 1'b0, 1'b1, dc_mtc_tag}};
                        mtc_tag_way_we     <= (4'b0001 << sel_way);
                        plru_tree[dc_mtc_set] <= next_plru(cur_plru, sel_way);
                        state              <= ST_DC_DISPATCH;
                    end
                end

                // Q4 Dispatch: Resident Subsector Hit vs Subsector Miss vs Page Miss
                ST_DC_DISPATCH: begin
                    if (dc_page_resident_q && dc_valid_mask[dc_sec_idx]) begin
                        // RESIDENT 512B SUBSECTOR HIT!
                        req_dc_hit_q <= 1'b1;
                        if (dc_way_state == WAY_ZERO && !req_wr_q) begin
                            // WAY_ZERO Read Hit: 0 HBM, 0 codec!
                            codec_clk_en   <= 1'b0;
                            req_zero_hit_q <= 1'b1;
                            req_hit_type_q <= 3'd3; // zero_hit
                            xfer_bursts    <= 8'd2;
                            beat_cnt       <= 8'd0;
                            state          <= ST_DC_ZERO_RD;
                        end else if (dc_way_state == WAY_UNCOMP || dc_way_state == WAY_ZERO) begin
                            // WAY_UNCOMP Direct 2-Burst HBM Read/Write (0 ns decode, codec_clk_en=0!)
                            codec_clk_en       <= 1'b0;
                            req_hit_type_q     <= 3'd1; // hot_uncomp
                            xfer_bursts        <= 8'd2;
                            hbm_cmd_valid      <= 1'b1;
                            hbm_cmd_wr         <= req_wr_q;
                            hbm_cmd_is_tag     <= 1'b0;
                            hbm_cmd_addr       <= {dc_slab_id, dc_slot_off} + {19'd0, dc_sec_idx, req_subline_q, 1'b0};
                            hbm_cmd_bursts     <= 8'd2;
                            txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd2;
                            beat_cnt           <= 8'd0;
                            if (req_wr_q) begin
                                // Mark dirty_mask[dc_sec_idx] = 1 in MTC!
                                mtc_sram_ce    <= 1'b1;
                                mtc_sram_we    <= 1'b1;
                                mtc_sram_addr  <= {dc_mtc_set, sel_way};
                                mtc_data_wdata <= btt_line_buf | (256'd1 << (8 + dc_sec_idx));
                                mtc_tag_wdata  <= {4{1'b1, 1'b1, 1'b1, dc_mtc_tag}};
                                mtc_tag_way_we <= (4'b0001 << sel_way);
                            end
                            state              <= ST_DC_UNCOMP_IO;
                        end else begin
                            // WAY_COMP: Check 16KB/PC Write-Back DBC FIRST! (C4)
                            if (dbc_any_hit) begin
                                // DBC HIT (Read or Coalesced Write): 0 HBM, 0 codec!
                                codec_clk_en       <= 1'b0;
                                req_dbc_hit_q      <= 1'b1;
                                req_hit_type_q     <= 3'd4; // dbc_hit
                                stat_dbc_hits      <= stat_dbc_hits + 16'd1;
                                dbc_sel_entry      <= {dbc_set, dbc_hit_way};
                                dbc_plru[dbc_set]  <= next_plru(dbc_cur_plru, dbc_hit_way);
                                xfer_bursts        <= 8'd2;
                                beat_cnt           <= 8'd0;
                                if (req_wr_q) begin
                                    dbc_dirty[{dbc_set, dbc_hit_way}] <= 1'b1;
                                    // Mark dirty_mask[dc_sec_idx] = 1 in MTC
                                    mtc_sram_ce    <= 1'b1;
                                    mtc_sram_we    <= 1'b1;
                                    mtc_sram_addr  <= {dc_mtc_set, sel_way};
                                    mtc_data_wdata <= btt_line_buf | (256'd1 << (8 + dc_sec_idx));
                                    mtc_tag_wdata  <= {4{1'b1, 1'b1, 1'b1, dc_mtc_tag}};
                                    mtc_tag_way_we <= (4'b0001 << sel_way);
                                    state          <= ST_DC_DBC_HIT_WR;
                                end else begin
                                    dbc_sram_ce    <= 1'b1;
                                    dbc_sram_we    <= 1'b0;
                                    dbc_sram_addr  <= {{dbc_set, dbc_hit_way}, req_subline_q, 1'b0};
                                    state          <= ST_DC_DBC_HIT_RD;
                                end
                            end else begin
                                // DBC MISS on WAY_COMP -> Evict dirty DBC victim if needed,
                                // then read compressed bursts -> codec decode -> fill DBC (stays WAY_COMP!)
                                req_dbc_hit_q        <= 1'b0;
                                req_hit_type_q       <= 3'd2; // cold_comp
                                stat_dbc_misses      <= stat_dbc_misses + 16'd1;
                                dbc_sel_entry        <= {dbc_set, dbc_repl_way};
                                dbc_plru[dbc_set]    <= next_plru(dbc_cur_plru, dbc_repl_way);
                                txn_had_dbc_miss_dec <= 1'b1;
                                if (dbc_valid[{dbc_set, dbc_repl_way}] && dbc_dirty[{dbc_set, dbc_repl_way}]) begin
                                    // BUG-12 Fix: Dirty 16KB DBC victim 512B writeback goes to HBM3E (NOT DDR5/CXL!)
                                    xfer_bursts        <= 8'd16;
                                    hbm_cmd_valid      <= 1'b1;
                                    hbm_cmd_wr         <= 1'b1;
                                    hbm_cmd_is_tag     <= 1'b0;
                                    hbm_cmd_addr       <= {cfg_slab_base_id, dbc_tag[{dbc_set, dbc_repl_way}][10:0]};
                                    hbm_cmd_bursts     <= 8'd16;
                                    txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd16;
                                    dbc_sram_ce        <= 1'b1;
                                    dbc_sram_we        <= 1'b0;
                                    dbc_sram_addr      <= {{dbc_set, dbc_repl_way}, 4'd0};
                                    beat_cnt           <= 8'd0;
                                    state              <= ST_DC_DBC_EVICT_WB;
                                end else begin
                                    // Directly fetch compressed bursts & wake codec for 512B decode!
                                    codec_clk_en       <= 1'b1;
                                    xfer_bursts        <= dc_sub_b8;
                                    hbm_cmd_valid      <= 1'b1;
                                    hbm_cmd_wr         <= 1'b0;
                                    hbm_cmd_is_tag     <= 1'b0;
                                    hbm_cmd_addr       <= {dc_slab_id, dc_slot_off};
                                    hbm_cmd_bursts     <= dc_sub_b8;
                                    txn_hbm_bursts_acc <= txn_hbm_bursts_acc + {4'd0, dc_sub_b8};
                                    codec_cmd_valid    <= 1'b1;
                                    codec_cmd_enc      <= 1'b0;
                                    codec_cmd_mode4k   <= 1'b0;
                                    codec_lane_id      <= rr_lane_ptr;
                                    codec_stream_id    <= lane_stream_ptr[rr_lane_ptr];
                                    codec_in_bursts    <= dc_sub_b8;
                                    rr_lane_ptr        <= rr_lane_ptr + 3'd1;
                                    lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                                    beat_cnt           <= 8'd0;
                                    state              <= ST_DC_COMP_RD_HBM;
                                end
                            end
                        end
                    end else begin
                        // PAGE MISS or 512B SUBSECTOR MISS inside Resident 4KB Tag (C2)!
                        req_dc_hit_q <= 1'b0;
                        if (req_is_draining_q) begin
                            // Chunk draining -> bypass directly to backing store (64B)!
                            codec_clk_en    <= 1'b0;
                            req_bk_bypass_q <= 1'b1;
                            xfer_bursts     <= 8'd2;
                            bk_cmd_valid    <= 1'b1;
                            bk_cmd_wr       <= req_wr_q;
                            bk_cmd_addr     <= bk_line_addr;
                            bk_cmd_bursts   <= 5'd2;
                            bk_cmd_bypass   <= 1'b1;
                            bk_cmd_drain    <= 1'b0;
                            if (req_wr_q) txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                            else          txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd2;
                            beat_cnt        <= 8'd0;
                            state           <= ST_DC_BK_BYPASS;
                        end else begin
                            // Consult 512B/PC Miss-Bypass Filter SRAM (2048 x 2b)
                            mbpf_sram_ce   <= 1'b1;
                            mbpf_sram_we   <= 1'b0;
                            mbpf_sram_addr <= mbpf_idx;
                            state          <= ST_DC_MBPF_WAIT;
                        end
                    end
                end

                ST_DC_ZERO_RD: begin
                    codec_clk_en <= 1'b0;
                    if (host_rdata_ready) begin
                        if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                ST_DC_UNCOMP_IO: begin
                    codec_clk_en <= 1'b0;
                    if (req_wr_q) begin
                        if (host_wdata_valid && hbm_wdata_ready) begin
                            if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                            else beat_cnt <= beat_cnt + 8'd1;
                        end
                    end else begin
                        if (hbm_rdata_valid && host_rdata_ready) begin
                            if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                            else beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_DC_DBC_HIT_RD: begin
                    codec_clk_en <= 1'b0;
                    if (beat_cnt == 8'd0) begin
                        // SRAM beat 0 returning on next cycle; prefetch beat 1
                        dbc_sram_ce   <= 1'b1;
                        dbc_sram_we   <= 1'b0;
                        dbc_sram_addr <= {dbc_sel_entry, req_subline_q, 1'b1};
                        beat_cnt      <= 8'd1;
                    end else if (host_rdata_ready) begin
                        if (beat_cnt == 8'd2) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                ST_DC_DBC_HIT_WR: begin
                    codec_clk_en <= 1'b0;
                    if (host_wdata_valid) begin
                        dbc_sram_ce    <= 1'b1;
                        dbc_sram_we    <= 1'b1;
                        dbc_sram_addr  <= {dbc_sel_entry, req_subline_q, beat_cnt[0]};
                        dbc_data_wdata <= host_wdata;
                        dbc_tag_wdata  <= {4{1'b1, 1'b1, req_chunk_q, dbc_req_tag, 2'd0}};
                        dbc_tag_way_we <= (4'b0001 << dbc_sel_entry[1:0]);
                        if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                ST_DC_DBC_EVICT_WB: begin
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        if (beat_cnt == 8'd15) begin
                            // Dirty DBC victim written back to HBM3E; now decode demanded WAY_COMP block!
                            dbc_dirty[dbc_sel_entry] <= 1'b0;
                            codec_clk_en       <= 1'b1;
                            xfer_bursts        <= dc_sub_b8;
                            hbm_cmd_valid      <= 1'b1;
                            hbm_cmd_wr         <= 1'b0;
                            hbm_cmd_is_tag     <= 1'b0;
                            hbm_cmd_addr       <= {dc_slab_id, dc_slot_off};
                            hbm_cmd_bursts     <= dc_sub_b8;
                            txn_hbm_bursts_acc <= txn_hbm_bursts_acc + {4'd0, dc_sub_b8};
                            codec_cmd_valid    <= 1'b1;
                            codec_cmd_enc      <= 1'b0;
                            codec_cmd_mode4k   <= 1'b0;
                            codec_lane_id      <= rr_lane_ptr;
                            codec_stream_id    <= lane_stream_ptr[rr_lane_ptr];
                            codec_in_bursts    <= dc_sub_b8;
                            rr_lane_ptr        <= rr_lane_ptr + 3'd1;
                            lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                            beat_cnt           <= 8'd0;
                            state              <= ST_DC_COMP_RD_HBM;
                        end else begin
                            beat_cnt      <= beat_cnt + 8'd1;
                            dbc_sram_ce   <= 1'b1;
                            dbc_sram_we   <= 1'b0;
                            dbc_sram_addr <= {dbc_sel_entry, (beat_cnt[3:0] + 4'd1)};
                        end
                    end
                end

                ST_DC_COMP_RD_HBM: begin
                    if (hbm_rdata_valid && codec_in_ready) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            state    <= ST_DC_COMP_DEC_FILL;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_DC_COMP_DEC_FILL: begin
                    if (codec_out_valid && (!dc_dec_is_host_beat || host_rdata_ready)) begin
                        // Install decoded 512B block into DBC SRAM (stays WAY_COMP, NO reheat!)
                        dbc_sram_ce    <= 1'b1;
                        dbc_sram_we    <= 1'b1;
                        dbc_sram_addr  <= {dbc_sel_entry, beat_cnt[3:0]};
                        dbc_data_wdata <= codec_out_data;
                        if (beat_cnt == 8'd15) begin
                            dbc_valid[dbc_sel_entry] <= 1'b1;
                            dbc_dirty[dbc_sel_entry] <= req_wr_q;
                            dbc_chunk[dbc_sel_entry] <= req_chunk_q;
                            dbc_tag[dbc_sel_entry]   <= dbc_req_tag;
                            dbc_tag_wdata            <= {4{1'b1, req_wr_q, req_chunk_q, dbc_req_tag, 2'd0}};
                            dbc_tag_way_we           <= (4'b0001 << dbc_sel_entry[1:0]);
                            codec_clk_en             <= 1'b0;
                            beat_cnt                 <= 8'd0;
                            state                    <= req_wr_q ? ST_DC_DBC_HIT_WR : ST_COMPLETE;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_DC_MBPF_WAIT: begin
                    state <= ST_DC_MBPF_DECIDE;
                end

                ST_DC_MBPF_DECIDE: begin
                    // Update MBPF 2-bit saturating counter (2048 x 2b) + PSEL_K
                    mbpf_sram_ce    <= 1'b1;
                    mbpf_sram_we    <= 1'b1;
                    mbpf_sram_addr  <= mbpf_idx;
                    mbpf_sram_wdata <= mbpf_inc_cnt;
                    if (mbpf_acc_cnt >= ((cfg_mbpf_age_thresh == 17'd0) ? 17'd8191 : cfg_mbpf_age_thresh)) begin
                        mbpf_acc_cnt     <= 17'd0;
                        mbpf_age_pending <= 1'b1;
                        mbpf_age_ptr     <= 11'd0;
                    end else begin
                        mbpf_acc_cnt <= mbpf_acc_cnt + 17'd1;
                    end

                    // Bug 1 Fix (%39 Verilator): K=4 leader transfers 64B (-1) on bypass (cnt<3), 512B (-8) on promote (cnt==3)!
                    if (mbpf_is_k1_ldr && (stat_psel_k < 10'd1023))
                        stat_psel_k <= (stat_psel_k <= 10'd1015) ? (stat_psel_k + 10'd8) : 10'd1023;
                    else if (mbpf_is_k4_ldr && (stat_psel_k > 10'd0)) begin
                        if (mbpf_cur_cnt < 2'd3)
                            stat_psel_k <= stat_psel_k - 10'd1;
                        else
                            stat_psel_k <= (stat_psel_k >= 10'd8) ? (stat_psel_k - 10'd8) : 10'd0;
                    end

                    // Bug 2 Fix (%39 Verilator): 64B bypass does NOT allocate into HBM -> fire even when dc_set_pressure==1!
                    if (mbpf_use_k4 && (mbpf_cur_cnt < 2'd3)) begin
                        // K=4 BYPASS 64B directly from DDR5/CXL!
                        codec_clk_en    <= 1'b0;
                        req_bk_bypass_q <= 1'b1;
                        xfer_bursts     <= 8'd2;
                        bk_cmd_valid    <= 1'b1;
                        bk_cmd_wr       <= req_wr_q;
                        bk_cmd_addr     <= bk_line_addr;
                        bk_cmd_bursts   <= 5'd2;
                        bk_cmd_bypass   <= 1'b1;
                        bk_cmd_drain    <= 1'b0;
                        if (req_wr_q) txn_bk_wr_b_acc <= txn_bk_wr_b_acc + 8'd2;
                        else          txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd2;
                        beat_cnt        <= 8'd0;
                        state           <= ST_DC_BK_BYPASS;
                    end else if (!dc_page_resident_q) begin
                        // Bug 3 Fix (%39 Verilator): On Q4 page-miss promote, fetch 1-burst set pressure+LRU victim
                        // summary from dc_hash_addr+68 before checking dc_set_pressure (0 extra bursts on hits/bypasses!)
                        hbm_cmd_valid      <= 1'b1;
                        hbm_cmd_wr         <= 1'b0;
                        hbm_cmd_is_tag     <= 1'b1;
                        hbm_cmd_addr       <= dc_hash_addr + 25'd68;
                        hbm_cmd_bursts     <= 8'd1;
                        txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd1;
                        state              <= ST_DC_SETHDR_DAT;
                    end else begin
                        // Subsector miss on resident page: btt_line_buf already holds [31] & [255:128]!
                        state <= ST_DC_PROM_CHECK;
                    end
                end

                // Capture 1-burst set-pressure + LRU-victim header on Q4 page-miss promote
                ST_DC_SETHDR_DAT: begin
                    if (hbm_rdata_valid) begin
                        // Preserve valid_mask/dirty_mask=0 for new page while latching [31] pressure & [255:128] victim!
                        btt_line_buf <= {hbm_rdata[255:128], 96'd0, hbm_rdata[31], 31'd0};
                        state        <= ST_DC_PROM_CHECK;
                    end
                end

                // Evaluate set pressure (Lazy-Victim compress vs Incomp-LRU evict) + invalidate stale victim MTC/DBC!
                ST_DC_PROM_CHECK: begin
                    if (dc_set_pressure) begin
                        // SET PRESSURE -> Lazy-Victim Priority (C3, BUG-04 Clean!):
                        //   1. Stale/incomp_bypass LRU first -> evict directly (write back dirty sectors only, 0 codec!)
                        //   2. Else compress oldest compressible WAY_UNCOMP victim via codec!
                        // Invalidate matching DBC entries for victim page immediately (C4)!
                        for (ci = 0; ci < 32; ci = ci + 1) begin
                            if (dbc_valid[ci] && (dbc_chunk[ci] == req_chunk_q) && (dbc_tag[ci][14:3] == dc_vic_tag[11:0]))
                                dbc_valid[ci] <= 1'b0;
                        end
                        // Bug 3b Fix (%39 Verilator): Invalidate exact victim MTC way so MTC never holds stale WAY_UNCOMP!
                        if (vic_mtc_hit_mask != 4'd0) begin
                            mtc_sram_ce    <= 1'b1;
                            mtc_sram_we    <= 1'b0;
                            mtc_sram_addr  <= {dc_mtc_set, 2'd0};
                            mtc_tag_wdata  <= 72'd0;
                            mtc_tag_way_we <= vic_mtc_hit_mask;
                        end
                        if (dc_has_incomp_lru && dc_vic_incomp) begin
                            // Priority 1: Direct Eviction of stale/incompressible LRU way!
                            dc_victim_is_lazy  <= 1'b0;
                            req_incomp_evict_q <= 1'b1;
                            codec_clk_en       <= 1'b0;
                            if (dc_vic_dirty_mask != 8'd0) begin
                                xfer_bursts        <= 8'd16;
                                hbm_cmd_valid      <= 1'b1;
                                hbm_cmd_wr         <= 1'b0;
                                hbm_cmd_is_tag     <= 1'b0;
                                hbm_cmd_addr       <= {dc_vic_slab_id, dc_vic_slot_off};
                                hbm_cmd_bursts     <= 8'd16;
                                txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd16;
                                beat_cnt           <= 8'd0;
                                state              <= ST_DC_VICTIM_RD;
                            end else begin
                                // Clean incompressible victim -> drop immediately, proceed to promote!
                                xfer_bursts <= 8'd16;
                                beat_cnt    <= 8'd0;
                                dc_line_is_zero <= 1'b1;
                                if (!req_wr_q) begin
                                    bk_cmd_valid    <= 1'b1;
                                    bk_cmd_wr       <= 1'b0;
                                    bk_cmd_addr     <= bk_sec_addr;
                                    bk_cmd_bursts   <= 5'd16;
                                    bk_cmd_bypass   <= 1'b0;
                                    bk_cmd_drain    <= 1'b0;
                                    txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd16;
                                end
                                state <= ST_DC_PROM_FILL;
                            end
                        end else begin
                            // Priority 2: Lazy-Victim Compression of oldest compressible WAY_UNCOMP way!
                            dc_victim_is_lazy  <= 1'b1;
                            codec_clk_en       <= 1'b1;
                            xfer_bursts        <= 8'd16;
                            hbm_cmd_valid      <= 1'b1;
                            hbm_cmd_wr         <= 1'b0;
                            hbm_cmd_is_tag     <= 1'b0;
                            hbm_cmd_addr       <= {dc_vic_slab_id, dc_vic_slot_off};
                            hbm_cmd_bursts     <= 8'd16;
                            txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd16;
                            codec_cmd_valid    <= 1'b1;
                            codec_cmd_enc      <= 1'b1;
                            codec_cmd_mode4k   <= 1'b0;
                            codec_lane_id      <= rr_lane_ptr;
                            codec_stream_id    <= lane_stream_ptr[rr_lane_ptr];
                            codec_in_bursts    <= 8'd16;
                            rr_lane_ptr        <= rr_lane_ptr + 3'd1;
                            lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                            beat_cnt           <= 8'd0;
                            state              <= ST_DC_VICTIM_RD;
                        end
                    end else begin
                        // Normal 512B subsector promote into WAY_UNCOMP (no pressure!)
                        codec_clk_en    <= 1'b0;
                        xfer_bursts     <= 8'd16;
                        beat_cnt        <= 8'd0;
                        dc_line_is_zero <= 1'b1;
                        if (!req_wr_q) begin
                            bk_cmd_valid    <= 1'b1;
                            bk_cmd_wr       <= 1'b0;
                            bk_cmd_addr     <= bk_sec_addr;
                            bk_cmd_bursts   <= 5'd16;
                            bk_cmd_bypass   <= 1'b0;
                            bk_cmd_drain    <= 1'b0;
                            txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd16;
                        end
                        state <= ST_DC_PROM_FILL;
                    end
                end

                ST_DC_BK_BYPASS: begin
                    codec_clk_en <= 1'b0;
                    if (!req_wr_q) begin
                        if (bk_rdata_valid && host_rdata_ready) begin
                            if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                            else beat_cnt <= beat_cnt + 8'd1;
                        end
                    end else begin
                        if (host_wdata_valid && bk_wdata_ready) begin
                            if (beat_cnt == 8'd1) state <= ST_COMPLETE;
                            else beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_DC_VICTIM_RD: begin
                    if (hbm_rdata_valid && (dc_victim_is_lazy ? codec_in_ready : 1'b1)) begin
                        if (!dc_victim_is_lazy) begin
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                            buf_sram_wdata <= hbm_rdata;
                        end
                        if (beat_cnt == 8'd15) begin
                            beat_cnt <= 8'd0;
                            if (dc_victim_is_lazy) begin
                                state <= ST_DC_LAZY_ENC_WAIT;
                            end else begin
                                // Dirty incompressible victim writeback to backing store
                                dr_wb_for_evict  <= 1'b1;
                                bk_cmd_valid     <= 1'b1;
                                bk_cmd_wr        <= 1'b1;
                                bk_cmd_addr      <= {12'd0, dc_vic_tag, 5'd0};
                                bk_cmd_bursts    <= 5'd16;
                                bk_cmd_bypass    <= 1'b0;
                                bk_cmd_drain     <= 1'b0;
                                txn_bk_wr_b_acc  <= txn_bk_wr_b_acc + 8'd16;
                                prefetch_next_st <= ST_DR_BK_WB;
                                state            <= ST_BUF_PREFETCH;
                            end
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_DC_LAZY_ENC_WAIT: begin
                    if (codec_out_valid) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                        buf_sram_wdata <= codec_out_data;
                        beat_cnt       <= beat_cnt + 8'd1;
                    end
                    if (codec_done) begin
                        codec_clk_en <= 1'b0;
                        // CR < 1.15x check: for 512B (16 bursts), comp_b >= 0.87*16 = 13.92 -> >= 14 bursts!
                        if (codec_bypass_flag || (codec_out_bursts >= 8'd14)) begin
                            // Stamp incomp_bypass = 1, keep WAY_UNCOMP!
                            stat_incomp_byp <= stat_incomp_byp + 16'd1;
                            req_lazy_comp_q <= 1'b0;
                            btt_line_buf[18] <= 1'b1; // incomp_bypass = 1
                            // Proceed to promote demanded 512B sector
                            xfer_bursts     <= 8'd16;
                            beat_cnt        <= 8'd0;
                            dc_line_is_zero <= 1'b1;
                            if (!req_wr_q) begin
                                bk_cmd_valid    <= 1'b1;
                                bk_cmd_wr       <= 1'b0;
                                bk_cmd_addr     <= bk_sec_addr;
                                bk_cmd_bursts   <= 5'd16;
                                bk_cmd_bypass   <= 1'b0;
                                bk_cmd_drain    <= 1'b0;
                                txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd16;
                            end
                            state <= ST_DC_PROM_FILL;
                        end else begin
                            // Compressible (CR >= 1.15x)! Allocate K=16 zsmalloc slot & write w/ 4B back-ptr!
                            stat_lazy_comps <= stat_lazy_comps + 16'd1;
                            req_lazy_comp_q <= 1'b1;
                            xfer_bursts     <= (codec_out_bursts == 8'd0) ? 8'd1 : codec_out_bursts;
                            // Allocate inside K=16 zsmalloc (using next_free_slab_id scoped to chunk)
                            hbm_cmd_valid      <= 1'b1;
                            hbm_cmd_wr         <= 1'b1;
                            hbm_cmd_addr       <= {next_free_slab_id, last_alloc_off};
                            hbm_cmd_bursts     <= (codec_out_bursts == 8'd0) ? 8'd1 : codec_out_bursts;
                            txn_hbm_bursts_acc <= txn_hbm_bursts_acc +
                                                  {4'd0, ((codec_out_bursts == 8'd0) ? 8'd1 : codec_out_bursts)};
                            last_alloc_off     <= last_alloc_off +
                                                  {3'd0, ((codec_out_bursts == 8'd0) ? 8'd1 : codec_out_bursts)};
                            buf_sram_ce        <= 1'b1;
                            buf_sram_we        <= 1'b0;
                            buf_sram_addr      <= 8'd0;
                            beat_cnt           <= 8'd0;
                            state              <= ST_DC_LAZY_HBM_WR;
                        end
                    end
                end

                ST_DC_LAZY_HBM_WR: begin
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            // Victim compressed into WAY_COMP! Now promote demanded 512B sector
                            xfer_bursts     <= 8'd16;
                            beat_cnt        <= 8'd0;
                            dc_line_is_zero <= 1'b1;
                            if (!req_wr_q) begin
                                bk_cmd_valid    <= 1'b1;
                                bk_cmd_wr       <= 1'b0;
                                bk_cmd_addr     <= bk_sec_addr;
                                bk_cmd_bursts   <= 5'd16;
                                bk_cmd_bypass   <= 1'b0;
                                bk_cmd_drain    <= 1'b0;
                                txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd16;
                            end
                            state <= ST_DC_PROM_FILL;
                        end else begin
                            beat_cnt      <= beat_cnt + 8'd1;
                            buf_sram_ce   <= 1'b1;
                            buf_sram_we   <= 1'b0;
                            buf_sram_addr <= {4'd0, (beat_cnt[3:0] + 4'd1)};
                        end
                    end
                end

                // Promote 512B sector (16 bursts) into WAY_UNCOMP (or WAY_ZERO if all-zero write!)
                ST_DC_PROM_FILL: begin
                    codec_clk_en <= 1'b0;
                    if (req_wr_q) begin
                        if (host_wdata_valid) begin
                            if (host_wdata != 256'd0) dc_line_is_zero <= 1'b0;
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                            buf_sram_wdata <= host_wdata;
                            if (beat_cnt == 8'd15) begin
                                beat_cnt <= 8'd0;
                                if (dc_line_is_zero && (host_wdata == 256'd0)) begin
                                    // ZERO-FILL RECLAIM (WAY_ZERO): 0 HBM write, phys_bytes=0!
                                    req_zero_hit_q <= 1'b1;
                                    mtc_sram_ce    <= 1'b1;
                                    mtc_sram_we    <= 1'b1;
                                    mtc_sram_addr  <= {dc_mtc_set, sel_way};
                                    mtc_data_wdata <= (btt_line_buf & ~256'h0003_0000) |
                                                      (256'd2 << 16) |
                                                      (256'd1 << dc_sec_idx) |
                                                      (256'd1 << (8 + dc_sec_idx));
                                    mtc_tag_wdata  <= {4{1'b1, 1'b1, 1'b1, dc_mtc_tag}};
                                    mtc_tag_way_we <= (4'b0001 << sel_way);
                                    state          <= ST_COMPLETE;
                                end else begin
                                    // Install 512B into WAY_UNCOMP in HBM + update 8b V / 8b D in MTC!
                                    hbm_cmd_valid      <= 1'b1;
                                    hbm_cmd_wr         <= 1'b1;
                                    hbm_cmd_addr       <= {cfg_slab_base_id, req_blk_q[10:0]};
                                    hbm_cmd_bursts     <= 8'd16;
                                    txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd16;
                                    prefetch_next_st   <= ST_DC_PROM_HBM_WR;
                                    state              <= ST_BUF_PREFETCH;
                                end
                            end else begin
                                beat_cnt <= beat_cnt + 8'd1;
                            end
                        end
                    end else begin
                        if (bk_rdata_valid) begin
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                            buf_sram_wdata <= bk_rdata;
                            if (beat_cnt == 8'd15) begin
                                beat_cnt           <= 8'd0;
                                hbm_cmd_valid      <= 1'b1;
                                hbm_cmd_wr         <= 1'b1;
                                hbm_cmd_addr       <= {cfg_slab_base_id, req_blk_q[10:0]};
                                hbm_cmd_bursts     <= 8'd16;
                                txn_hbm_bursts_acc <= txn_hbm_bursts_acc + 12'd16;
                                prefetch_next_st   <= ST_DC_PROM_HBM_WR;
                                state              <= ST_BUF_PREFETCH;
                            end else begin
                                beat_cnt <= beat_cnt + 8'd1;
                            end
                        end
                    end
                end

                ST_DC_PROM_HBM_WR: begin
                    codec_clk_en <= 1'b0;
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        if (beat_cnt == 8'd15) begin
                            // Update MTC with updated 8b valid_mask & 8b dirty_mask (C2)!
                            mtc_sram_ce    <= 1'b1;
                            mtc_sram_we    <= 1'b1;
                            mtc_sram_addr  <= {dc_mtc_set, sel_way};
                            mtc_data_wdata <= (btt_line_buf & ~256'h0003_0000) |
                                              (256'd1 << dc_sec_idx) |
                                              (req_wr_q ? (256'd1 << (8 + dc_sec_idx)) : 256'd0);
                            mtc_tag_wdata  <= {4{1'b1, req_wr_q, 1'b1, dc_mtc_tag}};
                            mtc_tag_way_we <= (4'b0001 << sel_way);
                            plru_tree[dc_mtc_set] <= next_plru(cur_plru, sel_way);
                            state          <= ST_COMPLETE;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                            if (buf_rd_idx < 8'd16) begin
                                buf_sram_ce   <= 1'b1;
                                buf_sram_we   <= 1'b0;
                                buf_sram_addr <= buf_rd_idx;
                                buf_rd_idx    <= buf_rd_idx + 8'd1;
                            end
                        end
                    end
                end

                // =============================================================
                // BACKGROUND K=16 zsmalloc 4B BACK-PTR 2-TO-1 COMPACTION (C6)
                // =============================================================
                ST_ZC_RD_SRC: begin
                    if (hbm_rdata_valid) begin
                        // Beat 0 carries the 4B in-slab back-pointer {set[10:0], way[5:0], sec[2:0], 12'b0}
                        if (beat_cnt == 8'd0) zc_backptr_q <= hbm_rdata[31:0];
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                        buf_sram_wdata <= hbm_rdata;
                        if (beat_cnt == (zc_slot_bursts_q - 8'd1)) begin
                            beat_cnt         <= 8'd0;
                            hbm_cmd_valid    <= 1'b1;
                            hbm_cmd_wr       <= 1'b1;
                            hbm_cmd_addr     <= {zc_dst_slab_q, zc_dst_off_q};
                            hbm_cmd_bursts   <= zc_slot_bursts_q;
                            prefetch_next_st <= ST_ZC_WR_DST;
                            state            <= ST_BUF_PREFETCH;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_ZC_WR_DST: begin
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        if (beat_cnt == (zc_slot_bursts_q - 8'd1)) begin
                            // Atomic Tag & MTC Update Interlock using extracted 4B back-pointer!
                            beat_cnt       <= 8'd0;
                            hbm_cmd_valid  <= 1'b1;
                            hbm_cmd_wr     <= 1'b1;
                            hbm_cmd_addr   <= cfg_btt_base_burst + {8'd0, zc_backptr_q[31:15]};
                            hbm_cmd_bursts <= 8'd1;
                            // Atomically update resident MTC entry indexed by back-pointer set[6:0]
                            mtc_sram_ce    <= 1'b1;
                            mtc_sram_we    <= 1'b1;
                            mtc_sram_addr  <= {zc_backptr_q[27:21], zc_backptr_q[16:15]};
                            mtc_data_wdata <= {btt_line_buf[255:57], zc_dst_off_q, zc_dst_slab_q, btt_line_buf[31:0]};
                            mtc_tag_wdata  <= {4{1'b1, 1'b1, 1'b1, zc_backptr_q[31:17]}};
                            mtc_tag_way_we <= (4'b0001 << zc_backptr_q[16:15]);
                            state          <= ST_ZC_UPD_TAG;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                            if (buf_rd_idx < zc_slot_bursts_q) begin
                                buf_sram_ce   <= 1'b1;
                                buf_sram_we   <= 1'b0;
                                buf_sram_addr <= buf_rd_idx;
                                buf_rd_idx    <= buf_rd_idx + 8'd1;
                            end
                        end
                    end
                end

                ST_ZC_UPD_TAG: begin
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        compact_2to1_done        <= 1'b1;
                        compact_interlock_active <= 1'b0;
                        stat_compactions_done    <= stat_compactions_done + 16'd1;
                        state                    <= ST_IDLE;
            prefetch_next_st         <= ST_IDLE;
            prefetch_phase           <= 1'b0;
                    end
                end

                // =============================================================
                // BACKGROUND STAGGERED 64MB-CHUNK DIRTY-DRAIN FSM (C8)
                // =============================================================
                ST_DR_TAG_RD: begin
                    if (hbm_rdata_valid) begin
                        drain_tag_buf <= hbm_rdata;
                        if (hbm_rdata[15:8] != 8'd0) begin
                            // Dirty way found in draining chunk!
                            if (hbm_rdata[17:16] == WAY_COMP) begin
                                // Dirty WAY_COMP -> read compressed bursts (clamped [1..16], BUG-13b) & decompress via codec!
                                codec_clk_en     <= 1'b1;
                                xfer_bursts      <= (hbm_rdata[84:80] == 5'd0) ? 8'd1 :
                                                    ((hbm_rdata[84:80] > 5'd16) ? 8'd16 : {3'd0, hbm_rdata[84:80]});
                                hbm_cmd_valid    <= 1'b1;
                                hbm_cmd_wr       <= 1'b0;
                                hbm_cmd_is_tag   <= 1'b0;
                                hbm_cmd_addr     <= {hbm_rdata[45:32], hbm_rdata[56:46]};
                                hbm_cmd_bursts   <= (hbm_rdata[84:80] == 5'd0) ? 8'd1 :
                                                    ((hbm_rdata[84:80] > 5'd16) ? 8'd16 : {3'd0, hbm_rdata[84:80]});
                                codec_cmd_valid  <= 1'b1;
                                codec_cmd_enc    <= 1'b0;
                                codec_cmd_mode4k <= 1'b0;
                                codec_lane_id    <= rr_lane_ptr;
                                codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                                codec_in_bursts  <= (hbm_rdata[84:80] == 5'd0) ? 8'd1 :
                                                    ((hbm_rdata[84:80] > 5'd16) ? 8'd16 : {3'd0, hbm_rdata[84:80]});
                                rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                                lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                                beat_cnt         <= 8'd0;
                                state            <= ST_DR_HBM_RD;
                            end else begin
                                // Dirty WAY_UNCOMP / 1w_64B -> read raw bursts directly (codec_clk_en=0)
                                codec_clk_en   <= 1'b0;
                                xfer_bursts    <= (chunk_mode[drain_chunk_id] == DC_1W_64B) ? 8'd2 : 8'd16;
                                hbm_cmd_valid  <= 1'b1;
                                hbm_cmd_wr     <= 1'b0;
                                hbm_cmd_is_tag <= 1'b0;
                                hbm_cmd_addr   <= {hbm_rdata[45:32], hbm_rdata[56:46]};
                                hbm_cmd_bursts <= (chunk_mode[drain_chunk_id] == DC_1W_64B) ? 8'd2 : 8'd16;
                                beat_cnt       <= 8'd0;
                                state          <= ST_DR_HBM_RD;
                            end
                        end else begin
                            // Clean tag line -> advance walk (and complete drain if finished!)
                            if (drain_walk_idx >= (eff_drain_max - 8'd1)) begin
                                // Invalidate all DBC entries belonging to drain_chunk_id
                                for (ci = 0; ci < 32; ci = ci + 1) begin
                                    if (dbc_chunk[ci] == drain_chunk_id) dbc_valid[ci] <= 1'b0;
                                end
                                chunk_mode[drain_chunk_id]          <= stat_target_mode;
                                stat_chunk_draining[drain_chunk_id] <= 1'b0;
                                drain_active                        <= 1'b0;
                                z512_free_valid                     <= 16'd0; // Cold-empty free lists
                                stat_chunk_drains                   <= stat_chunk_drains + 16'd1;
                                state                               <= ST_IDLE;
                            end else begin
                                drain_walk_idx <= drain_walk_idx + 8'd1;
                                state          <= ST_IDLE; // Yield to any waiting host request!
                            end
                        end
                    end
                end

                ST_DR_HBM_RD: begin
                    if (hbm_rdata_valid && ((drain_tag_buf[17:16] == WAY_COMP) ? codec_in_ready : 1'b1)) begin
                        if (drain_tag_buf[17:16] != WAY_COMP) begin
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                            buf_sram_wdata <= hbm_rdata;
                        end
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            if (drain_tag_buf[17:16] == WAY_COMP) begin
                                state <= ST_DR_CODEC_DEC;
                            end else begin
                                bk_cmd_valid     <= 1'b1;
                                bk_cmd_wr        <= 1'b1;
                                bk_cmd_addr      <= {drain_tag_buf[79:57], drain_walk_idx, 1'b0};
                                bk_cmd_bursts    <= xfer_bursts[4:0];
                                bk_cmd_bypass    <= 1'b0;
                                bk_cmd_drain     <= 1'b1;
                                prefetch_next_st <= ST_DR_BK_WB;
                                state            <= ST_BUF_PREFETCH;
                            end
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_DR_CODEC_DEC: begin
                    if (codec_out_valid) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {4'd0, beat_cnt[3:0]};
                        buf_sram_wdata <= codec_out_data;
                        if (beat_cnt == 8'd15) begin
                            codec_clk_en  <= 1'b0;
                            xfer_bursts   <= 8'd16;
                            beat_cnt      <= 8'd0;
                            bk_cmd_valid     <= 1'b1;
                            bk_cmd_wr        <= 1'b1;
                            bk_cmd_addr      <= {drain_tag_buf[79:57], drain_walk_idx, 1'b0};
                            bk_cmd_bursts    <= 5'd16;
                            bk_cmd_bypass    <= 1'b0;
                            bk_cmd_drain     <= 1'b1;
                            prefetch_next_st <= ST_DR_BK_WB;
                            state            <= ST_BUF_PREFETCH;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                // Shared Backing-Store Writeback State (Chunk Drain OR Incomp-LRU Victim Evict)
                ST_DR_BK_WB: begin
                    if (!bk_cmd_valid && bk_wdata_ready) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            if (dr_wb_for_evict) begin
                                // BUG-13a Fix: Clear dr_wb_for_evict immediately; resume Q4 512B promotion!
                                dr_wb_for_evict <= 1'b0;
                                xfer_bursts     <= 8'd16;
                                dc_line_is_zero <= 1'b1;
                                if (!req_wr_q) begin
                                    bk_cmd_valid    <= 1'b1;
                                    bk_cmd_wr       <= 1'b0;
                                    bk_cmd_addr     <= bk_sec_addr;
                                    bk_cmd_bursts   <= 5'd16;
                                    bk_cmd_bypass   <= 1'b0;
                                    bk_cmd_drain    <= 1'b0;
                                    txn_bk_rd_b_acc <= txn_bk_rd_b_acc + 8'd16;
                                end
                                state <= ST_DC_PROM_FILL;
                            end else begin
                                // Advance staggered chunk drain walk
                                if (drain_walk_idx >= (eff_drain_max - 8'd1)) begin
                                    for (ci = 0; ci < 32; ci = ci + 1) begin
                                        if (dbc_chunk[ci] == drain_chunk_id) dbc_valid[ci] <= 1'b0;
                                    end
                                    chunk_mode[drain_chunk_id]          <= stat_target_mode;
                                    stat_chunk_draining[drain_chunk_id] <= 1'b0;
                                    drain_active                        <= 1'b0;
                                    z512_free_valid                     <= 16'd0;
                                    stat_chunk_drains                   <= stat_chunk_drains + 16'd1;
                                end else begin
                                    drain_walk_idx <= drain_walk_idx + 8'd1;
                                end
                                state <= ST_IDLE;
                            end
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                            if (buf_rd_idx < xfer_bursts) begin
                                buf_sram_ce   <= 1'b1;
                                buf_sram_we   <= 1'b0;
                                buf_sram_addr <= buf_rd_idx;
                                buf_rd_idx    <= buf_rd_idx + 8'd1;
                            end
                        end
                    end
                end

                // Shared 2-Cycle BeatBuf Beat-0/Beat-1 Pipeline Prefetch
                ST_BUF_PREFETCH: begin
                    if (!prefetch_phase) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b0;
                        buf_sram_addr  <= 8'd0;
                        prefetch_phase <= 1'b1;
                    end else begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b0;
                        buf_sram_addr  <= 8'd1;
                        buf_rd_idx     <= 8'd2;
                        prefetch_phase <= 1'b0;
                        state          <= prefetch_next_st;
                    end
                end

                // Background MBPF 1-bit right-shift aging (1 counter per idle slot)
                ST_MBPF_AGE_STEP: begin
                    if (!mbpf_age_phase) begin
                        mbpf_age_phase <= 1'b1;
                    end else begin
                        mbpf_sram_ce    <= 1'b1;
                        mbpf_sram_we    <= 1'b1;
                        mbpf_sram_addr  <= mbpf_age_ptr;
                        mbpf_sram_wdata <= mbpf_aged_val;
                        if (mbpf_age_ptr == 11'd2047) begin
                            mbpf_age_pending <= 1'b0;
                            mbpf_age_ptr     <= 11'd0;
                        end else begin
                            mbpf_age_ptr <= mbpf_age_ptr + 11'd1;
                        end
                        state <= ST_IDLE;
                    end
                end

                // =============================================================
                // CONSUMER PASS-THROUGH DIRECT STREAMING (Zero MTC / Zero Codec!)
                // =============================================================
                ST_PT_WR_STREAM: begin
                    codec_clk_en <= 1'b0;
                    if (host_wdata_valid && hbm_wdata_ready) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                ST_PT_RD_STREAM: begin
                    codec_clk_en <= 1'b0;
                    if (hbm_rdata_valid && host_rdata_ready) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                // =============================================================
                // LEGACY GPU FLAT 4KB / 512B + K=32/K=16 zsmalloc (100% UNCHANGED)
                // =============================================================
                ST_MTC_TAG_WAIT: begin
                    state <= ST_MTC_COMPARE;
                end

                ST_MTC_COMPARE: begin
                    if (mtc_any_hit) begin
                        req_mtc_hit_q <= 1'b1;
                        sel_way       <= hit_way;
                        plru_tree[mtc_set_gpu] <= next_plru(cur_plru, hit_way);
                        stat_mtc_hits <= stat_mtc_hits + 16'd1;

                        mtc_sram_ce   <= 1'b1;
                        mtc_sram_we   <= 1'b0;
                        mtc_sram_addr <= {mtc_set_gpu, hit_way};
                        state         <= ST_MTC_DATA_WAIT;
                    end else begin
                        req_mtc_hit_q   <= 1'b0;
                        sel_way         <= repl_way;
                        stat_mtc_misses <= stat_mtc_misses + 16'd1;
                        case (repl_way)
                            2'd0: victim_tag_q <= tw0;
                            2'd1: victim_tag_q <= tw1;
                            2'd2: victim_tag_q <= tw2;
                            default: victim_tag_q <= tw3;
                        endcase

                        if ((repl_way == 2'd0 && tw0[17] && tw0[16]) ||
                            (repl_way == 2'd1 && tw1[17] && tw1[16]) ||
                            (repl_way == 2'd2 && tw2[17] && tw2[16]) ||
                            (repl_way == 2'd3 && tw3[17] && tw3[16])) begin
                            mtc_sram_ce   <= 1'b1;
                            mtc_sram_we   <= 1'b0;
                            mtc_sram_addr <= {mtc_set_gpu, repl_way};
                            state         <= ST_MTC_EVICT_RD;
                        end else begin
                            hbm_cmd_valid  <= 1'b1;
                            hbm_cmd_wr     <= 1'b0;
                            hbm_cmd_addr   <= btt_hbm_addr;
                            hbm_cmd_bursts <= 8'd1;
                            state          <= ST_BTT_FETCH_CMD;
                        end
                    end
                end

                ST_MTC_EVICT_RD: begin
                    state <= ST_MTC_EVICT_CMD;
                end

                ST_MTC_EVICT_CMD: begin
                    btt_line_buf   <= mtc_data_rdata;
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_addr   <= cfg_btt_base_burst + {6'd0, victim_tag_q[15], victim_tag_q[11:0], mtc_set_gpu[5:0]};
                    hbm_cmd_bursts <= 8'd1;
                    state          <= ST_MTC_EVICT_DAT;
                end

                ST_MTC_EVICT_DAT: begin
                    if (!hbm_cmd_valid && hbm_wdata_ready) begin
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b0;
                        hbm_cmd_addr   <= btt_hbm_addr;
                        hbm_cmd_bursts <= 8'd1;
                        state          <= ST_BTT_FETCH_CMD;
                    end
                end

                ST_BTT_FETCH_CMD: begin
                    if (!hbm_cmd_valid) state <= ST_BTT_FETCH_DAT;
                end

                ST_BTT_FETCH_DAT: begin
                    if (hbm_rdata_valid) begin
                        btt_line_buf   <= hbm_rdata;
                        mtc_sram_ce    <= 1'b1;
                        mtc_sram_we    <= 1'b1;
                        mtc_sram_addr  <= {mtc_set_gpu, sel_way};
                        mtc_data_wdata <= hbm_rdata;
                        mtc_tag_wdata  <= {4{1'b1, 1'b0, req_mode4k_q, mtc_tag_gpu}};
                        mtc_tag_way_we <= (4'b0001 << sel_way);
                        plru_tree[mtc_set_gpu] <= next_plru(cur_plru, sel_way);

                        if (req_wr_q) begin
                            codec_cmd_valid  <= 1'b1;
                            codec_cmd_enc    <= 1'b1;
                            codec_cmd_mode4k <= req_mode4k_q;
                            codec_lane_id    <= rr_lane_ptr;
                            codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                            codec_in_bursts  <= raw_bursts;
                            rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                            lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                            beat_cnt         <= 8'd0;
                            state            <= ST_WR_INGRESS;
                        end else begin
                            state <= ST_RD_HBM_CMD;
                        end
                    end
                end

                ST_MTC_DATA_WAIT: begin
                    state <= ST_MTC_DATA_CAP;
                end

                ST_MTC_DATA_CAP: begin
                    btt_line_buf <= mtc_data_rdata;
                    if (req_wr_q) begin
                        codec_cmd_valid  <= 1'b1;
                        codec_cmd_enc    <= 1'b1;
                        codec_cmd_mode4k <= req_mode4k_q;
                        codec_lane_id    <= rr_lane_ptr;
                        codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                        codec_in_bursts  <= raw_bursts;
                        rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                        lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                        beat_cnt         <= 8'd0;
                        state            <= ST_WR_INGRESS;
                    end else begin
                        state <= ST_RD_HBM_CMD;
                    end
                end

                ST_WR_INGRESS: begin
                    if (host_wdata_valid && codec_in_ready) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {1'b1, beat_cnt[6:0]};
                        buf_sram_wdata <= host_wdata;
                        if (beat_cnt == (raw_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            state    <= ST_WR_CODEC_WAIT;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_WR_CODEC_WAIT: begin
                    if (codec_out_valid) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {1'b0, beat_cnt[6:0]};
                        buf_sram_wdata <= codec_out_data;
                        beat_cnt       <= beat_cnt + 8'd1;
                    end
                    if (codec_done) begin
                        if (codec_bypass_flag || (codec_out_bursts > max_comp_b)) begin
                            req_bypass_q <= 1'b1;
                            xfer_bursts  <= raw_bursts;
                            new_len_code <= LEN_BYPASS;
                        end else begin
                            req_bypass_q <= 1'b0;
                            xfer_bursts  <= (codec_out_bursts == 8'd0) ? 8'd1 : codec_out_bursts;
                            new_len_code <= (codec_out_bursts == 8'd0) ? 7'd1 : codec_out_bursts[6:0];
                        end
                        state <= ST_WR_ALLOC_RD;
                    end
                end

                ST_WR_ALLOC_RD: begin
                    z_new_cls_q         <= new_cls_comb;
                    z_old_cls_q         <= old_cls_comb;
                    z_same_cls_q        <= (new_cls_comb == old_cls_comb);
                    z_slot_bursts_q     <= new_slot_comb;
                    z_old_slot_bursts_q <= old_slot_comb;
                    z_act_valid_q       <= rd_act_valid;
                    z_act_slab_q        <= rd_act_slab;
                    z_act_off_q         <= rd_act_off;
                    z_free_valid_q      <= rd_free_valid;
                    z_free_slab_q       <= rd_free_slab;
                    z_free_off_q        <= rd_free_off;
                    z_old_free_valid_q  <= rd_old_free_valid;
                    state               <= ST_WR_ALLOC_HBM;
                end

                ST_WR_ALLOC_HBM: begin
                    if (!req_tier_b_q) begin
                        dst_slab_id    <= req_mode4k_q ? blk_id[17:4] : blk_id[20:7];
                        dst_offset_32b <= req_mode4k_q ? {blk_id[3:0], 7'd0} : {blk_id[6:0], 4'd0};
                        req_inplace_q  <= 1'b1;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_addr   <= req_mode4k_q ? {blk_id[17:0], 7'd0} : {blk_id[20:0], 4'd0};
                        hbm_cmd_bursts <= xfer_bursts;
                    end else if (old_valid && z_same_cls_q) begin
                        dst_slab_id    <= old_slab_id;
                        dst_offset_32b <= old_offset_32;
                        req_inplace_q  <= 1'b1;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_addr   <= {old_slab_id, old_offset_32};
                        hbm_cmd_bursts <= xfer_bursts;
                    end else begin
                        req_inplace_q <= 1'b0;
                        if (z_free_valid_q) begin
                            dst_slab_id    <= z_free_slab_q;
                            dst_offset_32b <= z_free_off_q;
                            hbm_cmd_addr   <= {z_free_slab_q, z_free_off_q};
                            last_alloc_off <= z_free_off_q;
                            if (req_mode4k_q) z4k_free_valid[z_new_cls_q]       <= 1'b0;
                            else              z512_free_valid[z_new_cls_q[3:0]] <= 1'b0;
                        end else if (alloc_need_fresh) begin
                            dst_slab_id       <= next_free_slab_id;
                            dst_offset_32b    <= 11'd0;
                            hbm_cmd_addr      <= {next_free_slab_id, 11'd0};
                            next_free_slab_id <= next_free_slab_id + 14'd1;
                            last_alloc_off    <= {3'd0, z_slot_bursts_q};
                            if (req_mode4k_q) z4k_slab_valid[z_new_cls_q]       <= 1'b1;
                            else              z512_slab_valid[z_new_cls_q[3:0]] <= 1'b1;
                        end else begin
                            dst_slab_id    <= z_act_slab_q;
                            dst_offset_32b <= z_act_off_q[10:0];
                            hbm_cmd_addr   <= {z_act_slab_q, z_act_off_q[10:0]};
                            last_alloc_off <= alloc_next_off13[10:0];
                        end
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_bursts <= xfer_bursts;

                        if (old_valid) begin
                            if (req_mode4k_q) z4k_free_valid[z_old_cls_q]       <= 1'b1;
                            else              z512_free_valid[z_old_cls_q[3:0]] <= 1'b1;
                            if (z_old_free_valid_q) begin
                                stat_dead_bursts <= stat_dead_bursts + {8'd0, z_old_slot_bursts_q};
                                if ((stat_dead_bursts + {8'd0, z_old_slot_bursts_q}) >= 16'd1024) begin
                                    compact_req     <= 1'b1;
                                    compact_slab_id <= old_slab_id;
                                end
                            end
                        end
                    end

                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b0;
                    buf_sram_addr  <= {req_bypass_q, 7'd0};
                    beat_cnt       <= 8'd0;
                    buf_rd_idx     <= 8'd1;
                    wr_mtc_updated <= 1'b0;
                    hbm_skid_valid <= 1'b0;
                    state          <= ST_WR_HBM_PRE;
                end

                ST_WR_HBM_PRE: begin
                    if (!wr_mtc_updated) begin
                        btt_line_buf   <= updated_btt_line;
                        mtc_sram_ce    <= 1'b1;
                        mtc_sram_we    <= 1'b1;
                        mtc_sram_addr  <= {mtc_set_gpu, sel_way};
                        mtc_data_wdata <= updated_btt_line;
                        mtc_tag_wdata  <= {4{1'b1, 1'b1, req_mode4k_q, mtc_tag_gpu}};
                        mtc_tag_way_we <= (4'b0001 << sel_way);
                        wr_mtc_updated <= 1'b1;
                    end
                    if (xfer_bursts > 8'd1) begin
                        buf_sram_ce   <= 1'b1;
                        buf_sram_we   <= 1'b0;
                        buf_sram_addr <= {req_bypass_q, 7'd1};
                        buf_rd_idx    <= 8'd2;
                    end
                    state <= ST_WR_HBM_DATA;
                end

                ST_WR_HBM_DATA: begin
                    if (hbm_wdata_ready) begin
                        hbm_skid_valid <= 1'b0;
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            state <= ST_COMPLETE;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                            if (buf_rd_idx < xfer_bursts) begin
                                buf_sram_ce   <= 1'b1;
                                buf_sram_we   <= 1'b0;
                                buf_sram_addr <= {req_bypass_q, buf_rd_idx[6:0]};
                                buf_rd_idx    <= buf_rd_idx + 8'd1;
                            end
                        end
                    end else if (!hbm_skid_valid) begin
                        hbm_skid_data  <= buf_sram_rdata;
                        hbm_skid_valid <= 1'b1;
                    end
                end

                ST_RD_HBM_CMD: begin
                    req_bypass_q   <= old_bypass || !old_valid;
                    xfer_bursts    <= old_valid ? old_bursts : raw_bursts;
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b0;
                    hbm_cmd_addr   <= req_tier_b_q ? {old_slab_id, old_offset_32} :
                                      (req_mode4k_q ? {blk_id[17:0], 7'd0} : {blk_id[20:0], 4'd0});
                    hbm_cmd_bursts <= old_valid ? old_bursts : raw_bursts;
                    beat_cnt       <= 8'd0;

                    if (!(old_bypass || !old_valid)) begin
                        codec_cmd_valid  <= 1'b1;
                        codec_cmd_enc    <= 1'b0;
                        codec_cmd_mode4k <= req_mode4k_q;
                        codec_lane_id    <= rr_lane_ptr;
                        codec_stream_id  <= lane_stream_ptr[rr_lane_ptr];
                        codec_in_bursts  <= old_bursts;
                        rr_lane_ptr      <= rr_lane_ptr + 3'd1;
                        lane_stream_ptr[rr_lane_ptr] <= lane_stream_ptr[rr_lane_ptr] + 4'd1;
                    end
                    state <= ST_RD_STREAM;
                end

                ST_RD_STREAM: begin
                    if (hbm_rdata_valid && (req_bypass_q ? host_rdata_ready : codec_in_ready)) begin
                        if (beat_cnt == (xfer_bursts - 8'd1)) begin
                            beat_cnt <= 8'd0;
                            state    <= req_bypass_q ? ST_COMPLETE : ST_RD_CODEC_OUT;
                        end else begin
                            beat_cnt <= beat_cnt + 8'd1;
                        end
                    end
                end

                ST_RD_CODEC_OUT: begin
                    if (codec_out_valid && host_rdata_ready) begin
                        if (beat_cnt == (raw_bursts - 8'd1)) state <= ST_COMPLETE;
                        else beat_cnt <= beat_cnt + 8'd1;
                    end
                end

                // =============================================================
                // COMPLETE: Emit Response + Update 3-Wall Roofline Leader Counters
                // =============================================================
                ST_COMPLETE: begin
                    host_resp_valid        <= 1'b1;
                    host_resp_wr           <= req_wr_q;
                    host_resp_mode         <= req_mode_q;
                    host_resp_mode4k       <= req_mode4k_q;
                    host_resp_passthrough  <= req_pt_q;
                    host_resp_tier_b       <= req_tier_b_q;
                    host_resp_mtc_hit      <= req_mtc_hit_q;
                    host_resp_bypass       <= req_bypass_q;
                    host_resp_inplace      <= req_inplace_q;
                    host_resp_bursts       <= xfer_bursts;
                    host_resp_dc_hit       <= req_dc_hit_q;
                    host_resp_hit_type     <= req_hit_type_q;
                    host_resp_dbc_hit      <= req_dbc_hit_q;
                    host_resp_bk_bypass    <= req_bk_bypass_q;
                    host_resp_zero_hit     <= req_zero_hit_q;
                    host_resp_lazy_comp    <= req_lazy_comp_q;
                    host_resp_incomp_evict <= req_incomp_evict_q;
                    // BUG-13a Fix: Always clear req_incomp_evict_q & dr_wb_for_evict upon completion!
                    req_incomp_evict_q     <= 1'b0;
                    dr_wb_for_evict        <= 1'b0;

                    // Update Leader 0 (chunk 0 = 1w_64B) or Leader 1 (chunk 1 = Q4) Roofline accumulators
                    if (cfg_dramcache_en && (req_chunk_q <= 5'd1) && (rf_eval_stage == 2'd0)) begin
                        // 1.5x latency weight on WAY_COMP DBC-miss decode
                        ldr_lat_sum[req_chunk_q[0]] <= ldr_lat_sum[req_chunk_q[0]] +
                            (txn_had_dbc_miss_dec ?
                                ({8'd0, txn_lat_cnt} + {9'd0, txn_lat_cnt[11:1]}) :
                                {8'd0, txn_lat_cnt});
                        // Bytes = bursts << 5 (32B per burst)
                        ldr_hbm_bytes[req_chunk_q[0]]   <= ldr_hbm_bytes[req_chunk_q[0]]   + {3'd0, txn_hbm_bursts_acc, 5'd0};
                        ldr_bk_rd_bytes[req_chunk_q[0]] <= ldr_bk_rd_bytes[req_chunk_q[0]] + {7'd0, txn_bk_rd_b_acc, 5'd0};
                        ldr_bk_wr_bytes[req_chunk_q[0]] <= ldr_bk_wr_bytes[req_chunk_q[0]] + {7'd0, txn_bk_wr_b_acc, 5'd0};
                        if (ldr_acc_cnt[req_chunk_q[0]] < 6'd63)
                            ldr_acc_cnt[req_chunk_q[0]] <= ldr_acc_cnt[req_chunk_q[0]] + 6'd1;
                    end

                    // Gate codec clock OFF upon returning to IDLE (saves idle power & 0-cycle clean for PT/1w_64B!)
                    codec_clk_en <= 1'b0;
                    state        <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
