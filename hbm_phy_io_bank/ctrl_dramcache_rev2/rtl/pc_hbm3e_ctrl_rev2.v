// =============================================================================
// pc_hbm3e_ctrl_rev2.v
//
// UNIFIED REV-2 HBM3E CONTROLLER (`pc_hbm3e_ctrl_rev2`)
// Single Non-Blocking 512B-Only Silicon Engine for:
//   - CPU Compressed HBM3E DRAM-Cache (DDR5 + CXL 3.0):
//       mode 2'b00: 1w_64B + SD (Inline ECC, K=1/K=4 MBPF bypass, codec_clk_en=0)
//       mode 2'b01: Q4_64T_512B (Lazy-Victim, 16KB MTC, 4B+1B serial tag probe,
//                   32KB 2-bank 512b WB DBC, K=16 zsmalloc 4B back-ptr compaction)
//       mode 2'b11: Raw Consumer Pass-Through (direct HBM, codec_clk_en=0)
//   - GPU Flat 512B Compressed Memory (cfg_gpu_flat_mode=1):
//       Idle-Tag 3-Wall Hardware Roofline (PT <-> Comp 512B, 0% leader overhead,
//       64-fill warmup, 2x winning 384-req windows, exponential backoff demote)
//
// Locked Rev-2 Architectural & Physical Upgrades:
//   1. Parameterized N_MSHR=16 (fallback N_MSHR=8) + Split Hit-Under-Miss (HUM)
//      + Secondary-Miss Coalescing + Out-of-Order host_req_id/host_resp_id[4:0].
//   2. 2-Bank 512b-Wide 32KB/PC DBC (2x %53 sram_dbc_16kb_6t: dbc0=even beats,
//      dbc1=odd beats -> 1-cycle 64B hit, 8-cycle 512B fill, ZERO new SRAMs!).
//   3. N_VBQ=4 Background Victim-Compress & Dirty-DBC-HBM-WB Queue + 512B Set
//      Headroom + Critical-Word-First (CWF, 64B beat-2 serve).
//   4. Hot-Reheat LOCKED OFF; CPU 3-Wall [192,320] + 6.25% (>>4) deadband +
//      Q8 26/64/255 defaults; GPU Idle-Tag 3-Wall Roofline.
//   5. ZERO Combinational Port-to-Port Feedthroughs: 1-cycle registered 256b
//      slices on host_rdata*, hbm_wdata*, bk_wdata*, codec_in_* + 1-entry
//      codec_out_data ingress skid register!
//   6. Native ASAP7 ICGx4_ASAP7_75t_SL fine-grained FF clock-gating on MSHR,
//      VBQ/drain, and Q4/Roofline/zsmalloc banks (clean registered ENA, active
//      during !rst_n for 0 X-prop!) + 100% sync-reset DFFHQN (0 DFFASRHQN!).
//   7. All Rev-1 BUG-10a/b/c, BUG-11a/b, BUG-12, BUG-13a/b fixes baked in.
//
// Spec: /home/matt/compression/UNIFIED_REV2_CONTROLLER_SPEC.md
// =============================================================================
`timescale 1ns/1ps

// -----------------------------------------------------------------------------
// Glitch-Free Integrated Clock Gate Wrapper (Native ASAP7 ICGx4 in synthesis!)
// -----------------------------------------------------------------------------
module dramcache_rev2_icg (
    input  wire clk,
    input  wire en,
    output wire gclk
);
`ifdef SYNTHESIS
    ICGx2_ASAP7_75t_SL u_icg (
        .CLK  (clk),
        .ENA  (en),
        .SE   (1'b0),
        .GCLK (gclk)
    );
`else
    reg en_lat;
    /* verilator lint_off LATCH */
    always @(clk or en) begin
        if (!clk) en_lat = en;
    end
    /* verilator lint_on LATCH */
    assign gclk = clk & en_lat;
`endif
endmodule

module pc_hbm3e_ctrl_rev2 #(
    parameter integer N_MSHR    = 32,
    parameter integer LOG2_MSHR = 5,
    parameter integer N_VBQ     = 4
)(
    input  wire                 clk,
    input  wire                 rst_n,

    // -------------------------------------------------------------------------
    // Mode, RMT, Chunk & Adaptive Roofline CSR Configuration (NORTH)
    // -------------------------------------------------------------------------
    input  wire                 cfg_gpu_flat_mode,     // 0=CPU DRAM-Cache, 1=GPU 512B Flat+IdleTag
    input  wire                 cfg_dramcache_en,      // 1=Unified Rev-2, 0=legacy 512B GPU/PT compat
    input  wire                 cfg_passthrough_all,   // Global kill-switch -> codec_clk_en=0
    input  wire [24:0]          cfg_btt_base_burst,
    input  wire [13:0]          cfg_slab_base_id,

    input  wire                 csr_we,
    input  wire [2:0]           csr_idx,
    input  wire [20:0]          csr_base,
    input  wire [20:0]          csr_mask,
    input  wire [1:0]           csr_mode,
    input  wire                 csr_tier_b,
    input  wire                 csr_valid,

    input  wire                 csr_chunk_we,
    input  wire [4:0]           csr_chunk_id,
    input  wire [1:0]           csr_chunk_mode,
    input  wire                 csr_chunk_pin,

    input  wire [5:0]           cfg_roofline_win,      // Default 48 when 0
    input  wire [7:0]           cfg_hbm_bw_inv_q8,     // Default 26 @ 1.0GHz when 0
    input  wire [9:0]           cfg_bk_bw_inv_q8,      // 10b: Default 64 (DDR5), unsaturated 256/307 (CXL3 @ 1.0/1.2GHz)
    input  wire [7:0]           cfg_psel_hyst,         // 0=default 32 -> [224,288] (or 64 -> [192,320])
    input  wire [2:0]           cfg_rf_db_shift,       // 0=default 5 -> 3.125% (>>5) (or 4 -> 6.25% >>4)
    input  wire [15:0]          cfg_dwell_thresh,      // Default 32768 when 0
    input  wire [7:0]           cfg_drain_walk_max,    // Default 4 when 0
    input  wire [16:0]          cfg_mbpf_age_thresh,   // Default 8191 when 0
    input  wire [9:0]           cfg_gpu_win,           // Default 384 when 0
    input  wire [6:0]           cfg_gpu_warmup_fills,  // Default 64 when 0
    input  wire [5:0]           host_inflight_rd_cnt,

    // K=16 zsmalloc 4B Back-Pointer 2-to-1 Background Compaction
    input  wire                 compact_2to1_req,
    input  wire [3:0]           compact_2to1_cls,
    input  wire [13:0]          compact_src_slab,
    input  wire [10:0]          compact_src_off,
    input  wire [13:0]          compact_dst_slab,
    input  wire [10:0]          compact_dst_off,
    output reg                  compact_2to1_done,
    output reg                  compact_interlock_active,

    // AVFS Canary Replica (EAST)
    input  wire [7:0]           avfs_canary_code,
    output reg  [7:0]           avfs_vdd_trim,
    output reg                  avfs_alert,

    // -------------------------------------------------------------------------
    // Host Out-of-Order Request / Data / Response Interface (NORTH)
    // -------------------------------------------------------------------------
    input  wire                 host_req_valid,
    output wire                 host_req_ready,
    input  wire [5:0]           host_req_id,
    input  wire                 host_req_wr,
    input  wire [20:0]          host_req_blk_addr,     // 512B block addr (21b)
    input  wire                 host_req_user_ovr,
    input  wire [1:0]           host_req_user_mode,
    input  wire [7:0]           host_req_pt_bursts,
    input  wire [4:0]           host_req_chunk_id,
    input  wire [2:0]           host_req_subline,      // 64B subline 0..7 inside 512B block
    input  wire [15:0]          host_req_ext_tag,
    input  wire                 host_req_is_zero,      // Optional all-zero write/read hint

    input  wire                 host_wdata_valid,
    output wire                 host_wdata_ready,
    input  wire [255:0]         host_wdata,

    // Strictly Registered 256b Host Read Data Output (0 comb feedthrough!)
    output reg                  host_rdata_valid,
    input  wire                 host_rdata_ready,
    output reg  [255:0]         host_rdata,
    output reg                  host_rdata_last,
    output reg  [5:0]           host_rdata_id,

    // Strictly Registered Out-of-Order Completion Response
    output reg                  host_resp_valid,
    output reg  [5:0]           host_resp_id,
    output reg                  host_resp_wr,
    output reg  [1:0]           host_resp_mode,
    output reg                  host_resp_passthrough,
    output reg                  host_resp_tier_b,
    output reg                  host_resp_mtc_hit,
    output reg                  host_resp_bypass,
    output reg                  host_resp_inplace,
    output reg  [7:0]           host_resp_bursts,
    output reg                  host_resp_dc_hit,
    output reg  [2:0]           host_resp_hit_type,
    output reg                  host_resp_dbc_hit,
    output reg                  host_resp_bk_bypass,
    output reg                  host_resp_zero_hit,
    output reg                  host_resp_lazy_comp,
    output reg                  host_resp_incomp_evict,
    output reg                  host_resp_cwf,
    output reg                  host_resp_coalesced,

    // -------------------------------------------------------------------------
    // HBM3E MC Tagged Non-Blocking Interface (SOUTH)
    // -------------------------------------------------------------------------
    output reg                  hbm_cmd_valid,
    input  wire                 hbm_cmd_ready,
    output reg                  hbm_cmd_wr,
    output reg                  hbm_cmd_is_tag,
    output reg  [5:0]           hbm_cmd_id,
    output reg  [24:0]          hbm_cmd_addr,
    output reg  [7:0]           hbm_cmd_bursts,
    input  wire                 hbm_inline_tag_hit,
    input  wire                 hbm_inline_dirty,

    // Strictly Registered 256b HBM Write Data Output (0 comb feedthrough!)
    output reg                  hbm_wdata_valid,
    input  wire                 hbm_wdata_ready,
    output reg  [255:0]         hbm_wdata,
    output reg                  hbm_wdata_last,

    input  wire                 hbm_rdata_valid,
    output wire                 hbm_rdata_ready,
    input  wire [255:0]         hbm_rdata,
    input  wire [5:0]           hbm_rdata_id,

    // -------------------------------------------------------------------------
    // DDR5 / CXL 3.0 Tagged Non-Blocking Backing Interface (NORTH)
    // -------------------------------------------------------------------------
    output reg                  bk_cmd_valid,
    input  wire                 bk_cmd_ready,
    output reg                  bk_cmd_wr,
    output reg                  bk_cmd_bypass,
    output reg                  bk_cmd_drain,
    output reg                  bk_cmd_cwf,
    output reg  [4:0]           bk_cmd_id,
    output reg  [31:0]          bk_cmd_addr,
    output reg  [4:0]           bk_cmd_bursts,

    // Strictly Registered 256b Backing Write Data Output (0 comb feedthrough!)
    output reg                  bk_wdata_valid,
    input  wire                 bk_wdata_ready,
    output reg  [255:0]         bk_wdata,
    output reg                  bk_wdata_last,

    input  wire                 bk_rdata_valid,
    output wire                 bk_rdata_ready,
    input  wire [255:0]         bk_rdata,
    input  wire [4:0]           bk_rdata_id,
    input  wire                 bk_rdata_last,

    // -------------------------------------------------------------------------
    // Reused %53 0-DRC BSIM4 SRAM Interfaces (WEST: MTC+DBC0+DBC1, EAST: BUF+MBPF)
    // -------------------------------------------------------------------------
    // 1) sram_mtc_16kb_6t (WEST)
    output reg                  mtc_sram_ce,
    output reg                  mtc_sram_we,
    output reg  [8:0]           mtc_sram_addr,
    output reg  [255:0]         mtc_data_wdata,
    input  wire [255:0]         mtc_data_rdata,
    output reg  [71:0]          mtc_tag_wdata,
    output reg  [3:0]           mtc_tag_way_we,
    input  wire [71:0]          mtc_tag_rdata,

    // 2) sram_dbc_16kb_6t #0 — EVEN 32B beats (beat[0]==0) (WEST)
    output reg                  dbc0_sram_ce,
    output reg                  dbc0_sram_we,
    output reg  [8:0]           dbc0_sram_addr,
    output reg  [255:0]         dbc0_data_wdata,
    input  wire [255:0]         dbc0_data_rdata,
    output wire [95:0]          dbc0_tag_wdata,
    output wire [3:0]           dbc0_tag_way_we,
    input  wire [95:0]          dbc0_tag_rdata,

    // 3) sram_dbc_16kb_6t #1 — ODD 32B beats (beat[0]==1) (WEST)
    output reg                  dbc1_sram_ce,
    output reg                  dbc1_sram_we,
    output reg  [8:0]           dbc1_sram_addr,
    output reg  [255:0]         dbc1_data_wdata,
    input  wire [255:0]         dbc1_data_rdata,
    output wire [95:0]          dbc1_tag_wdata,
    output wire [3:0]           dbc1_tag_way_we,
    input  wire [95:0]          dbc1_tag_rdata,

    // 4) sram_beatbuf_8kb_6t (EAST)
    output reg                  buf_sram_ce,
    output reg                  buf_sram_we,
    output reg  [7:0]           buf_sram_addr,
    output reg  [255:0]         buf_sram_wdata,
    input  wire [255:0]         buf_sram_rdata,

    // 5) sram_mbpf_512b_6t (EAST)
    output reg                  mbpf_sram_ce,
    output reg                  mbpf_sram_we,
    output reg  [10:0]          mbpf_sram_addr,
    output reg  [1:0]           mbpf_sram_wdata,
    input  wire [1:0]           mbpf_sram_rdata,

    // -------------------------------------------------------------------------
    // Lossless Codec Engine Interface (NORTH) — Strictly Registered I/O!
    // -------------------------------------------------------------------------
    output reg                  codec_clk_en,
    output reg                  codec_cmd_valid,
    input  wire                 codec_cmd_ready,
    output reg                  codec_cmd_enc,
    output wire                 codec_cmd_mode4k,      // Tied 0 (512B-only Rev-2!)
    output reg  [2:0]           codec_lane_id,
    output reg  [3:0]           codec_stream_id,
    output reg  [7:0]           codec_in_bursts,
    output reg                  codec_in_valid,
    input  wire                 codec_in_ready,
    output reg  [255:0]         codec_in_data,
    input  wire                 codec_out_valid,
    output reg                  codec_out_ready,
    input  wire [255:0]         codec_out_data,
    input  wire                 codec_done,
    input  wire                 codec_bypass_flag,
    input  wire [7:0]           codec_out_bursts,

    // -------------------------------------------------------------------------
    // Status, Compaction & Telemetry Outputs (NORTH)
    // -------------------------------------------------------------------------
    output reg                  compact_req,
    output reg  [13:0]          compact_slab_id,
    output wire [13:0]          stat_active_slab,
    output wire [10:0]          stat_active_offset,
    output reg  [15:0]          stat_dead_bursts,
    output reg  [15:0]          stat_mtc_hits,
    output reg  [15:0]          stat_mtc_misses,
    output reg  [15:0]          stat_pt_ops,
    output reg  [8:0]           stat_psel_mode,
    output reg  [9:0]           stat_psel_k,
    output reg  [1:0]           stat_target_mode,
    output reg  [17:0]          stat_chunk_draining,
    output wire [35:0]          stat_chunk_modes,
    output reg  [15:0]          stat_dbc_hits,
    output reg  [15:0]          stat_dbc_misses,
    output reg  [15:0]          stat_tag_probes,
    output reg  [15:0]          stat_lazy_comps,
    output reg  [15:0]          stat_incomp_byp,
    output reg  [15:0]          stat_compactions_done,
    output reg  [15:0]          stat_chunk_drains,

    // New Rev-2 Telemetry
    output wire [5:0]           stat_mshr_occ,
    output wire [2:0]           stat_vbq_occ,
    output reg  [15:0]          stat_hum_hits,
    output reg  [15:0]          stat_coalesced_hits,
    output reg  [15:0]          stat_cwf_serves,
    output reg                  stat_gpu_active_pt,
    output reg  [7:0]           stat_gpu_promotes,
    output reg  [7:0]           stat_gpu_demotes,
    output wire                 stat_icg_mshr_en,
    output wire                 stat_icg_vbq_en,
    output wire                 stat_icg_q4_en
);

    // Unused tie-offs for zero-warning lint & 512B-only mode
    assign codec_cmd_mode4k = 1'b0;
    assign dbc0_tag_wdata   = 96'd0;
    assign dbc0_tag_way_we  = 4'd0;
    assign dbc1_tag_wdata   = 96'd0;
    assign dbc1_tag_way_we  = 4'd0;

    // -------------------------------------------------------------------------
    // Local Constants & Modes
    // -------------------------------------------------------------------------
    localparam [1:0]
        DC_1W_64B   = 2'b00,
        DC_Q4_512B  = 2'b01,
        DC_GPU_512B = 2'b10,
        DC_RAW_PT   = 2'b11;

    localparam [1:0]
        WAY_EMPTY  = 2'b00,
        WAY_UNCOMP = 2'b01,
        WAY_COMP   = 2'b10,
        WAY_ZERO   = 2'b11;

    // MSHR entry lifecycle states (4-bit)
    localparam [3:0]
        MS_FREE          = 4'd0,
        MS_MTC_RD_TAG    = 4'd1,
        MS_MTC_RD_DAT    = 4'd2,
        MS_TAG_HASH_CMD  = 4'd3,
        MS_TAG_HASH_WAIT = 4'd4,
        MS_TAG_DESC_CMD  = 4'd5,
        MS_TAG_DESC_WAIT = 4'd6,
        MS_MBPF_RD       = 4'd7,
        MS_SETHDR_CMD    = 4'd8,
        MS_SETHDR_WAIT   = 4'd9,
        MS_BK_BYP_CMD    = 4'd10,
        MS_BK_BYP_WAIT   = 4'd11,
        MS_BK_PROM_CMD   = 4'd12,
        MS_BK_PROM_WAIT  = 4'd13,
        MS_COMP_HBM_CMD  = 4'd14,
        MS_COMP_DEC_WAIT = 4'd15;

    // Secondary MSHR sub-flag for HBM direct / fill / 1w / legacy / GPU write
    localparam [2:0]
        MK_NONE          = 3'd0,
        MK_Q4_MISS       = 3'd1,
        MK_Q4_COMP_RD    = 3'd2,
        MK_1W_HIT_OR_MIS = 3'd3,
        MK_GPU_COMP_RD   = 3'd4,
        MK_GPU_COMP_WR   = 3'd5,
        MK_HBM_FILL_WB   = 3'd6,
        MK_DIRECT_HBM    = 3'd7;

    // -------------------------------------------------------------------------
    // Fine-Grained Native ASAP7 ICG Clock-Gating Domains (Registered ENA!)
    // -------------------------------------------------------------------------
    reg icg_mshr_en_q;
    reg icg_vbq_en_q;
    reg icg_q4_en_q;

    wire clk_mshr;
    wire clk_vbq;
    wire clk_q4;

    dramcache_rev2_icg u_icg_mshr (.clk(clk), .en(icg_mshr_en_q), .gclk(clk_mshr));
    dramcache_rev2_icg u_icg_vbq  (.clk(clk), .en(icg_vbq_en_q),  .gclk(clk_vbq));
    dramcache_rev2_icg u_icg_q4   (.clk(clk), .en(icg_q4_en_q),   .gclk(clk_q4));

    assign stat_icg_mshr_en = icg_mshr_en_q;
    assign stat_icg_vbq_en  = icg_vbq_en_q;
    assign stat_icg_q4_en   = icg_q4_en_q;

    // -------------------------------------------------------------------------
    // 1. Region Map Table (RMT) & 18-Chunk Mode Table (64MB Chunks 0..17)
    // -------------------------------------------------------------------------
    reg [20:0] rmt_base   [0:7];
    reg [20:0] rmt_mask   [0:7];
    reg [1:0]  rmt_mode   [0:7];
    reg        rmt_tier_b [0:7];
    reg        rmt_valid  [0:7];

    reg [1:0]  chunk_mode [0:17];
    reg [17:0] chunk_pin_mask;

    genvar gi;
    generate
        for (gi = 0; gi < 18; gi = gi + 1) begin : g_cmode
            assign stat_chunk_modes[gi*2 +: 2] = chunk_mode[gi];
        end
    endgenerate

    // Combinational request mode decode
    wire [4:0] eff_chunk_id = (host_req_chunk_id < 5'd18) ? host_req_chunk_id : 5'd2;
    // Balanced 3-level binary priority encoder (8b -> 3b, lowest-index wins; 0 behavior change!)
    function [2:0] prio8_idx;
        input [7:0] v;
        reg [3:0] v1, b0;
        reg [1:0] v2;
        reg [3:0] i2;
        integer pi;
        begin
            for (pi = 0; pi < 4; pi = pi + 1) begin
                v1[pi] = v[2*pi] | v[2*pi+1];
                b0[pi] = ~v[2*pi];
            end
            for (pi = 0; pi < 2; pi = pi + 1) begin
                v2[pi] = v1[2*pi] | v1[2*pi+1];
                i2[2*pi +: 2] = v1[2*pi] ? {1'b0, b0[2*pi]} : {1'b1, b0[2*pi+1]};
            end
            prio8_idx = v2[0] ? {1'b0, i2[1:0]} : (v2[1] ? {1'b1, i2[3:2]} : 3'd0);
        end
    endfunction

    wire [7:0] rmt_hit_vec;
    genvar gri;
    generate
        for (gri = 0; gri < 8; gri = gri + 1) begin : g_rmt
            assign rmt_hit_vec[gri] = rmt_valid[gri] && ((host_req_blk_addr & rmt_mask[gri]) == (rmt_base[gri] & rmt_mask[gri]));
        end
    endgenerate
    wire       rmt_any_hit    = |rmt_hit_vec;
    wire [2:0] rmt_hit_idx    = prio8_idx(rmt_hit_vec);
    wire [1:0] rmt_hit_mode   = rmt_any_hit ? rmt_mode[rmt_hit_idx]   : DC_GPU_512B;
    wire       rmt_hit_tier_b = rmt_any_hit ? rmt_tier_b[rmt_hit_idx] : 1'b1;

    wire [1:0] cpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :
                              host_req_user_ovr      ? host_req_user_mode :
                              chunk_mode[eff_chunk_id];

    wire [1:0] gpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :
                              host_req_user_ovr      ? host_req_user_mode :
                              (stat_gpu_active_pt    ? DC_RAW_PT : DC_GPU_512B);

    wire [1:0] leg_req_mode = cfg_passthrough_all    ? DC_RAW_PT :
                              host_req_user_ovr      ? host_req_user_mode :
                              rmt_hit_mode;

    wire [1:0] req_eff_mode = !cfg_dramcache_en      ? leg_req_mode :
                              cfg_gpu_flat_mode      ? gpu_req_mode :
                                                       cpu_req_mode;

    wire       req_is_pt    = (req_eff_mode == DC_RAW_PT) ||
                              (!cfg_dramcache_en && (req_eff_mode == 2'b00));
    wire       req_is_1w    = cfg_dramcache_en && !cfg_gpu_flat_mode && (req_eff_mode == DC_1W_64B);
    wire       req_is_q4    = cfg_dramcache_en && !cfg_gpu_flat_mode && (req_eff_mode == DC_Q4_512B);
    wire       req_is_gpu512= (cfg_dramcache_en && cfg_gpu_flat_mode && (req_eff_mode == DC_GPU_512B)) ||
                              (!cfg_dramcache_en && (req_eff_mode == 2'b01 || req_eff_mode == 2'b10));

    // -------------------------------------------------------------------------
    // 2. 64-Entry On-Controller DBC Tag Array (16 sets x 4-way PLRU)
    //    Backs 2x sram_dbc_16kb_6t (32KB/PC, 512b-wide: dbc0=even, dbc1=odd)
    // -------------------------------------------------------------------------
    reg [63:0] dbc_v;
    reg [63:0] dbc_d;
    reg [21:0] dbc_tag [0:63];  // {chunk_id[4:0], blk_addr[20:4]}
    reg [2:0]  dbc_plru [0:15];

    wire [3:0]  fe_dbc_set = host_req_blk_addr[3:0];
    wire [21:0] fe_dbc_tag = {eff_chunk_id, host_req_blk_addr[20:4]};

    wire [5:0]  fe_dbc_e0  = {fe_dbc_set, 2'd0};
    wire [5:0]  fe_dbc_e1  = {fe_dbc_set, 2'd1};
    wire [5:0]  fe_dbc_e2  = {fe_dbc_set, 2'd2};
    wire [5:0]  fe_dbc_e3  = {fe_dbc_set, 2'd3};

    wire fe_dbc_h0 = dbc_v[fe_dbc_e0] && (dbc_tag[fe_dbc_e0] == fe_dbc_tag);
    wire fe_dbc_h1 = dbc_v[fe_dbc_e1] && (dbc_tag[fe_dbc_e1] == fe_dbc_tag);
    wire fe_dbc_h2 = dbc_v[fe_dbc_e2] && (dbc_tag[fe_dbc_e2] == fe_dbc_tag);
    wire fe_dbc_h3 = dbc_v[fe_dbc_e3] && (dbc_tag[fe_dbc_e3] == fe_dbc_tag);
    wire fe_dbc_hit = fe_dbc_h0 || fe_dbc_h1 || fe_dbc_h2 || fe_dbc_h3;
    wire [1:0] fe_dbc_hit_way = fe_dbc_h0 ? 2'd0 : fe_dbc_h1 ? 2'd1 : fe_dbc_h2 ? 2'd2 : 2'd3;

    function [1:0] plru_victim;
        input [2:0] p;
        begin
            if (!p[2]) plru_victim = p[1] ? 2'd1 : 2'd0;
            else       plru_victim = p[0] ? 2'd3 : 2'd2;
        end
    endfunction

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

    // -------------------------------------------------------------------------
    // 3. 16KB/PC MTC 4-Way PLRU & Shadow Tag Match Helpers
    // -------------------------------------------------------------------------
    reg [2:0] mtc_plru [0:127];

    // -------------------------------------------------------------------------
    // 4. Non-Blocking MSHR Table (N_MSHR=32, FF-optimized & gated by clk_mshr!)
    // -------------------------------------------------------------------------
    reg [N_MSHR-1:0] m_valid;
    reg [3:0]        m_state     [0:N_MSHR-1];
    reg [2:0]        m_kind      [0:N_MSHR-1];
    reg [5:0]        m_req_id    [0:N_MSHR-1];
    reg              m_wr        [0:N_MSHR-1];
    reg [1:0]        m_mode      [0:N_MSHR-1];
    reg [4:0]        m_chunk     [0:N_MSHR-1];
    reg [20:0]       m_blk       [0:N_MSHR-1];
    reg [7:0]        m_ext_tag   [0:N_MSHR-1];  // Low 8b used for MTC tag & bk_cmd_addr
    reg [2:0]        m_subline   [0:N_MSHR-1];
    reg              m_mtc_hit   [0:N_MSHR-1];
    reg              m_page_res  [0:N_MSHR-1];
    reg              m_hash_hit  [0:N_MSHR-1];
    reg [5:0]        m_hash_way  [0:N_MSHR-1];
    reg [4:0]        m_sub_b     [0:N_MSHR-1];
    reg [13:0]       m_slab      [0:N_MSHR-1];
    reg [10:0]       m_off       [0:N_MSHR-1];
    reg [4:0]        m_beat_cnt  [0:N_MSHR-1];
    reg [5:0]        m_dbc_entry [0:N_MSHR-1];  // Allocated DBC entry for fill
    reg [5:0]        m_hbm_b_acc [0:N_MSHR-1];
    reg [4:0]        m_bk_r_acc  [0:N_MSHR-1];
    reg [4:0]        m_bk_w_acc  [0:N_MSHR-1];
    reg              m_mbpf_byp  [0:N_MSHR-1];
    reg              m_inplace   [0:N_MSHR-1];
    reg              m_bypass    [0:N_MSHR-1];
    reg [4:0]        m_resp_b    [0:N_MSHR-1];
    reg              m_tier_b    [0:N_MSHR-1];
    reg [2:0]        m_sec_b     [0:N_MSHR-1];  // BUG-R2-14b: GPU 32B sector PT count (1..4)

    // MSHR occupancy, free allocator, and CAM match
    reg [5:0]           mshr_occ_c;
    // Balanced 5-level binary priority encoder (lowest-index wins; 100% equivalent to 31..0 loop!)
    function [4:0] prio32_idx;
        input [31:0] v;
        reg [15:0] v1, b0;
        reg [7:0]  v2;
        reg [15:0] i2;
        reg [3:0]  v3;
        reg [11:0] i3;
        reg [1:0]  v4;
        reg [7:0]  i4;
        integer pi;
        begin
            for (pi = 0; pi < 16; pi = pi + 1) begin
                v1[pi] = v[2*pi] | v[2*pi+1];
                b0[pi] = ~v[2*pi];
            end
            for (pi = 0; pi < 8; pi = pi + 1) begin
                v2[pi] = v1[2*pi] | v1[2*pi+1];
                i2[2*pi +: 2] = v1[2*pi] ? {1'b0, b0[2*pi]} : {1'b1, b0[2*pi+1]};
            end
            for (pi = 0; pi < 4; pi = pi + 1) begin
                v3[pi] = v2[2*pi] | v2[2*pi+1];
                i3[3*pi +: 3] = v2[2*pi] ? {1'b0, i2[4*pi +: 2]} : {1'b1, i2[4*pi+2 +: 2]};
            end
            for (pi = 0; pi < 2; pi = pi + 1) begin
                v4[pi] = v3[2*pi] | v3[2*pi+1];
                i4[4*pi +: 4] = v3[2*pi] ? {1'b0, i3[6*pi +: 3]} : {1'b1, i3[6*pi+3 +: 3]};
            end
            prio32_idx = v4[0] ? {1'b0, i4[3:0]} : (v4[1] ? {1'b1, i4[7:4]} : 5'd0);
        end
    endfunction

    // Balanced 4-level binary priority encoder (16b -> 4b, lowest-index wins; 0 behavior change!)
    function [3:0] prio16_idx;
        input [15:0] v;
        reg [7:0]  v1, b0;
        reg [3:0]  v2;
        reg [7:0]  i2;
        reg [1:0]  v3;
        reg [5:0]  i3;
        integer pi;
        begin
            for (pi = 0; pi < 8; pi = pi + 1) begin
                v1[pi] = v[2*pi] | v[2*pi+1];
                b0[pi] = ~v[2*pi];
            end
            for (pi = 0; pi < 4; pi = pi + 1) begin
                v2[pi] = v1[2*pi] | v1[2*pi+1];
                i2[2*pi +: 2] = v1[2*pi] ? {1'b0, b0[2*pi]} : {1'b1, b0[2*pi+1]};
            end
            for (pi = 0; pi < 2; pi = pi + 1) begin
                v3[pi] = v2[2*pi] | v2[2*pi+1];
                i3[3*pi +: 3] = v2[2*pi] ? {1'b0, i2[4*pi +: 2]} : {1'b1, i2[4*pi+2 +: 2]};
            end
            prio16_idx = v3[0] ? {1'b0, i3[2:0]} : (v3[1] ? {1'b1, i3[5:3]} : 4'd0);
        end
    endfunction

    // Balanced 5-level popcount for 32-bit m_valid (100% equivalent to 32-step loop!)
    function [5:0] popcnt32;
        input [31:0] v;
        reg [1:0] s1 [0:15];
        reg [2:0] s2 [0:7];
        reg [3:0] s3 [0:3];
        reg [4:0] s4 [0:1];
        integer pi;
        begin
            for (pi = 0; pi < 16; pi = pi + 1) s1[pi] = {1'b0, v[2*pi]} + {1'b0, v[2*pi+1]};
            for (pi = 0; pi < 8;  pi = pi + 1) s2[pi] = {1'b0, s1[2*pi]} + {1'b0, s1[2*pi+1]};
            for (pi = 0; pi < 4;  pi = pi + 1) s3[pi] = {1'b0, s2[2*pi]} + {1'b0, s2[2*pi+1]};
            for (pi = 0; pi < 2;  pi = pi + 1) s4[pi] = {1'b0, s3[2*pi]} + {1'b0, s3[2*pi+1]};
            popcnt32 = {1'b0, s4[0]} + {1'b0, s4[1]};
        end
    endfunction

    wire [31:0] mshr_free_vec = ~m_valid;
    wire [31:0] mshr_cam_vec;
    wire [31:0] mshr_wrhaz_vec;
    genvar gmi;
    generate
        for (gmi = 0; gmi < N_MSHR; gmi = gmi + 1) begin : g_mshr_cam
            assign mshr_cam_vec[gmi]   = m_valid[gmi] && (m_chunk[gmi] == eff_chunk_id) && (m_blk[gmi] == host_req_blk_addr);
            assign mshr_wrhaz_vec[gmi] = mshr_cam_vec[gmi] && (m_wr[gmi] || host_req_wr || (m_mode[gmi] != req_eff_mode));
        end
    endgenerate
    wire                 mshr_has_free   = |mshr_free_vec;
    wire [LOG2_MSHR-1:0] mshr_free_idx   = prio32_idx(mshr_free_vec);
    wire                 mshr_cam_hit    = |mshr_cam_vec;
    wire [LOG2_MSHR-1:0] mshr_cam_idx    = prio32_idx(mshr_cam_vec);
    wire                 mshr_cam_wr_haz = |mshr_wrhaz_vec;
    always @(*) mshr_occ_c = popcnt32(m_valid);
    assign stat_mshr_occ = mshr_occ_c;

    // -------------------------------------------------------------------------
    // 5. Secondary-Miss Coalesced Waiter Table (4 Entries)
    //    Allows secondary reads to an in-flight 512B MSHR to register without
    //    stalling host_req_ready or issuing duplicate HBM/backing fetches!
    // -------------------------------------------------------------------------
    reg [3:0]           coal_valid;
    reg [LOG2_MSHR-1:0] coal_mshr    [0:3];
    reg [5:0]           coal_req_id  [0:3];
    reg [2:0]           coal_subline [0:3];
    reg [1:0]           coal_mode    [0:3];
    reg [5:0]           coal_dbc_ent [0:3];
    reg [3:0]           coal_ready;  // Set when primary MSHR finishes DBC/HBM fill

    reg        coal_has_free;
    reg [1:0]  coal_free_idx;
    reg        coal_has_rdy;
    reg [1:0]  coal_rdy_idx;
    integer ci;
    always @(*) begin
        coal_has_free = 1'b0; coal_free_idx = 2'd0;
        coal_has_rdy  = 1'b0; coal_rdy_idx  = 2'd0;
        for (ci = 3; ci >= 0; ci = ci - 1) begin
            if (!coal_valid[ci]) begin coal_has_free = 1'b1; coal_free_idx = ci[1:0]; end
            if (coal_valid[ci] && coal_ready[ci]) begin coal_has_rdy = 1'b1; coal_rdy_idx = ci[1:0]; end
        end
    end

    // -------------------------------------------------------------------------
    // 6. Fast Hit-Under-Miss (HUM) Direct-HBM Queue (4 entries, IDs 6'd32..35)
    //    Serves WAY_UNCOMP, 1w_64B, and GPU/Raw PT hits with Priority 1 on HBM,
    //    completely bypassing slow DDR5/CXL & Codec MSHRs!
    // -------------------------------------------------------------------------
    reg [3:0]  hum_valid;
    reg [3:0]  hum_1w_miss;
    reg [1:0]  hum_state   [0:3]; // 0=cmd_pending, 1=stream_data, 2=done_resp
    reg [5:0]  hum_req_id  [0:3];
    reg        hum_wr      [0:3];
    reg [1:0]  hum_mode    [0:3];
    reg [24:0] hum_hbm_addr[0:3];
    reg [7:0]  hum_bursts  [0:3];
    reg [7:0]  hum_rem     [0:3];
    reg        hum_is_pt   [0:3];
    reg        hum_is_1w   [0:3];
    reg        hum_mtc_hit [0:3];
    reg [4:0]  hum_chunk   [0:3];
    reg [20:0] hum_blk     [0:3];
    reg [7:0]  hum_ext_tag [0:3];
    reg [2:0]  hum_subline [0:3];

    reg       hum_has_free;
    reg [1:0] hum_free_idx;
    integer hi_idx;
    always @(*) begin
        hum_has_free = 1'b0; hum_free_idx = 2'd0;
        for (hi_idx = 3; hi_idx >= 0; hi_idx = hi_idx - 1) begin
            if (!hum_valid[hi_idx]) begin hum_has_free = 1'b1; hum_free_idx = hi_idx[1:0]; end
        end
    end

    // -------------------------------------------------------------------------
    // 7. Background N_VBQ=4 Victim-Compress & Dirty-DBC-WB Queue (gated clk_vbq)
    // -------------------------------------------------------------------------
    reg [N_VBQ-1:0] vbq_valid;
    reg [1:0]       vbq_kind     [0:N_VBQ-1]; // 0=dirty_dbc_hbm_wb, 1=lazy_comp, 2=incomp_bk_evict
    reg [13:0]      vbq_slab     [0:N_VBQ-1];
    reg [10:0]      vbq_off      [0:N_VBQ-1];
    reg [5:0]       vbq_dbc_ent  [0:N_VBQ-1];
    reg [4:0]       vbq_chunk    [0:N_VBQ-1];
    reg [20:0]      vbq_blk      [0:N_VBQ-1];
    reg [14:0]      vbq_vic_tag  [0:N_VBQ-1];
    reg [7:0]       vbq_dmask    [0:N_VBQ-1];
    reg [24:0]      vbq_hbm_addr [0:N_VBQ-1];
    reg [3:0]       vbq_state;    // Background VBQ worker FSM
    reg [1:0]       vbq_cur;
    reg [4:0]       vbq_beat;
    reg [7:0]       vbq_comp_b;
    reg             vbq_comp_byp;

    reg [2:0] vbq_occ_c;
    reg       vbq_has_free;
    reg [1:0] vbq_free_idx;
    reg       vbq_has_work;
    reg [1:0] vbq_work_idx;
    reg       vbq_cam_hit;
    integer vi;
    always @(*) begin
        vbq_occ_c    = 3'd0;
        vbq_has_free = 1'b0; vbq_free_idx = 2'd0;
        vbq_has_work = 1'b0; vbq_work_idx = 2'd0;
        vbq_cam_hit  = 1'b0;
        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin
            if (vbq_valid[vi]) begin
                vbq_occ_c    = vbq_occ_c + 3'd1;
                vbq_has_work = 1'b1;
                vbq_work_idx = vi[1:0];
                if ((vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == host_req_blk_addr))
                    vbq_cam_hit = 1'b1;
            end else begin
                vbq_has_free = 1'b1;
                vbq_free_idx = vi[1:0];
            end
        end
        // DATA-R2-03: Prioritize dirty-DBC WB (vbq_kind==0) ahead of lazy-comp/incomp!
        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin
            if (vbq_valid[vi] && (vbq_kind[vi] == 2'd0)) begin
                vbq_work_idx = vi[1:0];
            end
        end
    end
    assign stat_vbq_occ = vbq_occ_c;

    // Foreground BeatBuf slot pool (4 slots: buf_sram[64..127], 16 beats each)
    reg [3:0] fg_slot_busy;
    reg       fg_slot_avail;
    reg [1:0] fg_slot_idx;
    integer fi;
    always @(*) begin
        fg_slot_avail = 1'b0; fg_slot_idx = 2'd0;
        for (fi = 3; fi >= 0; fi = fi - 1) begin
            if (!fg_slot_busy[fi]) begin fg_slot_avail = 1'b1; fg_slot_idx = fi[1:0]; end
        end
    end

    // -------------------------------------------------------------------------
    // 8. K=16 Hardware zsmalloc Allocator (512B-Only — 4KB tables DROPPED!)
    //    Gated by clk_q4!
    // -------------------------------------------------------------------------
    reg [13:0] next_free_slab_id;
    reg [10:0] last_alloc_off;
    reg [15:0] z512_slab_valid;
    reg [15:0] z512_free_valid;
    reg [13:0] z512_act_slab  [0:15];
    reg [11:0] z512_act_off   [0:15];
    reg [13:0] z512_free_slab [0:15];
    reg [10:0] z512_free_off  [0:15];

    assign stat_active_slab   = next_free_slab_id;
    assign stat_active_offset = last_alloc_off;

    // Legacy 512B BTT cache (16 entries for Z3 & GPU 512B inplace/LIFO reuse!)
    reg [15:0] btt512_v;
    reg [20:0] btt512_blk  [0:15];
    reg [13:0] btt512_slab [0:15];
    reg [10:0] btt512_off  [0:15];
    reg [4:0]  btt512_b    [0:15];

    // -------------------------------------------------------------------------
    // 9. Unified Adaptive Roofline Engine (CPU 3-Wall + GPU Idle-Tag 3-Wall)
    //    Pipelined 3-stage (ZERO timing bottleneck!), gated by clk_q4!
    // -------------------------------------------------------------------------
    // CPU 3-Wall Leader Accumulators (chunk 0 = 1w_64B, chunk 1 = Q4_512B)
    reg [5:0]  ldr_cnt         [0:1];
    reg [19:0] ldr_lat_sum     [0:1];
    reg [19:0] ldr_hbm_bytes   [0:1];
    reg [19:0] ldr_bk_rd_bytes [0:1];
    reg [19:0] ldr_bk_wr_bytes [0:1];

    wire [5:0] eff_rf_win      = (cfg_roofline_win == 6'd0)  ? 6'd48  : cfg_roofline_win;
    wire [7:0] eff_hbm_inv     = (cfg_hbm_bw_inv_q8 == 8'd0) ? 8'd26  : cfg_hbm_bw_inv_q8;
    wire [9:0] eff_bk_inv      = (cfg_bk_bw_inv_q8 == 10'd0) ? 10'd64 : cfg_bk_bw_inv_q8;
    wire [7:0] eff_psel_hyst   = (cfg_psel_hyst == 8'd0)     ? 8'd32  : cfg_psel_hyst;
    wire [8:0] psel_hi_thr     = 9'd256 + {1'b0, eff_psel_hyst};
    wire [8:0] psel_lo_thr     = 9'd256 - {1'b0, eff_psel_hyst};
    wire [2:0] eff_rf_db_shift = (cfg_rf_db_shift == 3'd0)   ? 3'd5   : cfg_rf_db_shift;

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
            default: inv_mlp_q8 = 8'd8;
        endcase
    end

    // Pipelined 3-stage CPU Roofline Evaluator (Stage 1: multiply, Stage 2: 3-way max, Stage 3: PSEL)
    reg [1:0]  rf_stage;
    reg [29:0] rf_lat0_q, rf_hbm0_q, rf_bk0_q;
    reg [29:0] rf_lat1_q, rf_hbm1_q, rf_bk1_q;
    reg [29:0] rf_cost0_q, rf_cost1_q;

    wire [19:0] bk_max_0 = (ldr_bk_rd_bytes[0] >= ldr_bk_wr_bytes[0]) ? ldr_bk_rd_bytes[0] : ldr_bk_wr_bytes[0];
    wire [19:0] bk_max_1 = (ldr_bk_rd_bytes[1] >= ldr_bk_wr_bytes[1]) ? ldr_bk_rd_bytes[1] : ldr_bk_wr_bytes[1];

    wire [29:0] max_c0_s2 = (rf_lat0_q >= rf_hbm0_q) ?
                            ((rf_lat0_q >= rf_bk0_q) ? rf_lat0_q : rf_bk0_q) :
                            ((rf_hbm0_q >= rf_bk0_q) ? rf_hbm0_q : rf_bk0_q);
    wire [29:0] max_c1_s2 = (rf_lat1_q >= rf_hbm1_q) ?
                            ((rf_lat1_q >= rf_bk1_q) ? rf_lat1_q : rf_bk1_q) :
                            ((rf_hbm1_q >= rf_bk1_q) ? rf_hbm1_q : rf_bk1_q);

    // CSR-programmable deadband (default >>5 = 3.125%) & PSEL hysteresis (default [224, 288])!
    wire        rf_q4_wins = (rf_cost0_q > rf_cost1_q);
    wire [29:0] rf_diff    = rf_q4_wins ? (rf_cost0_q - rf_cost1_q) : (rf_cost1_q - rf_cost0_q);
    wire [29:0] rf_maxc    = rf_q4_wins ? rf_cost0_q : rf_cost1_q;
    wire        rf_over_db = (rf_maxc > 30'd0) && (rf_diff > (rf_maxc >> eff_rf_db_shift));
    wire [4:0]  rf_step    = (rf_diff >= (rf_maxc >> 1)) ? 5'd16 :
                             (rf_diff >= (rf_maxc >> 2)) ? 5'd8  :
                             (rf_diff >= (rf_maxc >> 3)) ? 5'd4  :
                             (rf_diff >= (rf_maxc >> 4)) ? 5'd2  : 5'd1;

    // GPU Idle-Tag 3-Wall Roofline State (Spec Sec 4.2, BUG-R2-06 exact 18b shift-add!)
    wire [9:0]  eff_gpu_win    = (cfg_gpu_win == 10'd0)          ? 10'd384 : cfg_gpu_win;
    wire [6:0]  eff_gpu_warmup = (cfg_gpu_warmup_fills == 7'd0)  ? 7'd64   : cfg_gpu_warmup_fills;
    reg  [6:0]  gpu_warmup_cnt;
    reg  [9:0]  gpu_win_cnt;
    reg  [9:0]  gpu_wr_win;      // BUG-R2-19: write count in current GPU Idle-Tag window
    reg  [17:0] gpu_lat_comp_win;
    reg  [17:0] gpu_hbm_comp_win;
    reg  [17:0] gpu_codec_win;
    reg  [17:0] gpu_pt_cost_win;
    reg  [1:0]  gpu_win_streak;
    reg  [1:0]  gpu_demote_cnt;
    reg  [15:0] gpu_cooldown_cnt;

    // -------------------------------------------------------------------------
    // 10. Inner Loop K=4 MBPF Aging & Staggered 64MB Chunk Dirty-Drain State
    // -------------------------------------------------------------------------
    wire [16:0] eff_mbpf_age = (cfg_mbpf_age_thresh == 17'd0) ? 17'd8191 : cfg_mbpf_age_thresh;
    reg  [16:0] mbpf_age_cnt;
    reg         mbpf_age_pending;
    reg  [10:0] mbpf_age_idx;
    reg         mbpf_age_active;

    reg         drain_active;
    reg  [4:0]  drain_chunk_id;
    reg  [7:0]  drain_walk_idx;
    reg  [15:0] dwell_acc_cnt;
    reg  [3:0]  drain_st;
    reg  [255:0] drain_tag_buf;
    reg  [4:0]  drain_beat;
    reg  [4:0]  drain_sub_b;
    reg  [1:0]  drain_rd_pipe;
    wire [15:0] eff_dwell_thresh = (cfg_dwell_thresh == 16'd0)   ? 16'd32768 : cfg_dwell_thresh;
    wire [7:0]  eff_drain_max    = (cfg_drain_walk_max == 8'd0)  ? 8'd4      : cfg_drain_walk_max;

    wire [15:0] drain_cand_vec;
    genvar gdi;
    generate
        for (gdi = 0; gdi < 16; gdi = gdi + 1) begin : g_drain
            assign drain_cand_vec[gdi] = !chunk_pin_mask[gdi+2] &&
                                         ((chunk_mode[gdi+2] == DC_1W_64B) || (chunk_mode[gdi+2] == DC_Q4_512B)) &&
                                         (chunk_mode[gdi+2] != stat_target_mode);
        end
    endgenerate
    wire       drain_cand_found = |drain_cand_vec;
    wire [4:0] drain_cand_ch    = drain_cand_found ? ({1'b0, prio16_idx(drain_cand_vec)} + 5'd2) : 5'd2;

    // -------------------------------------------------------------------------
    // 11. Registered 256-Bit Boundary Buffers & Codec/DBC Serialization State
    //     (Guarantees ZERO combinational port-to-port feedthroughs!)
    // -------------------------------------------------------------------------
    // Registered 1-entry Codec Output Skid Buffer (breaks codec_out_data comb path!)
    reg         c_skid_v;
    reg [255:0] c_skid_d;
    reg         c_skid_done;
    reg         c_skid_byp;
    reg [7:0]   c_skid_outb;

    // 2-Beat Registered Host Read Serializer (for 1-cycle 2-bank DBC hits & ZERO hits!)
    reg         hrd_ser_v;       // Beat 1 buffered and waiting to emit on host_rdata
    reg [255:0] hrd_ser_d1;
    reg [5:0]   hrd_ser_id;
    reg         hrd_ser_wr;
    reg         hrd_ser_dbc_hit;
    reg         hrd_ser_zero_hit;
    reg         hrd_ser_coal;
    reg [1:0]   hrd_ser_mode;
    reg         hrd_ser_resp_pend;

    // -------------------------------------------------------------------------
    // Centralized 7-Slot Arbitrated Completion Response Queue (BUG-R2-05!)
    //   Slot 0: Engine B (HRD_SER: DBC rd hit / WAY_ZERO / Coalesced)
    //   Slot 1: Engine D (WCOL: DBC wr hit / HUM PT+1w wr)
    //   Slot 2: Engine J (HBM_RD: HUM PT+1w rd hit / MK_DIRECT_HBM rd hit)
    //   Slot 3: Engine K (BK_RD: MS_BK_BYP_WAIT rd / MS_BK_PROM_WAIT CWF)
    //   Slot 4: Engine L (CODEC_RD: WAY_COMP / GPU 512B CWF decode)
    //   Slot 5: Engine M (HBM_WR: GPU 512B wr / BUG-R2-07 MK_DIRECT_HBM wr)
    //   Slot 6: Engine M (BK_WR: BUG-R2-08 MS_BK_BYP_CMD wr)
    // -------------------------------------------------------------------------
    reg [6:0]   rp_v;
    reg [32:0]  rp_pkt [0:6];
    reg         rp_has_any;
    reg [2:0]   rp_pop_i;
    integer     rpi;
    always @(*) begin
        rp_has_any = 1'b0;
        rp_pop_i   = 3'd0;
        for (rpi = 6; rpi >= 0; rpi = rpi - 1) begin
            if (rp_v[rpi]) begin
                rp_has_any = 1'b1;
                rp_pop_i   = rpi[2:0];
            end
        end
    end

    function [32:0] pack_resp;
        input [5:0] f_id;
        input       f_wr;
        input [1:0] f_mode;
        input       f_pt;
        input       f_tb;
        input       f_mtc;
        input       f_byp;
        input       f_inp;
        input [7:0] f_b;
        input       f_dc;
        input [2:0] f_ht;
        input       f_dbc;
        input       f_bkb;
        input       f_zero;
        input       f_lazy;
        input       f_inc;
        input       f_cwf;
        input       f_coal;
        begin
            pack_resp = {f_id, f_wr, f_mode, f_pt, f_tb, f_mtc, f_byp, f_inp, f_b,
                         f_dc, f_ht, f_dbc, f_bkb, f_zero, f_lazy, f_inc, f_cwf, f_coal};
        end
    endfunction

    // 2-Cycle Sync-SRAM Read Pipeline Latch (1: SRAM clocks ce, 2: DUT samples rdata!)
    reg [1:0]   dbc_rd_pend;
    reg [5:0]   dbc_rd_id;
    reg [1:0]   dbc_rd_mode;
    reg         dbc_rd_coal;
    reg         dbc_rd_gpu4;     // GPU 128B (4-beat) read requires 2nd parallel read
    reg [5:0]   dbc_rd_entry;
    reg [2:0]   dbc_rd_subl;

    // Frontend Write-Beat Collector (ingests 2 beats = 64B, or up to 16 beats for PT/512B WR)
    reg         wcol_active;
    reg [1:0]   wcol_kind;       // 0=dbc_wr_hit(2b), 1=hum_hbm_wr(2..16b), 2=bk_wr(2b), 3=gpu512_wr(16b)
    reg [5:0]   wcol_req_id;
    reg [1:0]   wcol_mode;
    reg [5:0]   wcol_dbc_ent;
    reg [2:0]   wcol_subl;
    reg [7:0]   wcol_rem;
    reg [7:0]   wcol_idx;
    reg [255:0] wcol_b0;         // Even beat latch for 1-cycle parallel dbc0+dbc1 write
    reg [1:0]   wcol_hum_idx;
    reg [LOG2_MSHR-1:0] wcol_mshr_idx;
    reg         wcol_is_pt;
    reg         wcol_is_1w;
    reg         wcol_mtc_hit;
    reg [4:0]   wcol_chunk;
    reg [20:0]  wcol_blk;
    reg [15:0]  wcol_ext_tag;

    // Active Codec Owner (0=idle, 1=MSHR decode, 2=GPU/Legacy 512B encode, 3=VBQ lazy encode, 4=Drain decode)
    reg [2:0]           codec_owner;
    reg [LOG2_MSHR-1:0] codec_mshr_idx;
    reg [1:0]           codec_vbq_idx;
    reg [4:0]           codec_in_cnt;
    reg [4:0]           codec_in_tot;
    reg [4:0]           codec_out_cnt;
    reg [255:0]         dbc_fill_even_q; // Even beat latch for 8-cycle 512b Codec DBC fill!
    reg [255:0]         bk_fill_even_q;  // Separate even beat latch for BK 512b DBC fill (0 clash w/ Codec!)
    reg                 codec_cwf_sent_q;

    // Q4 Write-Miss RFO 64B Overlay FSM (reads real host_wdata from buf_sram -> dbc0/dbc1!)
    reg [2:0]           dbc_ov_st;       // 0=idle, 1=rd0, 2=w0, 3=cap0, 4=rd1, 5=w1, 6=wr_dbc
    reg [LOG2_MSHR-1:0] dbc_ov_mshr;
    reg [5:0]           dbc_ov_ent;
    reg [2:0]           dbc_ov_subl;
    reg [255:0]         dbc_ov_b0;
    // BUG-R2-22: 1-entry pending overlay latch (prevents Block K / Block L1 dbc_ov_mshr overwrite deadlock!)
    reg                 dbc_ov_pend_v;
    reg [LOG2_MSHR-1:0] dbc_ov_pend_mshr;
    reg [5:0]           dbc_ov_pend_ent;
    reg [2:0]           dbc_ov_pend_subl;

    // Sync-SRAM 2-Cycle Read Pipeline State (DATA-R2-01/02: 2=issue_rd, 1=sram_lat, 0=capture_rdata!)
    reg [1:0]           vbq_rd_pipe;
    reg [255:0]         vbq_dbc_odd_q;
    reg [1:0]           zc_rd_pipe;

    // Active HBM/Backing Write Stream Owners (for registered hbm_wdata / bk_wdata)
    reg [1:0]           hbm_wr_owner; // 0=idle, 1=GPU512_cmd_pend, 2=GPU512_data, 3=MK_DIRECT_HBM_wr
    reg [LOG2_MSHR-1:0] hbm_wr_mshr;
    reg [24:0]          hbm_wr_cmd_addr;
    reg [1:0]           hbm_wr_slot;
    reg [7:0]           hbm_wr_rem;
    reg [7:0]           hbm_wr_idx;
    reg                 hbm_wr_from_buf;
    reg [1:0]           hbm_wr_buf_pref; // 2=issue_rd, 1=sram_lat, 0=capture_rdata (DATA-R2-01!)

    reg [1:0]           bk_wr_owner;  // 0=idle, 1=MSHR byp, 2=VBQ evict, 3=Drain WB
    reg [LOG2_MSHR-1:0] bk_wr_mshr;
    reg [1:0]           bk_wr_slot;
    reg [4:0]           bk_wr_rem;
    reg [4:0]           bk_wr_idx;
    reg [1:0]           bk_wr_buf_pref;  // 2=issue_rd, 1=sram_lat, 0=capture_rdata (DATA-R2-02!)

    // Compaction 2-to-1 FSM (K=16 zsmalloc 4B back-ptr interlock)
    reg [2:0]  zc_st;
    reg [4:0]  zc_bursts;
    reg [4:0]  zc_beat;
    reg [13:0] zc_dst_slab_q;
    reg [10:0] zc_dst_off_q;
    reg [31:0] zc_backptr_q;

    // HBM Read Data Demux Helper (uses hbm_rdata_id[5:0]: 0..31=MSHR, 32..35=HUM, 36=VBQ, 37=Drain, 38=Compact)
    wire        hbm_id_is_mshr = (hbm_rdata_id < 6'd32);
    wire        hbm_id_is_hum  = (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);
    wire        hbm_id_is_vbq  = (hbm_rdata_id == 6'd36);
    wire        hbm_id_is_drn  = (hbm_rdata_id == 6'd37);
    wire        hbm_id_is_zc   = (hbm_rdata_id == 6'd38);
    wire [LOG2_MSHR-1:0] hbm_mshr_i = hbm_rdata_id[LOG2_MSHR-1:0];
    wire [1:0]           hbm_hum_i  = hbm_rdata_id[1:0];

    // 16-slot parallel hash-tag match across 256-bit HBM hash beat
    wire [14:0] active_hash15 = ({m_ext_tag[hbm_mshr_i][3:0], m_blk[hbm_mshr_i][20:10]}) ^ {m_chunk[hbm_mshr_i], 10'd0};
    wire [15:0] beat_hash_vec;
    genvar ghbi;
    generate
        for (ghbi = 0; ghbi < 16; ghbi = ghbi + 1) begin : g_bhash
            assign beat_hash_vec[ghbi] = hbm_rdata[ghbi*16 + 15] && (hbm_rdata[ghbi*16 +: 15] == active_hash15);
        end
    endgenerate
    wire       beat_hash_hit  = |beat_hash_vec;
    wire [3:0] beat_hash_slot = prio16_idx(beat_hash_vec);

    // MTC 4-way tag compare helper for active MSHR in MS_MTC_RD_TAG
    reg [1:0]           mtc_tag_mshr_v;
    reg [LOG2_MSHR-1:0] mtc_tag_mshr_i;
    reg [1:0]           mtc_dat_mshr_v;
    reg [LOG2_MSHR-1:0] mtc_dat_mshr_i;
    reg [1:0]           mbpf_rd_pend;
    reg [LOG2_MSHR-1:0] mbpf_rd_mshr;
    wire [14:0] mtc_cmp_tag = {m_ext_tag[mtc_tag_mshr_i][3:0], m_blk[mtc_tag_mshr_i][20:10]};
    wire [17:0] mtw0 = mtc_tag_rdata[17:0];
    wire [17:0] mtw1 = mtc_tag_rdata[35:18];
    wire [17:0] mtw2 = mtc_tag_rdata[53:36];
    wire [17:0] mtw3 = mtc_tag_rdata[71:54];
    wire mth0 = mtw0[17] && (mtw0[14:0] == mtc_cmp_tag);
    wire mth1 = mtw1[17] && (mtw1[14:0] == mtc_cmp_tag);
    wire mth2 = mtw2[17] && (mtw2[14:0] == mtc_cmp_tag);
    wire mth3 = mtw3[17] && (mtw3[14:0] == mtc_cmp_tag);
    wire mtc_any_hit = mth0 || mth1 || mth2 || mth3;
    wire [1:0] mtc_hit_w = mth0 ? 2'd0 : mth1 ? 2'd1 : mth2 ? 2'd2 : 2'd3;

    // 1w_64B+SD Promote -> HBM3E 2-Burst Install Buffer (BUG-R2-02 + DATA-R2-04: BeatBuf[0xE0..0xFF]!)
    reg [2:0]           inst1w_st;   // 0=idle, 1=cmd_wait, 2=send_b0, 3=send_b1, 4=rd_b0_req, 5=rd_b0_lat, 6=rd_b0_cap
    reg [LOG2_MSHR-1:0] inst1w_mshr;
    reg [24:0]          inst1w_addr;
    reg [255:0]         inst1w_b0;
    reg [255:0]         inst1w_b1;

    // BUG-R2-14b: GPU 32B sector PT cost packed in host_req_pt_bursts[7:5] (1..4, 0->4) & comp_b in [4:0] (1..16, 0->6)
    wire [4:0] gpu_req_comp_b = (host_req_pt_bursts[4:0] != 5'd0 && host_req_pt_bursts[4:0] <= 5'd16) ?
                                host_req_pt_bursts[4:0] : 5'd6;
    wire [2:0] gpu_req_sec_b  = (host_req_pt_bursts[7:5] >= 3'd1 && host_req_pt_bursts[7:5] <= 3'd4) ?
                                host_req_pt_bursts[7:5] : 3'd4;

    // BUG-R2-14a: Reserve 1 MSHR credit per active 1w_64B HUM entry (0 DualMode circular deadlock!)
    wire [2:0] hum_1w_cnt = {2'd0, (hum_valid[0] && hum_is_1w[0])} +
                            {2'd0, (hum_valid[1] && hum_is_1w[1])} +
                            {2'd0, (hum_valid[2] && hum_is_1w[2])} +
                            {2'd0, (hum_valid[3] && hum_is_1w[3])};
    wire mshr_has_credit  = (mshr_occ_c + {3'd0, hum_1w_cnt}) < N_MSHR[5:0];

    // DATA-R2-03: Compact parallel-OR DBC hazard mask + 16-bit set-victim precompute (0 behavior change!)
    wire [63:0] dbc_busy_vbq = ((vbq_valid[0] && (vbq_kind[0] == 2'd0)) ? (64'd1 << vbq_dbc_ent[0]) : 64'd0) |
                               ((vbq_valid[1] && (vbq_kind[1] == 2'd0)) ? (64'd1 << vbq_dbc_ent[1]) : 64'd0) |
                               ((vbq_valid[2] && (vbq_kind[2] == 2'd0)) ? (64'd1 << vbq_dbc_ent[2]) : 64'd0) |
                               ((vbq_valid[3] && (vbq_kind[3] == 2'd0)) ? (64'd1 << vbq_dbc_ent[3]) : 64'd0) |
                               ((dbc_ov_st != 3'd0) ? (64'd1 << dbc_ov_ent) : 64'd0) |
                               (dbc_ov_pend_v ? (64'd1 << dbc_ov_pend_ent) : 64'd0);
    // Balanced 5-level binary-OR tree for 64b dbc_busy_mask (0 behavior change!)
    wire [63:0] dbc_m0 [0:31];
    wire [63:0] dbc_m1 [0:15];
    wire [63:0] dbc_m2 [0:7];
    wire [63:0] dbc_m3 [0:3];
    wire [63:0] dbc_m4 [0:1];
    genvar gdbi;
    generate
        for (gdbi = 0; gdbi < N_MSHR; gdbi = gdbi + 1) begin : g_dbcm0
            wire m_dbc_act = m_valid[gdbi] &&
                             ((m_state[gdbi] == MS_BK_PROM_WAIT) ||
                              ((m_state[gdbi] == MS_COMP_DEC_WAIT) && (m_kind[gdbi] != MK_DIRECT_HBM)));
            assign dbc_m0[gdbi] = m_dbc_act ? (64'd1 << m_dbc_entry[gdbi]) : 64'd0;
        end
        for (gdbi = 0; gdbi < 16; gdbi = gdbi + 1) begin : g_dbcm1
            assign dbc_m1[gdbi] = dbc_m0[2*gdbi] | dbc_m0[2*gdbi+1];
        end
        for (gdbi = 0; gdbi < 8; gdbi = gdbi + 1) begin : g_dbcm2
            assign dbc_m2[gdbi] = dbc_m1[2*gdbi] | dbc_m1[2*gdbi+1];
        end
        for (gdbi = 0; gdbi < 4; gdbi = gdbi + 1) begin : g_dbcm3
            assign dbc_m3[gdbi] = dbc_m2[2*gdbi] | dbc_m2[2*gdbi+1];
        end
        for (gdbi = 0; gdbi < 2; gdbi = gdbi + 1) begin : g_dbcm4
            assign dbc_m4[gdbi] = dbc_m3[2*gdbi] | dbc_m3[2*gdbi+1];
        end
    endgenerate
    wire [63:0] dbc_busy_mask = dbc_busy_vbq | dbc_m4[0] | dbc_m4[1];
    wire [1:0]  dbc_set_vic_w     [0:15];
    wire [5:0]  dbc_set_vic_e     [0:15];
    wire [21:0] dbc_set_vic_tag   [0:15];
    wire [15:0] dbc_set_vic_busy;
    wire [15:0] dbc_set_vic_dirty;
    genvar gs;
    generate
        for (gs = 0; gs < 16; gs = gs + 1) begin : g_dbc_vic
            assign dbc_set_vic_w[gs]     = plru_victim(dbc_plru[gs]);
            assign dbc_set_vic_e[gs]     = {gs[3:0], dbc_set_vic_w[gs]};
            assign dbc_set_vic_tag[gs]   = (dbc_set_vic_w[gs] == 2'd0) ? dbc_tag[{gs[3:0], 2'd0}] :
                                           (dbc_set_vic_w[gs] == 2'd1) ? dbc_tag[{gs[3:0], 2'd1}] :
                                           (dbc_set_vic_w[gs] == 2'd2) ? dbc_tag[{gs[3:0], 2'd2}] :
                                                                         dbc_tag[{gs[3:0], 2'd3}];
            assign dbc_set_vic_busy[gs]  = (dbc_set_vic_w[gs] == 2'd0) ? dbc_busy_mask[{gs[3:0], 2'd0}] :
                                           (dbc_set_vic_w[gs] == 2'd1) ? dbc_busy_mask[{gs[3:0], 2'd1}] :
                                           (dbc_set_vic_w[gs] == 2'd2) ? dbc_busy_mask[{gs[3:0], 2'd2}] :
                                                                         dbc_busy_mask[{gs[3:0], 2'd3}];
            assign dbc_set_vic_dirty[gs] = (dbc_set_vic_w[gs] == 2'd0) ? (dbc_v[{gs[3:0], 2'd0}] && dbc_d[{gs[3:0], 2'd0}]) :
                                           (dbc_set_vic_w[gs] == 2'd1) ? (dbc_v[{gs[3:0], 2'd1}] && dbc_d[{gs[3:0], 2'd1}]) :
                                           (dbc_set_vic_w[gs] == 2'd2) ? (dbc_v[{gs[3:0], 2'd2}] && dbc_d[{gs[3:0], 2'd2}]) :
                                                                         (dbc_v[{gs[3:0], 2'd3}] && dbc_d[{gs[3:0], 2'd3}]);
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 12. Ready / Backpressure Equations (Pure Non-Blocking HUM, BUG-R2-01..14 & DATA-R2-01..04 Clean!)
    // -------------------------------------------------------------------------
    // BUG-R2-16: Only mark HBM write-data channel busy for owners that HAVE ALREADY issued hbm_cmd_wr!
    wire hbm_wr_chan_busy_no_m1   = (inst1w_st == 3'd2) || (inst1w_st == 3'd3) ||
                                    (vbq_state == 4'd1) || (vbq_state == 4'd3) ||
                                    (zc_st == 3'd2) || (zc_st == 3'd3) ||
                                    (wcol_active && (wcol_kind == 2'd1) && (hum_state[wcol_hum_idx] == 2'd1));
    wire hbm_wr_chan_busy_no_wcol = (hbm_wr_owner == 2'd2) || (hbm_wr_owner == 2'd3) ||
                                    (inst1w_st == 3'd2) || (inst1w_st == 3'd3) ||
                                    (vbq_state == 4'd1) || (vbq_state == 4'd3) ||
                                    (zc_st == 3'd2) || (zc_st == 3'd3);
    wire hbm_wr_chan_busy         = hbm_wr_chan_busy_no_wcol ||
                                    (wcol_active && (wcol_kind == 2'd1) && (hum_state[wcol_hum_idx] == 2'd1));
    wire bk_wr_chan_busy          = (bk_wr_owner != 2'd0) || (vbq_state == 4'd6) ||
                                    (drain_active && (drain_st == 4'd6));

    wire hum_want_1w_promote = hbm_rdata_valid && hbm_id_is_hum &&
                               hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&
                               (hum_rem[hbm_hum_i] == 8'd1) &&
                               (hum_1w_miss[hbm_hum_i] || !hbm_inline_tag_hit);

    wire bk_is_1w_prom_b = bk_rdata_valid && m_valid[bk_rdata_id] &&
                           (m_state[bk_rdata_id] == MS_BK_BYP_WAIT) &&
                           !m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B);

    // BeatBuf single-port arbitration (DATA-R2-01..04: 0 collisions between writers & 2-cyc readers!)
    wire buf_wr_codec     = c_skid_v && ((codec_owner == 3'd2) || (codec_owner == 3'd3) || (codec_owner == 3'd4));
    wire buf_wr_hbm       = hbm_rdata_valid && ((hbm_id_is_vbq && (vbq_state == 4'd4)) ||
                                                (hbm_id_is_drn && drain_active && (drain_st == 4'd8)) ||
                                                (hbm_id_is_zc  && (zc_st == 3'd1)));
    wire buf_wr_bk1w      = bk_is_1w_prom_b && (m_beat_cnt[bk_rdata_id] == 5'd0) && !bk_rdata_last;
    wire buf_rd_pipe_busy = (hbm_wr_buf_pref == 2'd1) || (bk_wr_buf_pref == 2'd1) ||
                            (vbq_rd_pipe == 2'd1) || (drain_rd_pipe == 2'd1) ||
                            (zc_rd_pipe == 2'd1) || (dbc_ov_st == 3'd2) || (dbc_ov_st == 3'd5) ||
                            (inst1w_st == 3'd5);
    wire buf_rd_avail     = !buf_wr_codec && !buf_wr_hbm && !(wcol_active && (wcol_kind == 2'd2)) &&
                            !buf_wr_bk1w && !buf_rd_pipe_busy;

    wire rd_want_ov     = buf_rd_avail && ((dbc_ov_st == 3'd1) || (dbc_ov_st == 3'd4));
    wire rd_want_inst1w = buf_rd_avail && !rd_want_ov && (inst1w_st == 3'd4);
    wire rd_want_m1     = buf_rd_avail && !rd_want_ov && !rd_want_inst1w &&
                          (((hbm_wr_owner == 2'd2) || (hbm_wr_owner == 2'd3)) && !hbm_cmd_valid && (hbm_wr_buf_pref == 2'd2));
    wire rd_want_m4b    = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 &&
                          ((bk_wr_owner == 2'd1) && !bk_cmd_valid && (bk_wr_buf_pref == 2'd2));
    wire rd_want_vbq    = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 && !rd_want_m4b &&
                          ((((vbq_state == 4'd3) && !hbm_cmd_valid) || ((vbq_state == 4'd6) && !bk_cmd_valid)) && (vbq_rd_pipe == 2'd2));
    wire rd_want_drn    = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 && !rd_want_m4b && !rd_want_vbq &&
                          (drain_active && (drain_st == 4'd6) && !bk_cmd_valid && (drain_rd_pipe == 2'd2));
    wire rd_want_zc     = buf_rd_avail && !rd_want_ov && !rd_want_inst1w && !rd_want_m1 && !rd_want_m4b && !rd_want_vbq && !rd_want_drn &&
                          ((zc_st == 3'd2) && !hbm_cmd_valid && (zc_rd_pipe == 2'd2));

    wire rdata_busy_b        = hrd_ser_v || (dbc_rd_pend == 2'd2);
    wire rdata_busy_l        = c_skid_v && (codec_owner == 3'd1) && (codec_out_cnt[3:1] == m_subline[codec_mshr_idx]);
    wire hum_is_1w_miss_beat = hbm_id_is_hum && hum_valid[hbm_hum_i] && hum_is_1w[hbm_hum_i] &&
                               (hum_1w_miss[hbm_hum_i] || (!hbm_inline_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)));
    wire hbm_is_desc_wait    = hbm_id_is_mshr && m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_TAG_DESC_WAIT);
    wire hbm_is_dir_rd       = hbm_id_is_mshr && m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_COMP_DEC_WAIT) &&
                               (m_kind[hbm_mshr_i] == MK_DIRECT_HBM);
    wire hbm_needs_rdata     = (hbm_id_is_hum && !hum_is_1w_miss_beat) || hbm_is_dir_rd || hbm_is_desc_wait;

    // DATA-R2-05: Split dbc_port_wr_busy_no_vbq so wcol_kind==2'd0 beat-1 never mutual-waits with M2!
    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||
                                   (c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0]) ||
                                   (bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) && m_beat_cnt[bk_rdata_id][0]);
    wire dbc_port_wr_busy        = dbc_port_wr_busy_no_vbq ||
                                   ((vbq_state == 4'd1) && !hbm_cmd_valid && (vbq_rd_pipe == 2'd2));

    wire fe_host_rdata_busy = hrd_ser_v || (dbc_rd_pend != 2'd0) || rdata_busy_l || (host_rdata_valid && !host_rdata_ready);
    // BUG-R2-11 fix: stall WAY_ZERO hit if MS_TAG_DESC_WAIT is active so hrd_ser_id can never collide!
    wire fe_zero_busy       = fe_host_rdata_busy || (hbm_rdata_valid && hbm_is_desc_wait);
    wire fe_dbc_busy        = fe_host_rdata_busy || dbc_port_wr_busy;
    // BUG-R2-20b: Suppress stale PT idle-tag DBC hits on ANY GPU PT->Comp transition (incl. stack-quorum user_ovr)!
    reg        gpu_in_pt_q;
    wire gpu_pt_to_comp_flush = cfg_dramcache_en && cfg_gpu_flat_mode && !req_is_pt && gpu_in_pt_q;
    wire fe_can_dbc_hit     = (req_is_q4 || req_is_gpu512) && fe_dbc_hit && !gpu_pt_to_comp_flush && !mshr_cam_hit && !vbq_cam_hit && !fe_dbc_busy;
    wire fe_can_zero_hit    = (req_is_q4 || req_is_gpu512) && !host_req_wr && host_req_is_zero && !mshr_cam_hit && !fe_zero_busy;
    // BUG-R2-09 fix (parallel-OR tree, 0 behavior change): ONLY coalesce onto primary MSHRs filling DBC w/ >=2 beats left
    wire [31:0] mshr_cam_wfd_vec;
    genvar gwfd;
    generate
        for (gwfd = 0; gwfd < N_MSHR; gwfd = gwfd + 1) begin : g_mshr_wfd
            assign mshr_cam_wfd_vec[gwfd] = mshr_cam_vec[gwfd] && (
                (m_state[gwfd] == MS_BK_PROM_CMD) ||
                ((m_state[gwfd] == MS_BK_PROM_WAIT) && (m_beat_cnt[gwfd] < 5'd14)) ||
                (((m_kind[gwfd] == MK_Q4_COMP_RD) || (m_kind[gwfd] == MK_GPU_COMP_RD)) &&
                 ((m_state[gwfd] == MS_COMP_HBM_CMD) ||
                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) &&
                   ((codec_owner != 3'd1) || (codec_mshr_idx != gwfd[LOG2_MSHR-1:0]) || (codec_out_cnt < 5'd14))))));
        end
    endgenerate
    wire mshr_cam_will_fill_dbc = |mshr_cam_wfd_vec;
    wire fe_can_coalesce    = (req_is_q4 || req_is_gpu512) && !host_req_wr && mshr_cam_hit && !mshr_cam_wr_haz &&
                              mshr_cam_will_fill_dbc && coal_has_free;
    // BUG-R2-14a: Gate 1w HUM & MSHR allocation on mshr_has_credit!
    wire fe_can_hum_direct  = (req_is_pt || (req_is_1w && mshr_has_credit)) && hum_has_free && !mshr_cam_hit && !vbq_cam_hit;
    // BUG-R2-04 + BUG-R2-01 + BUG-R2-14a fix: ONLY Q4/GPU512 allocate MSHRs with reserved 1w credit!
    wire fe_gpu_wr_codec_ok = !(req_is_gpu512 && host_req_wr) ||
                              ((codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && (hbm_wr_owner == 2'd0));
    wire fe_can_alloc_mshr  = (req_is_q4 || req_is_gpu512) && fe_gpu_wr_codec_ok &&
                              mshr_has_free && mshr_has_credit && icg_mshr_en_q && !hum_want_1w_promote && !mshr_cam_hit && !vbq_cam_hit;

    wire fe_stall = wcol_active || compact_interlock_active ||
                    (mshr_cam_hit && !fe_can_coalesce) ||
                    vbq_cam_hit ||
                    ((req_is_q4 || req_is_gpu512) &&
                     ((fe_dbc_hit && !gpu_pt_to_comp_flush && fe_dbc_busy) || (!host_req_wr && host_req_is_zero && fe_zero_busy)));

    assign host_req_ready = rst_n && !fe_stall &&
                            (fe_can_zero_hit || fe_can_dbc_hit || fe_can_coalesce ||
                             fe_can_hum_direct || fe_can_alloc_mshr);

    wire fe_do_alloc_mshr  = host_req_valid && host_req_ready &&
                             !fe_can_zero_hit && !fe_can_dbc_hit && !fe_can_coalesce &&
                             !fe_can_hum_direct && fe_can_alloc_mshr;
    wire fe_taking_codec   = fe_do_alloc_mshr && req_is_gpu512 && host_req_wr;
    wire fe_doing_dbc_rd   = host_req_valid && host_req_ready && !fe_can_zero_hit && fe_can_dbc_hit && !host_req_wr;

    assign host_wdata_ready = rst_n && wcol_active &&
                              ((wcol_kind == 2'd0 && ((wcol_idx == 8'd0) || (!rp_v[1] && !dbc_port_wr_busy_no_vbq))) ||
                               (wcol_kind == 2'd1 && (hum_state[wcol_hum_idx] == 2'd1) && !hbm_cmd_valid && !hbm_wr_chan_busy_no_wcol &&
                                (!hbm_wdata_valid || hbm_wdata_ready) && ((wcol_rem != 8'd1) || !rp_v[1])) ||
                               (wcol_kind == 2'd2 && !buf_wr_codec && !buf_wr_hbm) ||
                               (wcol_kind == 2'd3 && (!codec_in_valid  || codec_in_ready)));

    // BUG-R2-01 + BUG-R2-05 + DATA-R2-02 fix: backpressure cleanly on 1w promote, rp_v[2], host_rdata, or buf_wr_codec!
    assign hbm_rdata_ready = rst_n && !rp_v[2] &&
                             (!buf_wr_hbm || !buf_wr_codec) &&
                             (!hbm_needs_rdata || (!rdata_busy_b && !rdata_busy_l && (!host_rdata_valid || host_rdata_ready))) &&
                             (!hbm_is_desc_wait || (dbc_rd_pend == 2'd0)) &&
                             (!hum_want_1w_promote || (mshr_has_free && icg_mshr_en_q)) &&
                             ((codec_owner == 3'd0) || (!codec_in_valid || codec_in_ready));

    wire bk_prom_odd_clash = bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) &&
                             m_beat_cnt[bk_rdata_id][0] &&
                             ((dbc_ov_st == 3'd6) || (c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0]));
    wire l1_ov_req         = c_skid_v && (codec_owner == 3'd1) && ((codec_out_cnt == 5'd15) || c_skid_done) &&
                             m_wr[codec_mshr_idx];
    wire bk_prom_ov_busy   = bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) &&
                             m_wr[bk_rdata_id] && ((m_beat_cnt[bk_rdata_id] == 5'd15) || bk_rdata_last) &&
                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);

    wire bk_1w_b0_clash = buf_wr_bk1w && (buf_wr_codec || buf_wr_hbm || (wcol_active && (wcol_kind == 2'd2)));
    wire bk_1w_b1_busy  = bk_is_1w_prom_b && ((m_beat_cnt[bk_rdata_id] == 5'd1) || bk_rdata_last) && (inst1w_st != 3'd0);

    assign bk_rdata_ready  = rst_n && !rp_v[3] && !rdata_busy_b && !rdata_busy_l &&
                             !bk_prom_odd_clash && !bk_prom_ov_busy &&
                             !bk_1w_b0_clash && !bk_1w_b1_busy &&
                             !(hbm_rdata_valid && hbm_needs_rdata) &&
                             (!host_rdata_valid || host_rdata_ready);

    // -------------------------------------------------------------------------
    // 13. MSHR Round-Robin / Priority Selectors (Compact & Timing-Clean!)
    // -------------------------------------------------------------------------
    // Pre-declare vbq_do_sethdr + 16-bit set-victim allocatable mask (0 behavior change, ~35k fewer gates!)
    wire vbq_do_sethdr = hbm_rdata_valid && hbm_rdata_ready && hbm_id_is_mshr &&
                         m_valid[hbm_mshr_i] && (m_state[hbm_mshr_i] == MS_SETHDR_WAIT) &&
                         hbm_rdata[31] && vbq_has_free;
    wire [15:0] dbc_set_can_alloc = ~dbc_set_vic_busy & (~dbc_set_vic_dirty | {16{vbq_has_free && !vbq_do_sethdr}});

    // Balanced 5-level priority trees for MSHR selectors (decouples fe_taking_codec via late 2:1 mux; 0 behavior change!)
    wire codec_idle_sel = (codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v;
    wire ov_free_sel    = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v;
    wire [31:0] req_mtc_vec, req_hbm_fast_vec, req_hbm_comp_vec, req_bk_vec, req_mbpf_vec;
    genvar gsi;
    generate
        for (gsi = 0; gsi < N_MSHR; gsi = gsi + 1) begin : g_sel
            wire m_elig = m_valid[gsi] && !(wcol_active && (wcol_kind == 2'd2) && (wcol_mshr_idx == gsi[LOG2_MSHR-1:0]));
            wire m_can_alloc = dbc_set_can_alloc[m_blk[gsi][3:0]];
            assign req_mtc_vec[gsi]      = m_elig && (m_state[gsi] == MS_MTC_RD_TAG);
            assign req_hbm_fast_vec[gsi] = m_elig &&
                                           ((m_state[gsi] == MS_TAG_HASH_CMD) || (m_state[gsi] == MS_TAG_DESC_CMD) ||
                                            (m_state[gsi] == MS_SETHDR_CMD)   ||
                                            ((m_state[gsi] == MS_COMP_HBM_CMD) &&
                                             (m_kind[gsi] == MK_DIRECT_HBM) && (!m_wr[gsi] || !hbm_wr_chan_busy)));
            assign req_hbm_comp_vec[gsi] = m_elig &&
                                           (m_state[gsi] == MS_COMP_HBM_CMD) && (m_kind[gsi] != MK_DIRECT_HBM) &&
                                           codec_idle_sel && (!m_wr[gsi] || ov_free_sel) && m_can_alloc;
            assign req_bk_vec[gsi]       = m_elig &&
                                           (((m_state[gsi] == MS_BK_BYP_CMD) && (!m_wr[gsi] || !bk_wr_chan_busy)) ||
                                            ((m_state[gsi] == MS_BK_PROM_CMD) && m_can_alloc));
            assign req_mbpf_vec[gsi]     = m_elig && (m_state[gsi] == MS_MBPF_RD);
        end
    endgenerate
    // 5-level tournament priority trees carrying {idx[4:0], set[3:0], is_comp/prom, vic_dirty} (0 post-mux delay!)
    wire [31:0] req_hbm_all_vec = req_hbm_fast_vec | req_hbm_comp_vec;
    wire [10:0] hbm_t0 [0:31]; wire [10:0] hbm_t1 [0:15]; wire [10:0] hbm_t2 [0:7];
    wire [10:0] hbm_t3 [0:3];  wire [10:0] hbm_t4 [0:1];
    wire [15:0] hbm_v1; wire [7:0] hbm_v2; wire [3:0] hbm_v3; wire [1:0] hbm_v4;
    wire [10:0] bk_t0  [0:31]; wire [10:0] bk_t1  [0:15]; wire [10:0] bk_t2  [0:7];
    wire [10:0] bk_t3  [0:3];  wire [10:0] bk_t4  [0:1];
    wire [15:0] bk_v1;  wire [7:0] bk_v2;  wire [3:0] bk_v3;  wire [1:0] bk_v4;
    genvar gt;
    generate
        for (gt = 0; gt < 32; gt = gt + 1) begin : g_t0
            wire [3:0] m_s = m_blk[gt][3:0];
            wire       m_vd = dbc_set_vic_dirty[m_s];
            assign hbm_t0[gt] = {gt[4:0], m_s, (m_state[gt] == MS_COMP_HBM_CMD) && (m_kind[gt] != MK_DIRECT_HBM), m_vd};
            assign bk_t0[gt]  = {gt[4:0], m_s, (m_state[gt] == MS_BK_PROM_CMD), m_vd};
        end
        for (gt = 0; gt < 16; gt = gt + 1) begin : g_t1
            assign hbm_v1[gt] = req_hbm_all_vec[2*gt] | req_hbm_all_vec[2*gt+1];
            assign hbm_t1[gt] = req_hbm_all_vec[2*gt] ? hbm_t0[2*gt] : hbm_t0[2*gt+1];
            assign bk_v1[gt]  = req_bk_vec[2*gt]      | req_bk_vec[2*gt+1];
            assign bk_t1[gt]  = req_bk_vec[2*gt]      ? bk_t0[2*gt]  : bk_t0[2*gt+1];
        end
        for (gt = 0; gt < 8; gt = gt + 1) begin : g_t2
            assign hbm_v2[gt] = hbm_v1[2*gt] | hbm_v1[2*gt+1];
            assign hbm_t2[gt] = hbm_v1[2*gt] ? hbm_t1[2*gt] : hbm_t1[2*gt+1];
            assign bk_v2[gt]  = bk_v1[2*gt]  | bk_v1[2*gt+1];
            assign bk_t2[gt]  = bk_v1[2*gt]  ? bk_t1[2*gt]  : bk_t1[2*gt+1];
        end
        for (gt = 0; gt < 4; gt = gt + 1) begin : g_t3
            assign hbm_v3[gt] = hbm_v2[2*gt] | hbm_v2[2*gt+1];
            assign hbm_t3[gt] = hbm_v2[2*gt] ? hbm_t2[2*gt] : hbm_t2[2*gt+1];
            assign bk_v3[gt]  = bk_v2[2*gt]  | bk_v2[2*gt+1];
            assign bk_t3[gt]  = bk_v2[2*gt]  ? bk_t2[2*gt]  : bk_t2[2*gt+1];
        end
        for (gt = 0; gt < 2; gt = gt + 1) begin : g_t4
            assign hbm_v4[gt] = hbm_v3[2*gt] | hbm_v3[2*gt+1];
            assign hbm_t4[gt] = hbm_v3[2*gt] ? hbm_t3[2*gt] : hbm_t3[2*gt+1];
            assign bk_v4[gt]  = bk_v3[2*gt]  | bk_v3[2*gt+1];
            assign bk_t4[gt]  = bk_v3[2*gt]  ? bk_t3[2*gt]  : bk_t3[2*gt+1];
        end
    endgenerate
    wire                 sel_hbm_all_v         = hbm_v4[0] | hbm_v4[1];
    wire [10:0]          sel_hbm_all_pack      = hbm_v4[0] ? hbm_t4[0] : (hbm_v4[1] ? hbm_t4[1] : 11'd0);
    wire [LOG2_MSHR-1:0] sel_hbm_all_i         = sel_hbm_all_pack[10:6];
    wire [3:0]           sel_hbm_all_set       = sel_hbm_all_pack[5:2];
    wire                 sel_hbm_all_is_comp   = sel_hbm_all_pack[1];
    wire                 sel_hbm_all_vic_dirty = sel_hbm_all_pack[0];
    wire                 sel_hbm_fast_v        = |req_hbm_fast_vec;
    wire [LOG2_MSHR-1:0] sel_hbm_fast_i        = prio32_idx(req_hbm_fast_vec);
    wire                 sel_mtc_v             = |req_mtc_vec;
    wire [LOG2_MSHR-1:0] sel_mtc_i             = prio32_idx(req_mtc_vec);
    wire                 sel_hbm_v             = fe_taking_codec ? sel_hbm_fast_v : sel_hbm_all_v;
    wire [LOG2_MSHR-1:0] sel_hbm_i             = fe_taking_codec ? sel_hbm_fast_i : sel_hbm_all_i;
    wire                 sel_bk_v              = bk_v4[0] | bk_v4[1];
    wire [10:0]          sel_bk_pack           = bk_v4[0] ? bk_t4[0] : (bk_v4[1] ? bk_t4[1] : 11'd0);
    wire [LOG2_MSHR-1:0] sel_bk_i              = sel_bk_pack[10:6];
    wire [3:0]           sel_bk_set            = sel_bk_pack[5:2];
    wire                 sel_bk_is_prom        = sel_bk_pack[1];
    wire                 sel_bk_vic_dirty      = sel_bk_pack[0];
    wire                 sel_mbpf_v = |req_mbpf_vec;
    wire [LOG2_MSHR-1:0] sel_mbpf_i = prio32_idx(req_mbpf_vec);

    reg                 sel_hum_cmd_v; reg [1:0]         sel_hum_cmd_i;
    integer si;
    always @(*) begin

        sel_hum_cmd_v = 1'b0; sel_hum_cmd_i = 2'd0;
        for (si = 3; si >= 0; si = si - 1) begin
            if (hum_valid[si] && (hum_state[si] == 2'd0) && (!hum_wr[si] || !hbm_wr_chan_busy_no_wcol)) begin
                sel_hum_cmd_v = 1'b1; sel_hum_cmd_i = si[1:0];
            end
        end
    end

    // Roofline commit pulses from core domain -> clk_q4 domain
    reg        rf_acc_en_q;
    reg        rf_acc_ch_q;
    reg [11:0] rf_acc_lat_q;
    reg [11:0] rf_acc_hbm_q;
    reg [7:0]  rf_acc_bkr_q;
    reg [7:0]  rf_acc_bkw_q;

    reg        gpu_acc_en_q;
    reg        gpu_acc_dbc_hit_q;
    reg        gpu_acc_wr_q;
    reg        gpu_acc_c2d_q;
    reg [4:0]  gpu_acc_comp_b_q;
    reg [2:0]  gpu_acc_sec_b_q;

    // -------------------------------------------------------------------------
    // 14. ICG Enable Control (Always-On clk domain, registered for 0 glitches!)
    //     Gated payload domains (clk_mshr, clk_vbq, clk_q4) are clocked cleanly
    //     with 0 wakeup data loss and 0 multi-drivers!
    // -------------------------------------------------------------------------
    integer    k;
    reg        z512_alloc_req;
    reg [3:0]  z512_alloc_cls;
    reg [13:0] z512_alloc_slab_o;
    reg [10:0] z512_alloc_off_o;
    reg        z512_free_push_req;
    reg [3:0]  z512_free_push_cls;
    reg [13:0] z512_free_push_slab;
    reg [10:0] z512_free_push_off;
    reg        gpu_active_pt_d1;

    reg        vbq_load_en;
    reg [1:0]  vbq_load_idx;
    reg [1:0]  vbq_load_kind;
    reg [13:0] vbq_load_slab;
    reg [10:0] vbq_load_off;
    reg [5:0]  vbq_load_dbc_ent;
    reg [4:0]  vbq_load_chunk;
    reg [20:0] vbq_load_blk;
    reg [14:0] vbq_load_vic_tag;
    reg [7:0]  vbq_load_dmask;
    reg [24:0] vbq_load_hbm_addr;

    always @(posedge clk) begin
        if (!rst_n) begin
            icg_mshr_en_q    <= 1'b1;
            icg_vbq_en_q     <= 1'b1;
            icg_q4_en_q      <= 1'b1;
            gpu_active_pt_d1 <= (!cfg_gpu_flat_mode) || (csr_chunk_mode == 2'd0);
        end else begin
            gpu_active_pt_d1 <= stat_gpu_active_pt;
            icg_mshr_en_q <= (mshr_occ_c != 6'd0) || (hum_valid != 4'd0) || host_req_valid ||
                             wcol_active || hbm_rdata_valid || bk_rdata_valid || c_skid_v ||
                             codec_out_valid || (coal_valid != 4'd0) || (rp_v != 7'd0) ||
                             (hbm_wr_owner != 2'd0) || (bk_wr_owner != 2'd0);
            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || drain_active ||
                             drain_cand_found || compact_2to1_req || (zc_st != 3'd0) || (vbq_state != 4'd0);
            // BUG-R2-13 fix: keep clk_q4 awake during HUM hits, wcol writes, and DBC hits so rf_acc_en_q never drops!
            icg_q4_en_q   <= rf_acc_en_q || gpu_acc_en_q || (rf_stage != 2'd0) ||
                             z512_alloc_req || z512_free_push_req ||
                             (vbq_occ_c != 3'd0) || (mshr_occ_c != 6'd0) || host_req_valid ||
                             (hum_valid != 4'd0) || wcol_active || (dbc_rd_pend != 2'd0);
        end
    end

    // Clock-gated MSHR payload metadata bank (on clk_mshr -> 0 idle toggle!)
    reg                 mshr_load_en;
    reg [LOG2_MSHR-1:0] mshr_load_idx;
    reg [5:0]           mshr_load_req_id;
    reg                 mshr_load_wr;
    reg [1:0]           mshr_load_mode;
    reg [4:0]           mshr_load_chunk;
    reg [20:0]          mshr_load_blk;
    reg [7:0]           mshr_load_ext_tag;
    reg [2:0]           mshr_load_subline;
    reg                 mshr_load_tier_b;
    reg [2:0]           mshr_load_sec_b;

    // Combinational decode for clk_mshr payload latch (0-bubble, 0 multi-driver!)
    wire hum_do_1w_promote = hum_want_1w_promote && hbm_rdata_ready && mshr_has_free;

    always @(*) begin
        mshr_load_en        = 1'b0;
        mshr_load_idx       = mshr_free_idx;
        mshr_load_req_id    = host_req_id;
        mshr_load_wr        = host_req_wr;
        mshr_load_mode      = req_eff_mode;
        mshr_load_chunk     = eff_chunk_id;
        mshr_load_blk       = host_req_blk_addr;
        mshr_load_ext_tag   = host_req_ext_tag[7:0];
        mshr_load_subline   = host_req_subline;
        mshr_load_tier_b    = rmt_hit_tier_b;
        mshr_load_sec_b     = gpu_req_sec_b;
        if (fe_do_alloc_mshr) begin
            mshr_load_en = 1'b1;
        end else if (hum_do_1w_promote) begin
            mshr_load_en        = 1'b1;
            mshr_load_idx       = mshr_free_idx;
            mshr_load_req_id    = hum_req_id[hbm_hum_i];
            mshr_load_wr        = hum_wr[hbm_hum_i];
            mshr_load_mode      = DC_1W_64B;
            mshr_load_chunk     = hum_chunk[hbm_hum_i];
            mshr_load_blk       = hum_blk[hbm_hum_i];
            mshr_load_ext_tag   = hum_ext_tag[hbm_hum_i];
            mshr_load_subline   = hum_subline[hbm_hum_i];
            mshr_load_tier_b    = 1'b0;
            mshr_load_sec_b     = 3'd4;
        end
    end

    // Combinational decode for clk_vbq payload latch (uses tournament outputs + precomputed 4:1 dbc_set_vic_tag!)
    // Note: req_hbm_comp_vec & req_bk_vec already enforce !dbc_set_vic_busy, so sel_hbm_all_is_comp / sel_bk_is_prom imply !vic_busy!
    wire [1:0]  sel_hbm_dbc_w         = dbc_set_vic_w[sel_hbm_all_set];
    wire [5:0]  sel_hbm_dbc_e         = {sel_hbm_all_set, sel_hbm_dbc_w};
    wire [21:0] sel_hbm_dbc_tag       = dbc_set_vic_tag[sel_hbm_all_set];
    wire        sel_hbm_all_vic_busy  = 1'b0; // Guaranteed 0 when req_hbm_comp_vec selected (dbc_set_can_alloc)!
    wire [1:0]  sel_bk_dbc_w          = dbc_set_vic_w[sel_bk_set];
    wire [5:0]  sel_bk_dbc_e          = {sel_bk_set, sel_bk_dbc_w};
    wire [21:0] sel_bk_dbc_tag        = dbc_set_vic_tag[sel_bk_set];
    wire        sel_bk_vic_busy       = 1'b0; // Guaranteed 0 when req_bk_vec selected (dbc_set_can_alloc)!
    wire vbq_do_dbc_wb_hbm = !vbq_do_sethdr && !hbm_cmd_valid && !sel_hum_cmd_v &&
                             !((inst1w_st == 3'd1) && !hbm_wr_chan_busy) &&
                             !((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1) &&
                             sel_hbm_all_v && sel_hbm_all_is_comp &&
                             codec_idle_sel && !fe_taking_codec &&
                             sel_hbm_all_vic_dirty && vbq_has_free;
    wire vbq_do_dbc_wb_bk  = !vbq_do_sethdr && !vbq_do_dbc_wb_hbm && !bk_cmd_valid &&
                             sel_bk_v && sel_bk_is_prom &&
                             sel_bk_vic_dirty && vbq_has_free;

    always @(*) begin
        vbq_load_en       = 1'b0;
        vbq_load_idx      = vbq_free_idx;
        vbq_load_kind     = 2'd0;
        vbq_load_slab     = 14'd0;
        vbq_load_off      = 11'd0;
        vbq_load_dbc_ent  = sel_hbm_dbc_e;
        vbq_load_chunk    = 5'd0;
        vbq_load_blk      = 21'd0;
        vbq_load_vic_tag  = 15'd0;
        vbq_load_dmask    = 8'd0;
        vbq_load_hbm_addr = 25'd0;
        if (vbq_do_sethdr) begin
            vbq_load_en       = 1'b1;
            vbq_load_kind     = hbm_rdata[168] ? 2'd2 : 2'd1;
            vbq_load_vic_tag  = hbm_rdata[143:129];
            vbq_load_dmask    = hbm_rdata[151:144];
            vbq_load_slab     = hbm_rdata[182:169];
            vbq_load_off      = hbm_rdata[193:183];
            vbq_load_chunk    = m_chunk[hbm_mshr_i];
            vbq_load_blk      = m_blk[hbm_mshr_i];
        end else if (vbq_do_dbc_wb_hbm) begin
            vbq_load_en       = 1'b1;
            vbq_load_kind     = 2'd0;
            vbq_load_dbc_ent  = sel_hbm_dbc_e;
            vbq_load_hbm_addr = {cfg_slab_base_id, sel_hbm_dbc_tag[6:0], sel_hbm_all_set};
            vbq_load_chunk    = sel_hbm_dbc_tag[21:17];
            vbq_load_blk      = {sel_hbm_dbc_tag[16:0], sel_hbm_all_set};
        end else if (vbq_do_dbc_wb_bk) begin
            vbq_load_en       = 1'b1;
            vbq_load_kind     = 2'd0;
            vbq_load_dbc_ent  = sel_bk_dbc_e;
            vbq_load_hbm_addr = {cfg_slab_base_id, sel_bk_dbc_tag[6:0], sel_bk_set};
            vbq_load_chunk    = sel_bk_dbc_tag[21:17];
            vbq_load_blk      = {sel_bk_dbc_tag[16:0], sel_bk_set};
        end
    end

    always @(posedge clk_mshr) begin
        if (!rst_n) begin
            for (k = 0; k < N_MSHR; k = k + 1) begin
                m_req_id[k]    <= 6'd0;
                m_wr[k]        <= 1'b0;
                m_mode[k]      <= 2'd0;
                m_chunk[k]     <= 5'd0;
                m_blk[k]       <= 21'd0;
                m_ext_tag[k]   <= 8'd0;
                m_subline[k]   <= 3'd0;
                m_tier_b[k]    <= 1'b1;
                m_sec_b[k]     <= 3'd4;
            end
        end else if (mshr_load_en) begin
            m_req_id[mshr_load_idx]    <= mshr_load_req_id;
            m_wr[mshr_load_idx]        <= mshr_load_wr;
            m_mode[mshr_load_idx]      <= mshr_load_mode;
            m_chunk[mshr_load_idx]     <= mshr_load_chunk;
            m_blk[mshr_load_idx]       <= mshr_load_blk;
            m_ext_tag[mshr_load_idx]   <= mshr_load_ext_tag;
            m_subline[mshr_load_idx]   <= mshr_load_subline;
            m_tier_b[mshr_load_idx]    <= mshr_load_tier_b;
            m_sec_b[mshr_load_idx]     <= mshr_load_sec_b;
        end
    end

    // Clock-gated VBQ payload bank (on clk_vbq -> 0 idle toggle!)
    always @(posedge clk_vbq) begin
        if (!rst_n) begin
            for (k = 0; k < N_VBQ; k = k + 1) begin
                vbq_kind[k]     <= 2'd0;
                vbq_slab[k]     <= 14'd0;
                vbq_off[k]      <= 11'd0;
                vbq_dbc_ent[k]  <= 6'd0;
                vbq_chunk[k]    <= 5'd0;
                vbq_blk[k]      <= 21'd0;
                vbq_vic_tag[k]  <= 15'd0;
                vbq_dmask[k]    <= 8'd0;
                vbq_hbm_addr[k] <= 25'd0;
            end
        end else if (vbq_load_en) begin
            vbq_kind[vbq_load_idx]     <= vbq_load_kind;
            vbq_slab[vbq_load_idx]     <= vbq_load_slab;
            vbq_off[vbq_load_idx]      <= vbq_load_off;
            vbq_dbc_ent[vbq_load_idx]  <= vbq_load_dbc_ent;
            vbq_chunk[vbq_load_idx]    <= vbq_load_chunk;
            vbq_blk[vbq_load_idx]      <= vbq_load_blk;
            vbq_vic_tag[vbq_load_idx]  <= vbq_load_vic_tag;
            vbq_dmask[vbq_load_idx]    <= vbq_load_dmask;
            vbq_hbm_addr[vbq_load_idx] <= vbq_load_hbm_addr;
        end
    end

    // -------------------------------------------------------------------------
    // 15. AVFS Canary Closed-Loop IIR + CSR / RMT / Chunk Table (Always-On clk)
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            avfs_vdd_trim  <= 8'h80;
            avfs_alert     <= 1'b0;
            chunk_pin_mask <= 18'b0000_0000_0000_0000_11; // chunks 0 & 1 pinned as leaders
            chunk_mode[0]  <= DC_1W_64B;
            chunk_mode[1]  <= DC_Q4_512B;
            for (k = 2; k < 18; k = k + 1) chunk_mode[k] <= DC_Q4_512B;
            for (k = 0; k < 8; k = k + 1) begin
                rmt_base[k]   <= 21'd0;
                rmt_mask[k]   <= 21'd0;
                rmt_mode[k]   <= DC_GPU_512B;
                rmt_tier_b[k] <= 1'b1;
                rmt_valid[k]  <= 1'b0;
            end
        end else begin
            // AVFS Canary tracking
            if (avfs_canary_code > 8'h88) begin
                if (avfs_vdd_trim < 8'hFF) avfs_vdd_trim <= avfs_vdd_trim + 8'd1;
                avfs_alert <= (avfs_canary_code > 8'hC0);
            end else if (avfs_canary_code < 8'h78) begin
                if (avfs_vdd_trim > 8'h10) avfs_vdd_trim <= avfs_vdd_trim - 8'd1;
                avfs_alert <= 1'b0;
            end else begin
                avfs_alert <= 1'b0;
            end

            if (csr_we) begin
                rmt_base[csr_idx]   <= csr_base;
                rmt_mask[csr_idx]   <= csr_mask;
                rmt_mode[csr_idx]   <= csr_mode;
                rmt_tier_b[csr_idx] <= csr_tier_b;
                rmt_valid[csr_idx]  <= csr_valid;
            end

            if (csr_chunk_we && (csr_chunk_id < 5'd18)) begin
                chunk_mode[csr_chunk_id]     <= csr_chunk_mode;
                chunk_pin_mask[csr_chunk_id] <= csr_chunk_pin;
            end

            // Flip follower chunk mode when staggered dirty-drain completes
            if (drain_active && (drain_st == 4'd5)) begin
                chunk_mode[drain_chunk_id] <= stat_target_mode;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 16. Unified Adaptive Roofline & K=16 zsmalloc Block (Gated by clk_q4!)
    // -------------------------------------------------------------------------
    always @(posedge clk_q4) begin
        if (!rst_n) begin
            stat_psel_mode   <= 9'd256;
            stat_target_mode <= DC_Q4_512B;
            rf_stage         <= 2'd0;
            rf_lat0_q        <= 30'd0; rf_hbm0_q <= 30'd0; rf_bk0_q <= 30'd0;
            rf_lat1_q        <= 30'd0; rf_hbm1_q <= 30'd0; rf_bk1_q <= 30'd0;
            rf_cost0_q       <= 30'd0; rf_cost1_q <= 30'd0;
            for (k = 0; k < 2; k = k + 1) begin
                ldr_cnt[k]         <= 6'd0;
                ldr_lat_sum[k]     <= 20'd0;
                ldr_hbm_bytes[k]   <= 20'd0;
                ldr_bk_rd_bytes[k] <= 20'd0;
                ldr_bk_wr_bytes[k] <= 20'd0;
            end

            // GPU Idle-Tag 3-Wall Roofline Reset (BUG-R2-06: PT default, or active if GPU reset w/ default_mode!=0!)
            stat_gpu_active_pt <= (!cfg_gpu_flat_mode) || (csr_chunk_mode == 2'd0);
            stat_gpu_promotes  <= 8'd0;
            stat_gpu_demotes   <= 8'd0;
            gpu_warmup_cnt     <= 7'd0;
            gpu_win_cnt        <= 10'd0;
            gpu_wr_win         <= 10'd0;
            gpu_lat_comp_win   <= 18'd0;
            gpu_hbm_comp_win   <= 18'd0;
            gpu_codec_win      <= 18'd0;
            gpu_pt_cost_win    <= 18'd0;
            gpu_win_streak     <= 2'd0;
            gpu_demote_cnt     <= 2'd0;
            gpu_cooldown_cnt   <= 16'd0;

            // K=16 zsmalloc (512B-only)
            next_free_slab_id  <= 14'd0;
            last_alloc_off     <= 11'd0;
            z512_slab_valid    <= 16'd0;
            z512_free_valid    <= 16'd0;
            z512_alloc_slab_o  <= 14'd0;
            z512_alloc_off_o   <= 11'd0;
            stat_dead_bursts   <= 16'd0;
            compact_req        <= 1'b0;
            compact_slab_id    <= 14'd0;
            for (k = 0; k < 16; k = k + 1) begin
                z512_act_slab[k]  <= 14'd0;
                z512_act_off[k]   <= 12'd0;
                z512_free_slab[k] <= 14'd0;
                z512_free_off[k]  <= 11'd0;
            end
        end else begin
            // Initialize next_free_slab_id from cfg_slab_base_id if still 0
            if (next_free_slab_id == 14'd0 && cfg_slab_base_id != 14'd0)
                next_free_slab_id <= cfg_slab_base_id;

            // ----- CPU 3-Wall Hardware Roofline Accumulate & 3-Stage Eval -----
            if (rf_acc_en_q && !cfg_gpu_flat_mode) begin
                ldr_cnt[rf_acc_ch_q]         <= ldr_cnt[rf_acc_ch_q] + 6'd1;
                ldr_lat_sum[rf_acc_ch_q]     <= ldr_lat_sum[rf_acc_ch_q]     + {8'd0, rf_acc_lat_q};
                ldr_hbm_bytes[rf_acc_ch_q]   <= ldr_hbm_bytes[rf_acc_ch_q]   + {8'd0, rf_acc_hbm_q};
                ldr_bk_rd_bytes[rf_acc_ch_q] <= ldr_bk_rd_bytes[rf_acc_ch_q] + {12'd0, rf_acc_bkr_q};
                ldr_bk_wr_bytes[rf_acc_ch_q] <= ldr_bk_wr_bytes[rf_acc_ch_q] + {12'd0, rf_acc_bkw_q};
            end

            if (rf_stage == 2'd0) begin
                if (!cfg_gpu_flat_mode && (ldr_cnt[0] >= eff_rf_win) && (ldr_cnt[1] >= eff_rf_win)) begin
                    // Stage 1: 3 parallel products (20x8 -> 30b zero-ext, 20x10 -> 30b exact unsaturated CXL3!)
                    rf_lat0_q <= {2'd0, ldr_lat_sum[0]   * inv_mlp_q8};
                    rf_hbm0_q <= {2'd0, ldr_hbm_bytes[0] * eff_hbm_inv};
                    rf_bk0_q  <= bk_max_0                * eff_bk_inv;
                    rf_lat1_q <= {2'd0, ldr_lat_sum[1]   * inv_mlp_q8};
                    rf_hbm1_q <= {2'd0, ldr_hbm_bytes[1] * eff_hbm_inv};
                    rf_bk1_q  <= bk_max_1                * eff_bk_inv;
                    rf_stage  <= 2'd1;
                end
            end else if (rf_stage == 2'd1) begin
                // Stage 2: 3-way max (registered!)
                rf_cost0_q <= max_c0_s2;
                rf_cost1_q <= max_c1_s2;
                rf_stage   <= 2'd2;
            end else if (rf_stage == 2'd2) begin
                // Stage 3: CSR-programmable deadband (default >>5) + hysteresis (default [224,288]) PSEL update!
                begin : p_psel_upd
                    reg [8:0] nxt_psel;
                    nxt_psel = stat_psel_mode;
                    if (rf_over_db) begin
                        if (rf_q4_wins) begin
                            if (stat_psel_mode + {4'd0, rf_step} >= 9'd511) nxt_psel = 9'd511;
                            else nxt_psel = stat_psel_mode + {4'd0, rf_step};
                        end else begin
                            if (stat_psel_mode <= {4'd0, rf_step}) nxt_psel = 9'd0;
                            else nxt_psel = stat_psel_mode - {4'd0, rf_step};
                        end
                    end
                    stat_psel_mode <= nxt_psel;
                    if (nxt_psel >= psel_hi_thr)      stat_target_mode <= DC_Q4_512B;
                    else if (nxt_psel <= psel_lo_thr) stat_target_mode <= DC_1W_64B;
                end

                // Reset leader windows
                ldr_cnt[0] <= 6'd0; ldr_lat_sum[0] <= 20'd0; ldr_hbm_bytes[0] <= 20'd0;
                ldr_bk_rd_bytes[0] <= 20'd0; ldr_bk_wr_bytes[0] <= 20'd0;
                ldr_cnt[1] <= 6'd0; ldr_lat_sum[1] <= 20'd0; ldr_hbm_bytes[1] <= 20'd0;
                ldr_bk_rd_bytes[1] <= 20'd0; ldr_bk_wr_bytes[1] <= 20'd0;
                rf_stage   <= 2'd0;
            end

            // ----- GPU Idle-Tag 3-Wall Hardware Roofline (Spec Sec 4.2) -----
            if (cfg_gpu_flat_mode && gpu_acc_en_q) begin
                if (gpu_cooldown_cnt > 16'd0) begin
                    gpu_cooldown_cnt <= gpu_cooldown_cnt - 16'd1;
                end else if (stat_gpu_active_pt && (gpu_warmup_cnt < eff_gpu_warmup)) begin
                    // Phase 1: Wait for 64 idle-tag DBC fills before probing!
                    if (!gpu_acc_dbc_hit_q)
                        gpu_warmup_cnt <= gpu_warmup_cnt + 7'd1;
                end else begin
                    // Phase 2: Accumulate rolling window (default 384 accesses, BUG-R2-06/14b/18/19 exact shift-add!)
                    begin : p_gpu_win
                        reg [17:0] n_pt, n_lat, n_hbm, n_cod, n_hbm125, n_comp, n_pt_thr;
                        reg [9:0]  n_wr;
                        n_wr     = gpu_wr_win       + {9'd0, gpu_acc_wr_q};
                        n_pt     = gpu_pt_cost_win  + ({13'd0, gpu_acc_sec_b_q, 2'd0} + {15'd0, gpu_acc_sec_b_q});
                        n_lat    = gpu_lat_comp_win + (gpu_acc_dbc_hit_q ? 18'd2 : 18'd12);
                        n_hbm    = gpu_hbm_comp_win + (gpu_acc_dbc_hit_q ?
                                   (gpu_acc_c2d_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0) :
                                   ({13'd0, gpu_acc_comp_b_q} + (gpu_acc_wr_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0)));
                        n_cod    = gpu_codec_win    + (gpu_acc_dbc_hit_q ?
                                   (gpu_acc_c2d_q ? 18'd64 : 18'd0) :
                                   (gpu_acc_wr_q ? 18'd128 : 18'd64));
                        n_hbm125 = (n_hbm << 2) + n_hbm;
                        n_comp   = (n_lat >= n_hbm125) ? ((n_lat >= n_cod) ? n_lat : n_cod) :
                                                         ((n_hbm125 >= n_cod) ? n_hbm125 : n_cod);
                        n_pt_thr = n_pt - (n_pt >> 3); // 0.875 * cost_pt

                        if (gpu_win_cnt + 10'd1 >= eff_gpu_win) begin
                            gpu_win_cnt      <= 10'd0;
                            gpu_wr_win       <= 10'd0;
                            gpu_lat_comp_win <= 18'd0;
                            gpu_hbm_comp_win <= 18'd0;
                            gpu_codec_win    <= 18'd0;
                            gpu_pt_cost_win  <= 18'd0;

                            if (stat_gpu_active_pt) begin
                                // BUG-R2-19: Require <6.25% writes ({n_wr,4'd0} < {4'd0,eff_gpu_win}) to promote!
                                if ((n_comp < n_pt_thr) && ({n_wr, 4'd0} < {4'd0, eff_gpu_win})) begin
                                    if (gpu_win_streak >= 2'd1) begin
                                        stat_gpu_active_pt <= 1'b0;
                                        stat_gpu_promotes  <= stat_gpu_promotes + 8'd1;
                                        gpu_win_streak     <= 2'd0;
                                        stat_psel_mode     <= 9'd320;
                                        stat_target_mode   <= DC_GPU_512B;
                                        // BUG-R2-18: Cold-DBC fill grace period after PT->Comp DBC flush!
                                        gpu_cooldown_cnt   <= {9'd0, eff_gpu_warmup};
                                    end else begin
                                        gpu_win_streak <= gpu_win_streak + 2'd1;
                                    end
                                end else begin
                                    gpu_win_streak <= 2'd0;
                                end
                            end else begin
                                if (n_comp > n_pt) begin
                                    stat_gpu_active_pt <= 1'b1;
                                    stat_gpu_demotes   <= stat_gpu_demotes + 8'd1;
                                    gpu_win_streak     <= 2'd0;
                                    stat_psel_mode     <= 9'd192;
                                    stat_target_mode   <= DC_RAW_PT;
                                    gpu_cooldown_cnt   <= (cfg_gpu_win != 10'd0 && cfg_gpu_win < 10'd64) ?
                                                          ({6'd0, cfg_gpu_win} << gpu_demote_cnt) :
                                                          (16'd4096 << gpu_demote_cnt);
                                    if (gpu_demote_cnt < 2'd3)
                                        gpu_demote_cnt <= gpu_demote_cnt + 2'd1;
                                end
                            end
                        end else begin
                            gpu_win_cnt      <= gpu_win_cnt + 10'd1;
                            gpu_wr_win       <= n_wr;
                            gpu_pt_cost_win  <= n_pt;
                            gpu_lat_comp_win <= n_lat;
                            gpu_hbm_comp_win <= n_hbm;
                            gpu_codec_win    <= n_cod;
                        end
                    end
                end
            end

            // ----- K=16 zsmalloc Slab Bump Allocator & O(1) LIFO Free (512B-only) -----
            if (z512_free_push_req) begin
                z512_free_valid[z512_free_push_cls] <= 1'b1;
                z512_free_slab[z512_free_push_cls]  <= z512_free_push_slab;
                z512_free_off[z512_free_push_cls]   <= z512_free_push_off;
            end
            if (z512_alloc_req) begin
                if (z512_free_valid[z512_alloc_cls]) begin
                    z512_alloc_slab_o               <= z512_free_slab[z512_alloc_cls];
                    z512_alloc_off_o                <= z512_free_off[z512_alloc_cls];
                    z512_free_valid[z512_alloc_cls] <= 1'b0;
                end else if (z512_slab_valid[z512_alloc_cls] &&
                             (z512_act_off[z512_alloc_cls] + {8'd0, z512_alloc_cls} + 12'd1 <= 12'd2048)) begin
                    z512_alloc_slab_o             <= z512_act_slab[z512_alloc_cls];
                    z512_alloc_off_o              <= z512_act_off[z512_alloc_cls][10:0];
                    z512_act_off[z512_alloc_cls]  <= z512_act_off[z512_alloc_cls] + {8'd0, z512_alloc_cls} + 12'd1;
                    last_alloc_off                <= z512_act_off[z512_alloc_cls][10:0];
                end else begin
                    z512_alloc_slab_o               <= next_free_slab_id;
                    z512_alloc_off_o                <= 11'd0;
                    z512_slab_valid[z512_alloc_cls] <= 1'b1;
                    z512_act_slab[z512_alloc_cls]   <= next_free_slab_id;
                    z512_act_off[z512_alloc_cls]    <= {8'd0, z512_alloc_cls} + 12'd1;
                    next_free_slab_id               <= next_free_slab_id + 14'd1;
                    last_alloc_off                  <= 11'd0;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 17. Main Unified Non-Blocking Datapath & Arbiters (100% Sync-Reset!)
    // -------------------------------------------------------------------------
    reg [5:0]  alloc_dbc_e;
    reg [1:0]  alloc_dbc_w;
    reg [10:0] tmp_set_idx;
    reg [5:0]  tmp_way6;
    reg [1:0]  tmp_mbpf_cnt;
    reg        tmp_mbpf_use_k4;
    reg        tmp_is_k1_ldr;
    reg        tmp_is_k4_ldr;
    reg [4:0]  tmp_clamped_b;
    reg [3:0]  tmp_cls4;
    reg [3:0]  btt_hit_i;
    reg        btt_hit_v;
    reg [24:0] tmp_slab_addr;

    always @(posedge clk) begin
        if (!rst_n) begin
            // Registered streaming I/O outputs (0 X-prop, 0 comb feedthroughs!)
            host_rdata_valid      <= 1'b0;
            host_rdata            <= 256'd0;
            host_rdata_last       <= 1'b0;
            host_rdata_id         <= 6'd0;

            host_resp_valid       <= 1'b0;
            host_resp_id          <= 6'd0;
            host_resp_wr          <= 1'b0;
            host_resp_mode        <= 2'd0;
            host_resp_passthrough <= 1'b0;
            host_resp_tier_b      <= 1'b0;
            host_resp_mtc_hit     <= 1'b0;
            host_resp_bypass      <= 1'b0;
            host_resp_inplace     <= 1'b0;
            host_resp_bursts      <= 8'd0;
            host_resp_dc_hit      <= 1'b0;
            host_resp_hit_type    <= 3'd0;
            host_resp_dbc_hit     <= 1'b0;
            host_resp_bk_bypass   <= 1'b0;
            host_resp_zero_hit    <= 1'b0;
            host_resp_lazy_comp   <= 1'b0;
            host_resp_incomp_evict<= 1'b0;
            host_resp_cwf         <= 1'b0;
            host_resp_coalesced   <= 1'b0;

            hbm_cmd_valid         <= 1'b0;
            hbm_cmd_wr            <= 1'b0;
            hbm_cmd_is_tag        <= 1'b0;
            hbm_cmd_id            <= 6'd0;
            hbm_cmd_addr          <= 25'd0;
            hbm_cmd_bursts        <= 8'd0;
            hbm_wdata_valid       <= 1'b0;
            hbm_wdata             <= 256'd0;
            hbm_wdata_last        <= 1'b0;

            bk_cmd_valid          <= 1'b0;
            bk_cmd_wr             <= 1'b0;
            bk_cmd_bypass         <= 1'b0;
            bk_cmd_drain          <= 1'b0;
            bk_cmd_cwf            <= 1'b0;
            bk_cmd_id             <= 5'd0;
            bk_cmd_addr           <= 32'd0;
            bk_cmd_bursts         <= 5'd0;
            bk_wdata_valid        <= 1'b0;
            bk_wdata              <= 256'd0;
            bk_wdata_last         <= 1'b0;

            mtc_sram_ce           <= 1'b0;
            mtc_sram_we           <= 1'b0;
            mtc_sram_addr         <= 9'd0;
            mtc_data_wdata        <= 256'd0;
            mtc_tag_wdata         <= 72'd0;
            mtc_tag_way_we        <= 4'd0;

            dbc0_sram_ce          <= 1'b0;
            dbc0_sram_we          <= 1'b0;
            dbc0_sram_addr        <= 9'd0;
            dbc0_data_wdata       <= 256'd0;

            dbc1_sram_ce          <= 1'b0;
            dbc1_sram_we          <= 1'b0;
            dbc1_sram_addr        <= 9'd0;
            dbc1_data_wdata       <= 256'd0;

            buf_sram_ce           <= 1'b0;
            buf_sram_we           <= 1'b0;
            buf_sram_addr         <= 8'd0;
            buf_sram_wdata        <= 256'd0;

            mbpf_sram_ce          <= 1'b0;
            mbpf_sram_we          <= 1'b0;
            mbpf_sram_addr        <= 11'd0;
            mbpf_sram_wdata       <= 2'd0;

            codec_clk_en          <= 1'b0;
            codec_cmd_valid       <= 1'b0;
            codec_cmd_enc         <= 1'b0;
            codec_lane_id         <= 3'd0;
            codec_stream_id       <= 4'd0;
            codec_in_bursts       <= 8'd0;
            codec_in_valid        <= 1'b0;
            codec_in_data         <= 256'd0;
            codec_out_ready       <= 1'b0;

            c_skid_v              <= 1'b0;
            c_skid_d              <= 256'd0;
            c_skid_done           <= 1'b0;
            c_skid_byp            <= 1'b0;
            c_skid_outb           <= 8'd0;

            hrd_ser_v             <= 1'b0;
            hrd_ser_d1            <= 256'd0;
            hrd_ser_id            <= 6'd0;
            hrd_ser_wr            <= 1'b0;
            hrd_ser_dbc_hit       <= 1'b0;
            hrd_ser_zero_hit      <= 1'b0;
            hrd_ser_coal          <= 1'b0;
            hrd_ser_mode          <= 2'd0;
            hrd_ser_resp_pend     <= 1'b0;

            rp_v                  <= 7'd0;
            for (k = 0; k < 7; k = k + 1) rp_pkt[k] <= 33'd0;

            dbc_rd_pend           <= 2'd0;
            dbc_rd_id             <= 6'd0;
            dbc_rd_mode           <= 2'd0;
            dbc_rd_coal           <= 1'b0;
            dbc_rd_gpu4           <= 1'b0;
            dbc_rd_entry          <= 6'd0;
            dbc_rd_subl           <= 3'd0;

            wcol_active           <= 1'b0;
            wcol_kind             <= 2'd0;
            wcol_req_id           <= 6'd0;
            wcol_mode             <= 2'd0;
            wcol_dbc_ent          <= 6'd0;
            wcol_subl             <= 3'd0;
            wcol_rem              <= 8'd0;
            wcol_idx              <= 8'd0;
            wcol_b0               <= 256'd0;
            wcol_hum_idx          <= 2'd0;
            wcol_mshr_idx         <= {LOG2_MSHR{1'b0}};
            wcol_is_pt            <= 1'b0;
            wcol_is_1w            <= 1'b0;
            wcol_mtc_hit          <= 1'b0;
            wcol_chunk            <= 5'd0;
            wcol_blk              <= 21'd0;
            wcol_ext_tag          <= 16'd0;

            dbc_v                 <= 64'd0;
            dbc_d                 <= 64'd0;
            for (k = 0; k < 64; k = k + 1) dbc_tag[k] <= 22'd0;
            for (k = 0; k < 16; k = k + 1) dbc_plru[k] <= 3'd0;
            for (k = 0; k < 128; k = k + 1) mtc_plru[k] <= 3'd0;

            m_valid               <= {N_MSHR{1'b0}};
            for (k = 0; k < N_MSHR; k = k + 1) begin
                m_state[k]      <= MS_FREE;
                m_kind[k]       <= MK_NONE;
                m_mtc_hit[k]    <= 1'b0;
                m_page_res[k]   <= 1'b0;
                m_hash_hit[k]   <= 1'b0;
                m_hash_way[k]   <= 6'd0;
                m_sub_b[k]      <= 5'd0;
                m_slab[k]       <= 14'd0;
                m_off[k]        <= 11'd0;
                m_beat_cnt[k]   <= 5'd0;
                m_dbc_entry[k]  <= 6'd0;
                m_hbm_b_acc[k]  <= 6'd0;
                m_bk_r_acc[k]   <= 5'd0;
                m_bk_w_acc[k]   <= 5'd0;
                m_mbpf_byp[k]   <= 1'b0;
                m_inplace[k]    <= 1'b0;
                m_bypass[k]     <= 1'b0;
                m_resp_b[k]     <= 5'd0;
            end

            coal_valid <= 4'd0;
            coal_ready <= 4'd0;
            for (k = 0; k < 4; k = k + 1) begin
                coal_mshr[k]    <= {LOG2_MSHR{1'b0}};
                coal_req_id[k]  <= 6'd0;
                coal_subline[k] <= 3'd0;
                coal_mode[k]    <= 2'd0;
                coal_dbc_ent[k] <= 6'd0;
            end

            hum_valid   <= 4'd0;
            hum_1w_miss <= 4'd0;
            for (k = 0; k < 4; k = k + 1) begin
                hum_state[k]    <= 2'd0;
                hum_req_id[k]   <= 6'd0;
                hum_wr[k]       <= 1'b0;
                hum_mode[k]     <= 2'd0;
                hum_hbm_addr[k] <= 25'd0;
                hum_bursts[k]   <= 8'd0;
                hum_rem[k]      <= 8'd0;
                hum_is_pt[k]    <= 1'b0;
                hum_is_1w[k]    <= 1'b0;
                hum_mtc_hit[k]  <= 1'b0;
                hum_chunk[k]    <= 5'd0;
                hum_blk[k]      <= 21'd0;
                hum_ext_tag[k]  <= 8'd0;
                hum_subline[k]  <= 3'd0;
            end

            vbq_valid    <= {N_VBQ{1'b0}};
            vbq_state    <= 4'd0;
            vbq_cur      <= 2'd0;
            vbq_beat     <= 5'd0;
            vbq_comp_b   <= 8'd0;
            vbq_comp_byp <= 1'b0;

            fg_slot_busy       <= 4'd0;
            codec_owner        <= 3'd0;
            codec_mshr_idx     <= {LOG2_MSHR{1'b0}};
            codec_vbq_idx      <= 2'd0;
            codec_in_cnt       <= 5'd0;
            codec_in_tot       <= 5'd0;
            codec_out_cnt      <= 5'd0;
            dbc_fill_even_q    <= 256'd0;
            bk_fill_even_q     <= 256'd0;
            codec_cwf_sent_q   <= 1'b0;

            dbc_ov_st          <= 3'd0;
            dbc_ov_mshr        <= {LOG2_MSHR{1'b0}};
            dbc_ov_ent         <= 6'd0;
            dbc_ov_subl        <= 3'd0;
            dbc_ov_b0          <= 256'd0;
            dbc_ov_pend_v      <= 1'b0;
            dbc_ov_pend_mshr   <= {LOG2_MSHR{1'b0}};
            dbc_ov_pend_ent    <= 6'd0;
            dbc_ov_pend_subl   <= 3'd0;

            vbq_rd_pipe        <= 2'd0;
            vbq_dbc_odd_q      <= 256'd0;
            zc_rd_pipe         <= 2'd0;

            hbm_wr_owner       <= 2'd0;
            hbm_wr_mshr        <= {LOG2_MSHR{1'b0}};
            hbm_wr_cmd_addr    <= 25'd0;
            hbm_wr_slot        <= 2'd0;
            hbm_wr_rem         <= 8'd0;
            hbm_wr_idx         <= 8'd0;
            hbm_wr_from_buf    <= 1'b0;
            hbm_wr_buf_pref    <= 2'd0;

            bk_wr_owner        <= 2'd0;
            bk_wr_mshr         <= {LOG2_MSHR{1'b0}};
            bk_wr_slot         <= 2'd0;
            bk_wr_rem          <= 5'd0;
            bk_wr_idx          <= 5'd0;
            bk_wr_buf_pref     <= 2'd0;

            inst1w_st          <= 3'd0;
            inst1w_mshr        <= {LOG2_MSHR{1'b0}};
            inst1w_addr        <= 25'd0;
            inst1w_b0          <= 256'd0;
            inst1w_b1          <= 256'd0;

            mtc_tag_mshr_v     <= 2'd0;
            mtc_tag_mshr_i     <= {LOG2_MSHR{1'b0}};
            mtc_dat_mshr_v     <= 2'd0;
            mtc_dat_mshr_i     <= {LOG2_MSHR{1'b0}};
            mbpf_rd_pend       <= 2'd0;
            mbpf_rd_mshr       <= {LOG2_MSHR{1'b0}};

            btt512_v           <= 16'd0;
            for (k = 0; k < 16; k = k + 1) begin
                btt512_blk[k]  <= 21'd0;
                btt512_slab[k] <= 14'd0;
                btt512_off[k]  <= 11'd0;
                btt512_b[k]    <= 5'd0;
            end

            mbpf_age_cnt       <= 17'd0;
            mbpf_age_pending   <= 1'b0;
            mbpf_age_idx       <= 11'd0;
            mbpf_age_active    <= 1'b0;

            drain_active       <= 1'b0;
            drain_chunk_id     <= 5'd2;
            drain_walk_idx     <= 8'd0;
            dwell_acc_cnt      <= 16'd0;
            drain_st           <= 4'd0;
            drain_tag_buf      <= 256'd0;
            drain_beat         <= 5'd0;
            drain_sub_b        <= 5'd0;
            drain_rd_pipe      <= 2'd0;
            stat_chunk_draining<= 18'd0;

            zc_st                    <= 3'd0;
            zc_bursts                <= 5'd0;
            zc_beat                  <= 5'd0;
            zc_dst_slab_q            <= 14'd0;
            zc_dst_off_q             <= 11'd0;
            zc_backptr_q             <= 32'd0;
            compact_2to1_done        <= 1'b0;
            compact_interlock_active <= 1'b0;

            rf_acc_en_q        <= 1'b0;
            rf_acc_ch_q        <= 1'b0;
            rf_acc_lat_q       <= 12'd0;
            rf_acc_hbm_q       <= 12'd0;
            rf_acc_bkr_q       <= 8'd0;
            rf_acc_bkw_q       <= 8'd0;
            gpu_acc_en_q       <= 1'b0;
            gpu_acc_dbc_hit_q  <= 1'b0;
            gpu_acc_wr_q       <= 1'b0;
            gpu_acc_c2d_q      <= 1'b0;
            gpu_acc_comp_b_q   <= 5'd0;
            gpu_acc_sec_b_q    <= 3'd4;
            gpu_in_pt_q        <= (!cfg_gpu_flat_mode) || (csr_chunk_mode == 2'd0);
            z512_alloc_req      <= 1'b0;
            z512_alloc_cls      <= 4'd0;
            z512_free_push_req  <= 1'b0;
            z512_free_push_cls  <= 4'd0;
            z512_free_push_slab <= 14'd0;
            z512_free_push_off  <= 11'd0;

            stat_psel_k          <= 10'd512;
            stat_mtc_hits        <= 16'd0;
            stat_mtc_misses      <= 16'd0;
            stat_pt_ops          <= 16'd0;
            stat_dbc_hits        <= 16'd0;
            stat_dbc_misses      <= 16'd0;
            stat_tag_probes      <= 16'd0;
            stat_lazy_comps      <= 16'd0;
            stat_incomp_byp      <= 16'd0;
            stat_compactions_done<= 16'd0;
            stat_chunk_drains    <= 16'd0;
            stat_hum_hits        <= 16'd0;
            stat_coalesced_hits  <= 16'd0;
            stat_cwf_serves      <= 16'd0;
        end else begin
            // Default 1-cycle pulse & response-flag clears (BUG-R2-03: 0 stale flags!)
            host_resp_valid       <= 1'b0;
            host_resp_passthrough <= 1'b0;
            host_resp_tier_b      <= 1'b0;
            host_resp_mtc_hit     <= 1'b0;
            host_resp_bypass      <= 1'b0;
            host_resp_inplace     <= 1'b0;
            host_resp_dc_hit      <= 1'b0;
            host_resp_hit_type    <= 3'd0;
            host_resp_dbc_hit     <= 1'b0;
            host_resp_bk_bypass   <= 1'b0;
            host_resp_zero_hit    <= 1'b0;
            host_resp_lazy_comp   <= 1'b0;
            host_resp_incomp_evict<= 1'b0;
            host_resp_cwf         <= 1'b0;
            host_resp_coalesced   <= 1'b0;
            compact_2to1_done     <= 1'b0;
            mtc_sram_ce       <= 1'b0;
            mtc_sram_we       <= 1'b0;
            mtc_tag_way_we    <= 4'd0;
            dbc0_sram_ce      <= 1'b0;
            dbc0_sram_we      <= 1'b0;
            dbc1_sram_ce      <= 1'b0;
            dbc1_sram_we      <= 1'b0;
            buf_sram_ce       <= 1'b0;
            buf_sram_we       <= 1'b0;
            mbpf_sram_ce      <= 1'b0;
            mbpf_sram_we      <= 1'b0;
            rf_acc_en_q       <= 1'b0;
            gpu_acc_en_q      <= 1'b0;
            z512_alloc_req     <= 1'b0;
            z512_free_push_req <= 1'b0;

            // Clear idle-tag-only DBC entries on GPU PT -> Comp 512B promotion!
            if (gpu_active_pt_d1 && !stat_gpu_active_pt) begin
                dbc_v       <= 64'd0;
                dbc_d       <= 64'd0;
                gpu_in_pt_q <= 1'b0;
            end

            // Clear handshaked command/data valid outputs
            if (hbm_cmd_valid && hbm_cmd_ready)     hbm_cmd_valid   <= 1'b0;
            if (hbm_wdata_valid && hbm_wdata_ready) hbm_wdata_valid <= 1'b0;
            if (bk_cmd_valid && bk_cmd_ready)       bk_cmd_valid    <= 1'b0;
            if (bk_wdata_valid && bk_wdata_ready)   bk_wdata_valid  <= 1'b0;
            if (codec_cmd_valid && codec_cmd_ready) codec_cmd_valid <= 1'b0;
            if (codec_in_valid && codec_in_ready)   codec_in_valid  <= 1'b0;
            if (host_rdata_valid && host_rdata_ready) host_rdata_valid <= 1'b0;

            // Strict 0.000% codec_clk_en when codec is completely idle!
            if ((codec_owner == 3'd0) && !codec_cmd_valid && !codec_in_valid && !c_skid_v)
                codec_clk_en <= 1'b0;

            // =================================================================
            // 0. Centralized 1-Per-Cycle Arbitrated Response Emitter (BUG-R2-05!)
            //    Guarantees ZERO dropped/overwritten host_resp completions EVER!
            // =================================================================
            if (rp_has_any) begin
                rp_v[rp_pop_i]        <= 1'b0;
                host_resp_valid       <= 1'b1;
                host_resp_id          <= rp_pkt[rp_pop_i][32:27];
                host_resp_wr          <= rp_pkt[rp_pop_i][26];
                host_resp_mode        <= rp_pkt[rp_pop_i][25:24];
                host_resp_passthrough <= rp_pkt[rp_pop_i][23];
                host_resp_tier_b      <= rp_pkt[rp_pop_i][22];
                host_resp_mtc_hit     <= rp_pkt[rp_pop_i][21];
                host_resp_bypass      <= rp_pkt[rp_pop_i][20];
                host_resp_inplace     <= rp_pkt[rp_pop_i][19];
                host_resp_bursts      <= rp_pkt[rp_pop_i][18:11];
                host_resp_dc_hit      <= rp_pkt[rp_pop_i][10];
                host_resp_hit_type    <= rp_pkt[rp_pop_i][9:7];
                host_resp_dbc_hit     <= rp_pkt[rp_pop_i][6];
                host_resp_bk_bypass   <= rp_pkt[rp_pop_i][5];
                host_resp_zero_hit    <= rp_pkt[rp_pop_i][4];
                host_resp_lazy_comp   <= rp_pkt[rp_pop_i][3];
                host_resp_incomp_evict<= rp_pkt[rp_pop_i][2];
                host_resp_cwf         <= rp_pkt[rp_pop_i][1];
                host_resp_coalesced   <= rp_pkt[rp_pop_i][0];
            end

            // =================================================================
            // A. Registered 1-Entry Codec Output Skid Capture (0 comb path!)
            // =================================================================
            if (codec_out_ready && (codec_out_valid || codec_done)) begin
                c_skid_v    <= 1'b1;
                c_skid_d    <= codec_out_data;
                c_skid_done <= codec_done;
                c_skid_byp  <= codec_bypass_flag;
                c_skid_outb <= codec_out_bursts;
            end else if (c_skid_v) begin
                c_skid_v    <= 1'b0;
                c_skid_done <= 1'b0;
            end

            // =================================================================
            // B. Registered 2-Beat Host Read Serializer & 1-Cycle DBC Read Pipe
            // =================================================================
            if (hrd_ser_v && (!host_rdata_valid || host_rdata_ready) && (!hrd_ser_resp_pend || !rp_v[0])) begin
                host_rdata_valid <= 1'b1;
                host_rdata       <= hrd_ser_d1;
                host_rdata_last  <= 1'b1;
                host_rdata_id    <= hrd_ser_id;
                hrd_ser_v        <= 1'b0;
                if (hrd_ser_resp_pend) begin
                    hrd_ser_resp_pend <= 1'b0;
                    rp_v[0]           <= 1'b1;
                    rp_pkt[0]         <= pack_resp(
                        hrd_ser_id, hrd_ser_wr, hrd_ser_mode,
                        1'b0, 1'b1, 1'b1, 1'b0, 1'b0, 8'd2,
                        1'b1, (hrd_ser_zero_hit ? 3'd3 : (hrd_ser_dbc_hit ? 3'd4 : 3'd2)),
                        hrd_ser_dbc_hit, 1'b0, hrd_ser_zero_hit, 1'b0, 1'b0, 1'b0, hrd_ser_coal);
                end
            end else if (dbc_rd_pend == 2'd1) begin
                // Cycle 1: dbc0+dbc1 SRAMs latch ce/addr and drive rdata
                dbc_rd_pend <= 2'd2;
            end else if ((dbc_rd_pend == 2'd2) && (!host_rdata_valid || host_rdata_ready)) begin
                // Cycle 2: Parallel 512b DBC read result arrived: emit beat 0 (dbc0) now,
                // latch beat 1 (dbc1) into hrd_ser_d1! (1 single SRAM cycle!)
                dbc_rd_pend       <= 2'd0;
                host_rdata_valid  <= 1'b1;
                host_rdata        <= dbc0_data_rdata;
                host_rdata_last   <= 1'b0;
                host_rdata_id     <= dbc_rd_id;

                hrd_ser_v         <= 1'b1;
                hrd_ser_d1        <= dbc1_data_rdata;
                hrd_ser_id        <= dbc_rd_id;
                hrd_ser_wr        <= 1'b0;
                hrd_ser_dbc_hit   <= 1'b1;
                hrd_ser_zero_hit  <= 1'b0;
                hrd_ser_coal      <= dbc_rd_coal;
                hrd_ser_mode      <= dbc_rd_mode;
                hrd_ser_resp_pend <= 1'b1;
            end

            // =================================================================
            // C. Engine 1 — Frontend & Fast Hit-Under-Miss (HUM) Pipeline
            // =================================================================
            if (host_req_valid && host_req_ready) begin
                dwell_acc_cnt <= dwell_acc_cnt + 16'd1;
                if (cfg_dramcache_en && !cfg_gpu_flat_mode) begin
                    if (mbpf_age_cnt >= eff_mbpf_age) begin
                        mbpf_age_cnt     <= 17'd0;
                        mbpf_age_pending <= 1'b1;
                    end else begin
                        mbpf_age_cnt <= mbpf_age_cnt + 17'd1;
                    end
                end

                // BUG-R2-20b: Track PT->Comp transition (incl. stack-quorum user_ovr) & flush stale idle-tag DBC!
                if (cfg_dramcache_en && cfg_gpu_flat_mode) begin
                    gpu_in_pt_q <= req_is_pt;
                    if (!req_is_pt && gpu_in_pt_q) begin
                        dbc_v <= 64'd0;
                        dbc_d <= 64'd0;
                    end
                end

                // GPU Idle-Tag Snooping in Pass-Through Mode (0 SRAM CE toggles! BUG-R2-14b/15/20 gated on req_is_pt!)
                if (cfg_dramcache_en && cfg_gpu_flat_mode && req_is_pt) begin
                    gpu_acc_en_q      <= 1'b1;
                    gpu_acc_dbc_hit_q <= fe_dbc_hit;
                    gpu_acc_wr_q      <= host_req_wr;
                    gpu_acc_c2d_q     <= fe_dbc_hit && host_req_wr && !dbc_d[{fe_dbc_set, fe_dbc_hit_way}];
                    gpu_acc_comp_b_q  <= gpu_req_comp_b;
                    gpu_acc_sec_b_q   <= gpu_req_sec_b;
                    if (fe_dbc_hit) begin
                        dbc_plru[fe_dbc_set] <= next_plru(dbc_plru[fe_dbc_set], fe_dbc_hit_way);
                        if (host_req_wr) dbc_d[{fe_dbc_set, fe_dbc_hit_way}] <= 1'b1;
                    end else begin
                        alloc_dbc_w = plru_victim(dbc_plru[fe_dbc_set]);
                        alloc_dbc_e = {fe_dbc_set, alloc_dbc_w};
                        dbc_v[alloc_dbc_e]   <= 1'b1;
                        dbc_d[alloc_dbc_e]   <= host_req_wr;
                        dbc_tag[alloc_dbc_e] <= fe_dbc_tag;
                        dbc_plru[fe_dbc_set] <= next_plru(dbc_plru[fe_dbc_set], alloc_dbc_w);
                    end
                end

                // ---- Fast Path 1: WAY_ZERO Read Hit (0 HBM, 0 Codec, 0 MSHR!) ----
                if (fe_can_zero_hit) begin
                    stat_hum_hits    <= stat_hum_hits + 16'd1;
                    host_rdata_valid <= 1'b1;
                    host_rdata       <= 256'd0;
                    host_rdata_last  <= 1'b0;
                    host_rdata_id    <= host_req_id;
                    hrd_ser_v        <= 1'b1;
                    hrd_ser_d1       <= 256'd0;
                    hrd_ser_id       <= host_req_id;
                    hrd_ser_wr       <= 1'b0;
                    hrd_ser_dbc_hit  <= 1'b0;
                    hrd_ser_zero_hit <= 1'b1;
                    hrd_ser_coal     <= 1'b0;
                    hrd_ser_mode     <= req_eff_mode;
                    hrd_ser_resp_pend<= 1'b1;
                    if (eff_chunk_id <= 5'd1) begin
                        rf_acc_en_q  <= 1'b1;
                        rf_acc_ch_q  <= eff_chunk_id[0];
                        rf_acc_lat_q <= 12'd4;
                        rf_acc_hbm_q <= 12'd0;
                        rf_acc_bkr_q <= 8'd0;
                        rf_acc_bkw_q <= 8'd0;
                    end
                end
                // ---- Fast Path 2: 2-Bank 512b DBC Hit (1-Cycle SRAM, 0 HBM, 0 Codec!) ----
                else if (fe_can_dbc_hit) begin
                    stat_dbc_hits        <= stat_dbc_hits + 16'd1;
                    stat_hum_hits        <= stat_hum_hits + 16'd1;
                    dbc_plru[fe_dbc_set] <= next_plru(dbc_plru[fe_dbc_set], fe_dbc_hit_way);
                    if (cfg_dramcache_en && cfg_gpu_flat_mode && !req_is_pt) begin
                        gpu_acc_en_q      <= 1'b1;
                        gpu_acc_dbc_hit_q <= 1'b1;
                        gpu_acc_wr_q      <= host_req_wr;
                        gpu_acc_c2d_q     <= host_req_wr && !dbc_d[{fe_dbc_set, fe_dbc_hit_way}];
                        gpu_acc_comp_b_q  <= gpu_req_comp_b;
                        gpu_acc_sec_b_q   <= gpu_req_sec_b;
                    end
                    if (!host_req_wr) begin
                        // 1-cycle parallel read of dbc0 (even) + dbc1 (odd)!
                        dbc0_sram_ce   <= 1'b1;
                        dbc0_sram_we   <= 1'b0;
                        dbc0_sram_addr <= {fe_dbc_set, fe_dbc_hit_way, host_req_subline};
                        dbc1_sram_ce   <= 1'b1;
                        dbc1_sram_we   <= 1'b0;
                        dbc1_sram_addr <= {fe_dbc_set, fe_dbc_hit_way, host_req_subline};
                        dbc_rd_pend    <= 2'd1;
                        dbc_rd_id      <= host_req_id;
                        dbc_rd_mode    <= req_eff_mode;
                        dbc_rd_coal    <= 1'b0;
                        dbc_rd_entry   <= {fe_dbc_set, fe_dbc_hit_way};
                        dbc_rd_subl    <= host_req_subline;
                    end else begin
                        // Coalesced 64B write hit: collect 2 beats, write dbc0+dbc1 in 1 parallel cycle!
                        wcol_active  <= 1'b1;
                        wcol_kind    <= 2'd0;
                        wcol_req_id  <= host_req_id;
                        wcol_mode    <= req_eff_mode;
                        wcol_dbc_ent <= {fe_dbc_set, fe_dbc_hit_way};
                        wcol_subl    <= host_req_subline;
                        wcol_rem     <= 8'd2;
                        wcol_idx     <= 8'd0;
                    end
                    if (eff_chunk_id <= 5'd1) begin
                        rf_acc_en_q  <= 1'b1;
                        rf_acc_ch_q  <= eff_chunk_id[0];
                        rf_acc_lat_q <= 12'd4;
                        rf_acc_hbm_q <= 12'd0;
                        rf_acc_bkr_q <= 8'd0;
                        rf_acc_bkw_q <= 8'd0;
                    end
                end
                // ---- Fast Path 3: Secondary-Miss Coalescing (Attach to Active MSHR!) ----
                else if (fe_can_coalesce) begin
                    coal_valid[coal_free_idx]   <= 1'b1;
                    coal_ready[coal_free_idx]   <= 1'b0;
                    coal_mshr[coal_free_idx]    <= mshr_cam_idx;
                    coal_req_id[coal_free_idx]  <= host_req_id;
                    coal_subline[coal_free_idx] <= host_req_subline;
                    coal_mode[coal_free_idx]    <= req_eff_mode;
                    stat_coalesced_hits         <= stat_coalesced_hits + 16'd1;
                    // BUG-R2-17 + BUG-R2-20b: Count free coalesced MSHR hits in GPU Active Idle-Tag 3-Wall!
                    if (cfg_dramcache_en && cfg_gpu_flat_mode && !req_is_pt) begin
                        gpu_acc_en_q      <= 1'b1;
                        gpu_acc_dbc_hit_q <= 1'b1;
                        gpu_acc_wr_q      <= 1'b0;
                        gpu_acc_c2d_q     <= 1'b0;
                        gpu_acc_comp_b_q  <= 5'd0;
                        gpu_acc_sec_b_q   <= gpu_req_sec_b;
                    end
                end
                // ---- Fast Path 4: Direct HBM HUM (Raw PT, GPU PT, or 1w_64B+SD!) ----
                else if (fe_can_hum_direct) begin
                    hum_valid[hum_free_idx]    <= 1'b1;
                    hum_1w_miss[hum_free_idx]  <= 1'b0;
                    hum_state[hum_free_idx]    <= 2'd0;
                    hum_req_id[hum_free_idx]   <= host_req_id;
                    hum_wr[hum_free_idx]       <= host_req_wr;
                    hum_mode[hum_free_idx]     <= req_eff_mode;
                    hum_is_pt[hum_free_idx]    <= req_is_pt;
                    hum_is_1w[hum_free_idx]    <= req_is_1w;
                    hum_mtc_hit[hum_free_idx]  <= 1'b0;
                    hum_chunk[hum_free_idx]    <= eff_chunk_id;
                    hum_blk[hum_free_idx]      <= host_req_blk_addr;
                    hum_ext_tag[hum_free_idx]  <= host_req_ext_tag[7:0];
                    hum_subline[hum_free_idx]  <= host_req_subline;
                    if (req_is_pt) begin
                        stat_pt_ops               <= stat_pt_ops + 16'd1;
                        hum_hbm_addr[hum_free_idx]<= {host_req_blk_addr, 4'd0};
                        hum_bursts[hum_free_idx]  <= cfg_gpu_flat_mode ? {5'd0, gpu_req_sec_b} :
                                                     ((host_req_pt_bursts == 8'd0) ? 8'd2 : host_req_pt_bursts);
                        hum_rem[hum_free_idx]     <= cfg_gpu_flat_mode ? {5'd0, gpu_req_sec_b} :
                                                     ((host_req_pt_bursts == 8'd0) ? 8'd2 : host_req_pt_bursts);
                    end else begin
                        // mode=00 1w_64B+SD direct-mapped inline ECC HBM access (2 bursts = 64B)
                        hum_hbm_addr[hum_free_idx]<= {eff_chunk_id[3:0], host_req_blk_addr[16:0], host_req_subline, 1'b0};
                        hum_bursts[hum_free_idx]  <= 8'd2;
                        hum_rem[hum_free_idx]     <= 8'd2;
                    end
                    if (host_req_wr) begin
                        wcol_active  <= 1'b1;
                        wcol_kind    <= 2'd1;
                        wcol_req_id  <= host_req_id;
                        wcol_mode    <= req_eff_mode;
                        wcol_hum_idx <= hum_free_idx;
                        wcol_is_pt   <= req_is_pt;
                        wcol_is_1w   <= req_is_1w;
                        wcol_rem     <= req_is_pt ? (cfg_gpu_flat_mode ? {5'd0, gpu_req_sec_b} :
                                                     ((host_req_pt_bursts == 8'd0) ? 8'd2 : host_req_pt_bursts)) : 8'd2;
                        wcol_idx     <= 8'd0;
                        wcol_chunk   <= eff_chunk_id;
                        wcol_blk     <= host_req_blk_addr;
                        wcol_ext_tag <= host_req_ext_tag;
                        wcol_subl    <= host_req_subline;
                    end
                end
                // ---- Path 5: Allocate Non-Blocking MSHR (Q4 / GPU 512B Miss!) ----
                else if (fe_can_alloc_mshr) begin
                    stat_dbc_misses <= stat_dbc_misses + 16'd1;
                    m_valid[mshr_free_idx]      <= 1'b1;
                    m_mtc_hit[mshr_free_idx]    <= 1'b0;
                    m_page_res[mshr_free_idx]   <= 1'b0;
                    m_hash_hit[mshr_free_idx]   <= 1'b0;
                    m_hash_way[mshr_free_idx]   <= 6'd0;
                    m_beat_cnt[mshr_free_idx]   <= 5'd0;
                    m_hbm_b_acc[mshr_free_idx]  <= 6'd0;
                    m_bk_r_acc[mshr_free_idx]   <= 5'd0;
                    m_bk_w_acc[mshr_free_idx]   <= 5'd0;
                    m_mbpf_byp[mshr_free_idx]   <= 1'b0;
                    m_inplace[mshr_free_idx]    <= 1'b0;
                    m_bypass[mshr_free_idx]     <= 1'b0;
                    m_resp_b[mshr_free_idx]     <= 5'd16;

                    if (req_is_gpu512 && host_req_wr) begin
                        // GPU / Legacy 512B compressed write -> ingest 16 beats into Codec!
                        m_kind[mshr_free_idx]  <= MK_GPU_COMP_WR;
                        m_sub_b[mshr_free_idx] <= gpu_req_comp_b;
                        m_state[mshr_free_idx] <= MS_COMP_DEC_WAIT;
                        wcol_active            <= 1'b1;
                        wcol_kind              <= 2'd3;
                        wcol_req_id            <= host_req_id;
                        wcol_mode              <= req_eff_mode;
                        wcol_mshr_idx          <= mshr_free_idx;
                        wcol_rem               <= 8'd16;
                        wcol_idx               <= 8'd0;
                        wcol_chunk             <= eff_chunk_id;
                        wcol_blk               <= host_req_blk_addr;
                        // Trigger codec encode immediately
                        codec_clk_en           <= 1'b1;
                        codec_cmd_valid        <= 1'b1;
                        codec_cmd_enc          <= 1'b1;
                        codec_in_bursts        <= 8'd16;
                        codec_owner            <= 3'd2;
                        codec_mshr_idx         <= mshr_free_idx;
                        codec_out_cnt          <= 5'd0;
                    end else if (req_is_gpu512 && !host_req_wr) begin
                        // GPU / Legacy 512B compressed read -> look up btt512 or HBM tag
                        btt_hit_v = 1'b0; btt_hit_i = 4'd0;
                        for (k = 15; k >= 0; k = k - 1) begin
                            if (btt512_v[k] && (btt512_blk[k] == host_req_blk_addr)) begin
                                btt_hit_v = 1'b1; btt_hit_i = k[3:0];
                            end
                        end
                        m_kind[mshr_free_idx] <= MK_GPU_COMP_RD;
                        if (btt_hit_v) begin
                            stat_mtc_hits           <= stat_mtc_hits + 16'd1;
                            m_mtc_hit[mshr_free_idx]<= 1'b1;
                            m_slab[mshr_free_idx]   <= btt512_slab[btt_hit_i];
                            m_off[mshr_free_idx]    <= btt512_off[btt_hit_i];
                            m_sub_b[mshr_free_idx]  <= btt512_b[btt_hit_i];
                            m_state[mshr_free_idx]  <= MS_COMP_HBM_CMD;
                        end else begin
                            stat_mtc_misses         <= stat_mtc_misses + 16'd1;
                            m_slab[mshr_free_idx]   <= cfg_slab_base_id;
                            m_off[mshr_free_idx]    <= host_req_blk_addr[10:0];
                            m_sub_b[mshr_free_idx]  <= gpu_req_comp_b;
                            m_state[mshr_free_idx]  <= MS_COMP_HBM_CMD;
                        end
                    end else begin
                        // CPU Q4_64T_512B Miss -> start with 16KB MTC tag check!
                        // DATA-R2-02(b): collect real 2x256b host_wdata into buf_sram on Q4 write miss!
                        m_kind[mshr_free_idx]  <= MK_Q4_MISS;
                        m_state[mshr_free_idx] <= MS_MTC_RD_TAG;
                        if (host_req_wr) begin
                            wcol_active   <= 1'b1;
                            wcol_kind     <= 2'd2;
                            wcol_req_id   <= host_req_id;
                            wcol_mode     <= req_eff_mode;
                            wcol_mshr_idx <= mshr_free_idx;
                            wcol_rem      <= 8'd2;
                            wcol_idx      <= 8'd0;
                        end
                    end
                end
            end

            // =================================================================
            // D. Frontend Write-Beat Collector (Strictly Registered Outputs!)
            // =================================================================
            if (wcol_active && host_wdata_valid && host_wdata_ready) begin
                if (wcol_kind == 2'd0) begin
                    // 1-Cycle Parallel 512b DBC Write Hit!
                    if (wcol_idx == 8'd0) begin
                        wcol_b0  <= host_wdata;
                        wcol_idx <= 8'd1;
                    end else begin
                        dbc0_sram_ce          <= 1'b1;
                        dbc0_sram_we          <= 1'b1;
                        dbc0_sram_addr        <= {wcol_dbc_ent, wcol_subl};
                        dbc0_data_wdata       <= wcol_b0;
                        dbc1_sram_ce          <= 1'b1;
                        dbc1_sram_we          <= 1'b1;
                        dbc1_sram_addr        <= {wcol_dbc_ent, wcol_subl};
                        dbc1_data_wdata       <= host_wdata;
                        dbc_d[wcol_dbc_ent]   <= 1'b1;
                        wcol_active           <= 1'b0;
                        rp_v[1]               <= 1'b1;
                        rp_pkt[1]             <= pack_resp(
                            wcol_req_id, 1'b1, wcol_mode,
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                            1'b1, 3'd4, 1'b1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                    end
                end else if (wcol_kind == 2'd1) begin
                    // Registered HBM write stream for HUM PT / 1w_64B
                    hbm_wdata_valid <= 1'b1;
                    hbm_wdata       <= host_wdata;
                    hbm_wdata_last  <= (wcol_rem == 8'd1);
                    if (wcol_rem == 8'd1) begin
                        wcol_active               <= 1'b0;
                        hum_valid[wcol_hum_idx]   <= 1'b0;
                        rp_v[1]                   <= 1'b1;
                        rp_pkt[1]                 <= pack_resp(
                            wcol_req_id, 1'b1, wcol_mode,
                            wcol_is_pt, 1'b0, 1'b0, 1'b0, 1'b0, hum_bursts[wcol_hum_idx],
                            wcol_is_1w, (wcol_is_pt ? 3'd5 : (wcol_is_1w ? 3'd1 : 3'd0)),
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        if (wcol_is_1w && (wcol_chunk <= 5'd1)) begin
                            rf_acc_en_q  <= 1'b1;
                            rf_acc_ch_q  <= wcol_chunk[0];
                            rf_acc_lat_q <= 12'd16;
                            rf_acc_hbm_q <= 12'd2;
                            rf_acc_bkr_q <= 8'd0;
                            rf_acc_bkw_q <= 8'd0;
                        end
                    end else begin
                        wcol_rem <= wcol_rem - 8'd1;
                        wcol_idx <= wcol_idx + 8'd1;
                    end
                end else if (wcol_kind == 2'd2) begin
                    // DATA-R2-02(b): Store real 2x256b host_wdata for Q4 write miss in BeatBuf[0..63]!
                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b1;
                    buf_sram_addr  <= {2'b00, wcol_mshr_idx, wcol_idx[0]};
                    buf_sram_wdata <= host_wdata;
                    if (wcol_rem == 8'd1) begin
                        wcol_active <= 1'b0;
                    end else begin
                        wcol_rem <= wcol_rem - 8'd1;
                        wcol_idx <= wcol_idx + 8'd1;
                    end
                end else if (wcol_kind == 2'd3) begin
                    // GPU / Legacy 512B Write -> Registered codec_in_data!
                    codec_in_valid <= 1'b1;
                    codec_in_data  <= host_wdata;
                    if (wcol_rem == 8'd1) begin
                        wcol_active     <= 1'b0;
                        codec_out_ready <= 1'b1;
                    end else begin
                        wcol_rem <= wcol_rem - 8'd1;
                        wcol_idx <= wcol_idx + 8'd1;
                    end
                end
            end

            // =================================================================
            // E. Secondary Coalesced Waiter Drain (Serves from DBC on 1-Cycle Hit!)
            //    BUG-R2-10 fix: never collide with Block C fe_doing_dbc_rd or DBC fill/WB!
            // =================================================================
            if (coal_has_rdy && (dbc_rd_pend == 2'd0) && !fe_host_rdata_busy &&
                !dbc_port_wr_busy && !fe_doing_dbc_rd && !dbc0_sram_ce) begin
                coal_valid[coal_rdy_idx] <= 1'b0;
                coal_ready[coal_rdy_idx] <= 1'b0;
                dbc0_sram_ce   <= 1'b1;
                dbc0_sram_we   <= 1'b0;
                dbc0_sram_addr <= {coal_dbc_ent[coal_rdy_idx], coal_subline[coal_rdy_idx]};
                dbc1_sram_ce   <= 1'b1;
                dbc1_sram_we   <= 1'b0;
                dbc1_sram_addr <= {coal_dbc_ent[coal_rdy_idx], coal_subline[coal_rdy_idx]};
                dbc_rd_pend    <= 2'd1;
                dbc_rd_id      <= coal_req_id[coal_rdy_idx];
                dbc_rd_mode    <= coal_mode[coal_rdy_idx];
                dbc_rd_coal    <= 1'b1;
                dbc_rd_entry   <= coal_dbc_ent[coal_rdy_idx];
                dbc_rd_subl    <= coal_subline[coal_rdy_idx];
            end

            // =================================================================
            // F. MTC 16KB SRAM 2-Cycle Sync Read Pipe for MSHRs
            // =================================================================
            if (mtc_dat_mshr_v == 2'd1) begin
                mtc_dat_mshr_v <= 2'd2;
            end else if (mtc_dat_mshr_v == 2'd2) begin
                mtc_dat_mshr_v <= 2'd0;
                m_page_res[mtc_dat_mshr_i]  <= 1'b1;
                m_slab[mtc_dat_mshr_i]      <= mtc_data_rdata[45:32];
                m_off[mtc_dat_mshr_i]       <= mtc_data_rdata[56:46];
                m_sub_b[mtc_dat_mshr_i]     <= (mtc_data_rdata[84:80] == 5'd0) ? 5'd6 :
                                               (mtc_data_rdata[84:80] > 5'd16) ? 5'd16 : mtc_data_rdata[84:80];
                if (mtc_data_rdata[17:16] == WAY_COMP) begin
                    m_kind[mtc_dat_mshr_i]  <= MK_Q4_COMP_RD;
                    m_state[mtc_dat_mshr_i] <= MS_COMP_HBM_CMD;
                end else if (mtc_data_rdata[17:16] == WAY_UNCOMP) begin
                    m_kind[mtc_dat_mshr_i]  <= MK_DIRECT_HBM;
                    m_state[mtc_dat_mshr_i] <= MS_COMP_HBM_CMD;
                end else begin
                    m_state[mtc_dat_mshr_i] <= MS_MBPF_RD;
                end
            end else if (mtc_tag_mshr_v == 2'd1) begin
                mtc_tag_mshr_v <= 2'd2;
            end else if (mtc_tag_mshr_v == 2'd2) begin
                mtc_tag_mshr_v <= 2'd0;
                if (mtc_any_hit) begin
                    stat_mtc_hits              <= stat_mtc_hits + 16'd1;
                    m_mtc_hit[mtc_tag_mshr_i]  <= 1'b1;
                    mtc_plru[m_blk[mtc_tag_mshr_i][9:3]] <= next_plru(mtc_plru[m_blk[mtc_tag_mshr_i][9:3]], mtc_hit_w);
                    mtc_sram_ce                <= 1'b1;
                    mtc_sram_we                <= 1'b0;
                    mtc_sram_addr              <= {m_blk[mtc_tag_mshr_i][9:3], mtc_hit_w};
                    mtc_dat_mshr_v             <= 2'd1;
                    mtc_dat_mshr_i             <= mtc_tag_mshr_i;
                end else begin
                    stat_mtc_misses            <= stat_mtc_misses + 16'd1;
                    stat_tag_probes            <= stat_tag_probes + 16'd1;
                    m_mtc_hit[mtc_tag_mshr_i]  <= 1'b0;
                    m_state[mtc_tag_mshr_i]    <= MS_TAG_HASH_CMD;
                end
            end else if (sel_mtc_v && !mtc_sram_ce) begin
                mtc_sram_ce        <= 1'b1;
                mtc_sram_we        <= 1'b0;
                mtc_sram_addr      <= {m_blk[sel_mtc_i][9:3], 2'b00};
                mtc_tag_mshr_v     <= 2'd1;
                mtc_tag_mshr_i     <= sel_mtc_i;
                m_state[sel_mtc_i] <= MS_MTC_RD_DAT;
            end

            // =================================================================
            // G. MBPF 2-Cycle Sync SRAM Read & Decide (BUG-10a/b + BUG-11a!)
            // =================================================================
            if (mbpf_age_active) begin
                mbpf_sram_ce    <= 1'b1;
                mbpf_sram_we    <= 1'b1;
                mbpf_sram_addr  <= mbpf_age_idx;
                mbpf_sram_wdata <= 2'd0;
                if (mbpf_age_idx == 11'd2047) begin
                    mbpf_age_active  <= 1'b0;
                    mbpf_age_pending <= 1'b0;
                end else begin
                    mbpf_age_idx <= mbpf_age_idx + 11'd1;
                end
            end else if (mbpf_rd_pend == 2'd1) begin
                mbpf_rd_pend <= 2'd2;
            end else if (mbpf_rd_pend == 2'd2) begin
                mbpf_rd_pend    <= 2'd0;
                tmp_mbpf_cnt    = mbpf_sram_rdata;
                tmp_is_k1_ldr   = (m_blk[mbpf_rd_mshr][4:0] == 5'd0);
                tmp_is_k4_ldr   = (m_blk[mbpf_rd_mshr][4:0] == 5'd1);
                tmp_mbpf_use_k4 = tmp_is_k4_ldr ? 1'b1 :
                                  tmp_is_k1_ldr ? 1'b0 : (stat_psel_k >= 10'd512);

                mbpf_sram_ce    <= 1'b1;
                mbpf_sram_we    <= 1'b1;
                mbpf_sram_addr  <= {m_chunk[mbpf_rd_mshr][2:0], m_blk[mbpf_rd_mshr][7:0]};
                // BUG-11a baked in: reset 3 -> 0 on promotion!
                mbpf_sram_wdata <= (tmp_mbpf_cnt == 2'd3) ? 2'd0 : (tmp_mbpf_cnt + 2'd1);

                // BUG-10a baked in: K=4 leader subtracts -1 on 64B bypass, -8 on 512B promote!
                if (tmp_is_k1_ldr) begin
                    stat_psel_k <= (stat_psel_k <= 10'd1015) ? (stat_psel_k + 10'd8) : 10'd1023;
                end else if (tmp_is_k4_ldr) begin
                    if (tmp_mbpf_cnt < 2'd3)
                        stat_psel_k <= (stat_psel_k >= 10'd1) ? (stat_psel_k - 10'd1) : 10'd0;
                    else
                        stat_psel_k <= (stat_psel_k >= 10'd8) ? (stat_psel_k - 10'd8) : 10'd0;
                end

                // BUG-10b baked in: 64B bypass NEVER gated by dc_set_pressure!
                if (tmp_mbpf_use_k4 && (tmp_mbpf_cnt < 2'd3)) begin
                    m_mbpf_byp[mbpf_rd_mshr] <= 1'b1;
                    m_state[mbpf_rd_mshr]    <= MS_BK_BYP_CMD;
                end else if (!m_page_res[mbpf_rd_mshr] && (m_mode[mbpf_rd_mshr] == DC_Q4_512B)) begin
                    // BUG-10c baked in: read 1-burst set-summary header (+68) on page miss!
                    m_mbpf_byp[mbpf_rd_mshr] <= 1'b0;
                    m_state[mbpf_rd_mshr]    <= MS_SETHDR_CMD;
                end else begin
                    m_mbpf_byp[mbpf_rd_mshr] <= 1'b0;
                    m_state[mbpf_rd_mshr]    <= (m_mode[mbpf_rd_mshr] == DC_1W_64B) ? MS_BK_BYP_CMD : MS_BK_PROM_CMD;
                end
            end else if (sel_mbpf_v) begin
                mbpf_sram_ce   <= 1'b1;
                mbpf_sram_we   <= 1'b0;
                mbpf_sram_addr <= {m_chunk[sel_mbpf_i][2:0], m_blk[sel_mbpf_i][7:0]};
                mbpf_rd_pend   <= 2'd1;
                mbpf_rd_mshr   <= sel_mbpf_i;
            end else if (mbpf_age_pending && (mshr_occ_c == 6'd0)) begin
                mbpf_age_active <= 1'b1;
                mbpf_age_idx    <= 11'd0;
            end

            // =================================================================
            // H. HBM3E Command Arbiter (Priority: 1. HUM -> 2. MSHR -> 3. VBQ/Drain/Compact)
            // =================================================================
            if (!hbm_cmd_valid) begin
                // Priority 1: Fast Hit-Under-Miss Direct HBM (WAY_UNCOMP / 1w_64B / PT!)
                if (sel_hum_cmd_v) begin
                    hbm_cmd_valid          <= 1'b1;
                    hbm_cmd_wr             <= hum_wr[sel_hum_cmd_i];
                    hbm_cmd_is_tag         <= 1'b0;
                    hbm_cmd_id             <= {4'b1000, sel_hum_cmd_i}; // IDs 32..35 = HUM!
                    hbm_cmd_addr           <= hum_hbm_addr[sel_hum_cmd_i];
                    hbm_cmd_bursts         <= hum_bursts[sel_hum_cmd_i];
                    hum_state[sel_hum_cmd_i] <= 2'd1;
                end
                // Priority 1b: 1w_64B+SD Promoted 2-Burst HBM3E Install (BUG-R2-02!)
                else if ((inst1w_st == 3'd1) && !hbm_wr_chan_busy) begin
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= 6'd39;
                    hbm_cmd_addr   <= inst1w_addr;
                    hbm_cmd_bursts <= 8'd2;
                    inst1w_st      <= 3'd2;
                end
                // Priority 1c: GPU/Legacy 512B MSHR Compressed Write CMD (BUG-R2-12 centralized!)
                else if ((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1) begin
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= {1'b0, hbm_wr_mshr};
                    hbm_cmd_addr   <= hbm_wr_cmd_addr;
                    hbm_cmd_bursts <= hbm_wr_rem;
                    hbm_wr_owner   <= 2'd2;
                end
                // Priority 2: Non-Blocking MSHR Tag Probe / SetHdr / Comp Read / Fill
                else if (sel_hbm_v) begin
                    tmp_set_idx = {m_chunk[sel_hbm_i][2:0], m_blk[sel_hbm_i][10:3]};
                    if (m_state[sel_hbm_i] == MS_TAG_HASH_CMD) begin
                        // BUG-11b baked in: 128-burst (<<7) Q4 set stride!
                        hbm_cmd_valid          <= 1'b1;
                        hbm_cmd_wr             <= 1'b0;
                        hbm_cmd_is_tag         <= 1'b1;
                        hbm_cmd_id             <= {1'b0, sel_hbm_i};
                        hbm_cmd_addr           <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd0};
                        hbm_cmd_bursts         <= 8'd4;
                        m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd4;
                        m_beat_cnt[sel_hbm_i]  <= 5'd0;
                        m_state[sel_hbm_i]     <= MS_TAG_HASH_WAIT;
                    end else if (m_state[sel_hbm_i] == MS_TAG_DESC_CMD) begin
                        // Single-adder flattened +4 + way6 (0 carry past bit 6!)
                        tmp_way6               = m_hash_way[sel_hbm_i];
                        hbm_cmd_valid          <= 1'b1;
                        hbm_cmd_wr             <= 1'b0;
                        hbm_cmd_is_tag         <= 1'b1;
                        hbm_cmd_id             <= {1'b0, sel_hbm_i};
                        hbm_cmd_addr           <= cfg_btt_base_burst + {7'd0, tmp_set_idx, ({1'b0, tmp_way6} + 7'd4)};
                        hbm_cmd_bursts         <= 8'd1;
                        m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd1;
                        m_state[sel_hbm_i]     <= MS_TAG_DESC_WAIT;
                    end else if (m_state[sel_hbm_i] == MS_SETHDR_CMD) begin
                        // BUG-10c baked in: 1-burst set summary header at +68!
                        hbm_cmd_valid          <= 1'b1;
                        hbm_cmd_wr             <= 1'b0;
                        hbm_cmd_is_tag         <= 1'b1;
                        hbm_cmd_id             <= {1'b0, sel_hbm_i};
                        hbm_cmd_addr           <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd68};
                        hbm_cmd_bursts         <= 8'd1;
                        m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd1;
                        m_state[sel_hbm_i]     <= MS_SETHDR_WAIT;
                    end else if (m_state[sel_hbm_i] == MS_COMP_HBM_CMD) begin
                        if (m_kind[sel_hbm_i] == MK_DIRECT_HBM) begin
                            if (!m_wr[sel_hbm_i] || !hbm_wr_chan_busy) begin
                                hbm_cmd_valid          <= 1'b1;
                                hbm_cmd_wr             <= m_wr[sel_hbm_i];
                                hbm_cmd_is_tag         <= 1'b0;
                                hbm_cmd_id             <= {1'b0, sel_hbm_i};
                                hbm_cmd_addr           <= {m_slab[sel_hbm_i], m_off[sel_hbm_i]} +
                                                          {19'd0, m_blk[sel_hbm_i][2:0], m_subline[sel_hbm_i], 1'b0};
                                hbm_cmd_bursts         <= 8'd2;
                                m_hbm_b_acc[sel_hbm_i] <= m_hbm_b_acc[sel_hbm_i] + 6'd2;
                                m_beat_cnt[sel_hbm_i]  <= 5'd0;
                                m_state[sel_hbm_i]     <= MS_COMP_DEC_WAIT;
                                // BUG-R2-07 + DATA-R2-02(b) fix: stream real 2x256b host_wdata from BeatBuf!
                                if (m_wr[sel_hbm_i]) begin
                                    hbm_wr_owner    <= 2'd3;
                                    hbm_wr_mshr     <= sel_hbm_i;
                                    hbm_wr_rem      <= 8'd2;
                                    hbm_wr_idx      <= 8'd0;
                                    hbm_wr_buf_pref <= 2'd2;
                                end
                            end
                        end else if ((codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && !fe_taking_codec &&
                                     (!m_wr[sel_hbm_all_i] || !dbc_ov_pend_v)) begin
                            // Foreground WAY_COMP / GPU 512B compressed read -> Codec decode!
                            // Uses hoisted sel_hbm_all_* (identical to sel_hbm_i when !fe_taking_codec; 0 $mem2reg_rd!)
                            if (sel_hbm_all_vic_busy) begin
                                // Wait cleanly until VBQ/overlay/in-flight fill releases sel_hbm_dbc_e
                            end else if (sel_hbm_all_vic_dirty) begin
                                if (vbq_has_free && !vbq_do_sethdr) begin
                                    vbq_valid[vbq_free_idx] <= 1'b1;
                                    dbc_v[sel_hbm_dbc_e]    <= 1'b0;
                                    dbc_d[sel_hbm_dbc_e]    <= 1'b0;
                                end
                            end else begin
                                m_dbc_entry[sel_hbm_all_i] <= sel_hbm_dbc_e;
                                dbc_plru[sel_hbm_all_set]  <= next_plru(dbc_plru[sel_hbm_all_set], sel_hbm_dbc_w);

                                hbm_cmd_valid              <= 1'b1;
                                hbm_cmd_wr                 <= 1'b0;
                                hbm_cmd_is_tag             <= 1'b0;
                                hbm_cmd_id                 <= {1'b0, sel_hbm_all_i};
                                hbm_cmd_addr               <= {m_slab[sel_hbm_all_i], m_off[sel_hbm_all_i]};
                                hbm_cmd_bursts             <= {3'd0, m_sub_b[sel_hbm_all_i]};
                                m_hbm_b_acc[sel_hbm_all_i] <= m_hbm_b_acc[sel_hbm_all_i] + {1'b0, m_sub_b[sel_hbm_all_i]};

                                // Arm Codec Decode (Priority 1)
                                codec_clk_en               <= 1'b1;
                                codec_cmd_valid            <= 1'b1;
                                codec_cmd_enc              <= 1'b0;
                                codec_in_bursts            <= {3'd0, m_sub_b[sel_hbm_all_i]};
                                codec_out_ready            <= 1'b1;
                                codec_owner                <= 3'd1;
                                codec_mshr_idx             <= sel_hbm_all_i;
                                codec_in_cnt               <= 5'd0;
                                codec_in_tot               <= m_sub_b[sel_hbm_all_i];
                                codec_out_cnt              <= 5'd0;
                                codec_cwf_sent_q           <= 1'b0;
                                m_state[sel_hbm_all_i]     <= MS_COMP_DEC_WAIT;
                            end
                        end
                    end
                end
                // Priority 3: Background VBQ / K=16 Compaction / Staggered Chunk Drain
                // (BUG-R2-12: ALL HBM commands centralized exclusively in Block H!)
                else if ((zc_st == 3'd4) && !hbm_wr_chan_busy) begin
                    // Compaction destination HBM write CMD
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= 6'd38;
                    hbm_cmd_addr   <= {zc_dst_slab_q, zc_dst_off_q};
                    hbm_cmd_bursts <= {3'd0, zc_bursts};
                    zc_rd_pipe     <= 2'd2;
                    zc_st          <= 3'd2;
                end else if ((zc_st == 3'd5) && !hbm_wr_chan_busy) begin
                    // Compaction atomic tag update HBM write CMD
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_is_tag <= 1'b1;
                    hbm_cmd_id     <= 6'd38;
                    hbm_cmd_addr   <= cfg_btt_base_burst + {8'd0, zc_backptr_q[31:15]};
                    hbm_cmd_bursts <= 8'd1;
                    zc_st          <= 3'd3;
                end else if ((vbq_state == 4'd7) && !hbm_wr_chan_busy) begin
                    // Background VBQ Lazy-Compress HBM write CMD
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= 6'd36;
                    hbm_cmd_addr   <= {next_free_slab_id, last_alloc_off};
                    hbm_cmd_bursts <= vbq_comp_b;
                    vbq_rd_pipe    <= 2'd2;
                    vbq_state      <= 4'd3;
                end else if (drain_active && (drain_st == 4'd7) &&
                             (codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && !fe_taking_codec) begin
                    // Staggered Chunk Drain dirty WAY_COMP decode HBM read + Codec CMD
                    hbm_cmd_valid   <= 1'b1;
                    hbm_cmd_wr      <= 1'b0;
                    hbm_cmd_is_tag  <= 1'b0;
                    hbm_cmd_id      <= 6'd37;
                    hbm_cmd_addr    <= {drain_tag_buf[45:32], drain_tag_buf[56:46]};
                    hbm_cmd_bursts  <= {3'd0, drain_sub_b};
                    codec_clk_en    <= 1'b1;
                    codec_cmd_valid <= 1'b1;
                    codec_cmd_enc   <= 1'b0;
                    codec_in_bursts <= {3'd0, drain_sub_b};
                    codec_out_ready <= 1'b1;
                    codec_owner     <= 3'd4;
                    codec_in_cnt    <= 5'd0;
                    codec_out_cnt   <= 5'd0;
                    drain_st        <= 4'd2;
                end else if (drain_active && (drain_st == 4'd3)) begin
                    // DATA-R2-02(c): Staggered Chunk Drain dirty WAY_UNCOMP real 2-burst HBM read -> BeatBuf!
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b0;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= 6'd37;
                    hbm_cmd_addr   <= {drain_tag_buf[45:32], drain_tag_buf[56:46]};
                    hbm_cmd_bursts <= 8'd2;
                    drain_beat     <= 5'd0;
                    drain_st       <= 4'd8;
                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (mshr_occ_c == 6'd0)) begin
                    compact_interlock_active <= 1'b1;
                    zc_bursts      <= {1'b0, compact_2to1_cls} + 5'd1;
                    zc_dst_slab_q  <= compact_dst_slab;
                    zc_dst_off_q   <= compact_dst_off;
                    zc_beat        <= 5'd0;
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b0;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= 6'd38; // ID 38 = compaction
                    hbm_cmd_addr   <= {compact_src_slab, compact_src_off};
                    hbm_cmd_bursts <= {4'd0, compact_2to1_cls} + 8'd1;
                    zc_st          <= 3'd1;
                end else if ((vbq_state == 4'd0) && (inst1w_st == 3'd0) && vbq_has_work) begin
                    if ((vbq_kind[vbq_work_idx] == 2'd0) && !hbm_wr_chan_busy) begin
                        // Dirty DBC Victim -> HBM3E 16-burst writeback (DATA-R2-01b: 2-cyc sync DBC read!)
                        vbq_cur        <= vbq_work_idx;
                        vbq_beat       <= 5'd0;
                        vbq_rd_pipe    <= 2'd2;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_is_tag <= 1'b0;
                        hbm_cmd_id     <= 6'd36;
                        hbm_cmd_addr   <= vbq_hbm_addr[vbq_work_idx];
                        hbm_cmd_bursts <= 8'd16;
                        vbq_state      <= 4'd1;
                    end else if ((vbq_kind[vbq_work_idx] == 2'd1) && (codec_owner == 3'd0) && !codec_cmd_valid && !c_skid_v && !fe_taking_codec) begin
                        // Background Lazy-Victim Compress: HBM read 16 bursts -> Codec encode!
                        vbq_cur         <= vbq_work_idx;
                        vbq_beat        <= 5'd0;
                        hbm_cmd_valid   <= 1'b1;
                        hbm_cmd_wr      <= 1'b0;
                        hbm_cmd_is_tag  <= 1'b0;
                        hbm_cmd_id      <= 6'd36;
                        hbm_cmd_addr    <= {vbq_slab[vbq_work_idx], vbq_off[vbq_work_idx]};
                        hbm_cmd_bursts  <= 8'd16;
                        codec_clk_en    <= 1'b1;
                        codec_cmd_valid <= 1'b1;
                        codec_cmd_enc   <= 1'b1;
                        codec_in_bursts <= 8'd16;
                        codec_out_ready <= 1'b1;
                        codec_owner     <= 3'd3;
                        codec_vbq_idx   <= vbq_work_idx;
                        codec_in_cnt    <= 5'd0;
                        codec_in_tot    <= 5'd16;
                        codec_out_cnt   <= 5'd0;
                        vbq_state       <= 4'd2;
                    end else if (vbq_kind[vbq_work_idx] == 2'd2) begin
                        // DATA-R2-02(c): Incomp/Stale victim -> real 2-burst HBM read into BeatBuf -> backing WB (0 codec!)
                        vbq_cur        <= vbq_work_idx;
                        vbq_beat       <= 5'd0;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b0;
                        hbm_cmd_is_tag <= 1'b0;
                        hbm_cmd_id     <= 6'd36;
                        hbm_cmd_addr   <= {vbq_slab[vbq_work_idx], vbq_off[vbq_work_idx]};
                        hbm_cmd_bursts <= 8'd2;
                        vbq_state      <= 4'd4;
                    end
                end else if (cfg_dramcache_en && !cfg_gpu_flat_mode && drain_active && (drain_st == 4'd0)) begin
                    // BUG-13b baked in: exact <<7 + 4 descriptor stride!
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b0;
                    hbm_cmd_is_tag <= 1'b1;
                    hbm_cmd_id     <= 6'd37; // ID 37 = chunk drain
                    hbm_cmd_addr   <= cfg_btt_base_burst + {7'd0, drain_chunk_id[2:0], drain_walk_idx, 7'd4};
                    hbm_cmd_bursts <= 8'd1;
                    drain_st       <= 4'd1;
                end else if (cfg_dramcache_en && !cfg_gpu_flat_mode && !drain_active &&
                             drain_cand_found && (dwell_acc_cnt >= eff_dwell_thresh)) begin
                    drain_active                       <= 1'b1;
                    drain_chunk_id                     <= drain_cand_ch;
                    stat_chunk_draining[drain_cand_ch] <= 1'b1;
                    drain_walk_idx                     <= 8'd0;
                    dwell_acc_cnt                      <= 16'd0;
                    drain_st                           <= 4'd0;
                end
            end

            // =================================================================
            // I. Backing-Store (DDR5 / CXL 3.0) Non-Blocking Command Arbiter
            // =================================================================
            if (!bk_cmd_valid) begin
                if (sel_bk_v) begin
                    if (m_state[sel_bk_i] == MS_BK_BYP_CMD) begin
                        if (!m_wr[sel_bk_i] || !bk_wr_chan_busy) begin
                            // 64B (2-burst) MBPF bypass or 1w_64B miss
                            bk_cmd_valid  <= 1'b1;
                            bk_cmd_wr     <= m_wr[sel_bk_i];
                            bk_cmd_bypass <= m_mbpf_byp[sel_bk_i];
                            bk_cmd_drain  <= 1'b0;
                            bk_cmd_cwf    <= 1'b0;
                            bk_cmd_id     <= sel_bk_i;
                            bk_cmd_addr   <= {m_ext_tag[sel_bk_i][7:0], m_blk[sel_bk_i], m_subline[sel_bk_i]};
                            bk_cmd_bursts <= 5'd2;
                            m_beat_cnt[sel_bk_i] <= 5'd0;
                            if (m_wr[sel_bk_i]) begin
                                // BUG-R2-08 + DATA-R2-02(b) fix: stream real 2x256b host_wdata from BeatBuf!
                                m_bk_w_acc[sel_bk_i] <= m_bk_w_acc[sel_bk_i] + 5'd2;
                                bk_wr_owner          <= 2'd1;
                                bk_wr_mshr           <= sel_bk_i;
                                bk_wr_rem            <= 5'd2;
                                bk_wr_idx            <= 5'd0;
                                bk_wr_buf_pref       <= 2'd2;
                            end else begin
                                m_bk_r_acc[sel_bk_i] <= m_bk_r_acc[sel_bk_i] + 5'd2;
                            end
                            m_state[sel_bk_i] <= MS_BK_BYP_WAIT;
                        end
                    end else if (m_state[sel_bk_i] == MS_BK_PROM_CMD) begin
                        // 512B (16-burst) Critical-Word-First (CWF) promotion!
                        // DATA-R2-03: Never overwrite dirty or in-flight VBQ DBC entry!
                        if (sel_bk_vic_busy) begin
                            // Wait cleanly until VBQ/overlay/in-flight fill releases sel_bk_dbc_e
                        end else if (sel_bk_vic_dirty) begin
                            if (vbq_has_free && !vbq_do_sethdr && !vbq_do_dbc_wb_hbm) begin
                                vbq_valid[vbq_free_idx] <= 1'b1;
                                dbc_v[sel_bk_dbc_e]     <= 1'b0;
                                dbc_d[sel_bk_dbc_e]     <= 1'b0;
                            end
                        end else begin
                            m_dbc_entry[sel_bk_i] <= sel_bk_dbc_e;
                            dbc_plru[sel_bk_set]  <= next_plru(dbc_plru[sel_bk_set], sel_bk_dbc_w);
                            bk_cmd_valid  <= 1'b1;
                            bk_cmd_wr     <= 1'b0;
                            bk_cmd_bypass <= 1'b0;
                            bk_cmd_drain  <= 1'b0;
                            bk_cmd_cwf    <= 1'b1; // Serve requested 64B subline on beats 0..1 FIRST!
                            bk_cmd_id     <= sel_bk_i;
                            bk_cmd_addr   <= {m_ext_tag[sel_bk_i][7:0], m_blk[sel_bk_i], m_subline[sel_bk_i]};
                            bk_cmd_bursts <= 5'd16;
                            m_beat_cnt[sel_bk_i] <= 5'd0;
                            m_bk_r_acc[sel_bk_i] <= m_bk_r_acc[sel_bk_i] + 5'd16;
                            m_state[sel_bk_i]    <= MS_BK_PROM_WAIT;
                        end
                    end
                end else if ((vbq_state == 4'd5) && !bk_wr_chan_busy) begin
                    // Background Incomp/Stale Victim dirty WB to backing store (real BeatBuf data!)
                    bk_cmd_valid  <= 1'b1;
                    bk_cmd_wr     <= 1'b1;
                    bk_cmd_bypass <= 1'b0;
                    bk_cmd_drain  <= 1'b0;
                    bk_cmd_cwf    <= 1'b0;
                    bk_cmd_id     <= 5'd0;
                    bk_cmd_addr   <= {8'd0, vbq_blk[vbq_cur], 3'd0};
                    bk_cmd_bursts <= 5'd2;
                    vbq_beat      <= 5'd0;
                    vbq_rd_pipe   <= 2'd2;
                    vbq_state     <= 4'd6;
                end else if (drain_active && (drain_st == 4'd4) && !bk_wr_chan_busy) begin
                    // Staggered Chunk Drain backing WB (dedicated drain FSM, real BeatBuf data!)
                    bk_cmd_valid  <= 1'b1;
                    bk_cmd_wr     <= 1'b1;
                    bk_cmd_bypass <= 1'b0;
                    bk_cmd_drain  <= 1'b1;
                    bk_cmd_cwf    <= 1'b0;
                    bk_cmd_id     <= 5'd0;
                    bk_cmd_addr   <= {11'd0, drain_chunk_id, drain_walk_idx, 8'd0};
                    bk_cmd_bursts <= 5'd2;
                    drain_beat    <= 5'd0;
                    drain_rd_pipe <= 2'd2;
                    drain_st      <= 4'd6;
                end
            end

            // =================================================================
            // J. HBM Read Data Demux (HUM + MSHRs + VBQ + Drain + Compaction!)
            // =================================================================
            if (hbm_rdata_valid && hbm_rdata_ready) begin
                // ---- J1: Fast HUM Direct Read Return (PT / 1w_64B!) ----
                if (hbm_id_is_hum && hum_valid[hbm_hum_i]) begin
                    if (hum_is_1w[hbm_hum_i] && (hum_1w_miss[hbm_hum_i] || (!hbm_inline_tag_hit && (hum_rem[hbm_hum_i] == 8'd2)))) begin
                        // 1w_64B inline-ECC tag miss -> drain beat 2 cleanly, then promote to MSHR!
                        hum_1w_miss[hbm_hum_i] <= 1'b1;
                        if (hum_rem[hbm_hum_i] == 8'd1) begin
                            hum_valid[hbm_hum_i]   <= 1'b0;
                            hum_1w_miss[hbm_hum_i] <= 1'b0;
                            if (mshr_has_free) begin
                                m_valid[mshr_free_idx]     <= 1'b1;
                                m_kind[mshr_free_idx]      <= MK_1W_HIT_OR_MIS;
                                m_state[mshr_free_idx]     <= MS_MBPF_RD;
                                m_hbm_b_acc[mshr_free_idx] <= 6'd2;
                                m_bk_r_acc[mshr_free_idx]  <= 5'd0;
                                m_bk_w_acc[mshr_free_idx]  <= 5'd0;
                                m_page_res[mshr_free_idx]  <= 1'b0;
                                m_mtc_hit[mshr_free_idx]   <= 1'b0;
                                m_beat_cnt[mshr_free_idx]  <= 5'd0;
                            end
                        end else begin
                            hum_rem[hbm_hum_i] <= hum_rem[hbm_hum_i] - 8'd1;
                        end
                    end else begin
                        // Registered 256b host_rdata output (0 comb feedthrough!)
                        host_rdata_valid <= 1'b1;
                        host_rdata       <= hbm_rdata;
                        host_rdata_last  <= (hum_rem[hbm_hum_i] == 8'd1);
                        host_rdata_id    <= hum_req_id[hbm_hum_i];
                        if (hum_rem[hbm_hum_i] == 8'd1) begin
                            hum_valid[hbm_hum_i]  <= 1'b0;
                            stat_hum_hits         <= stat_hum_hits + 16'd1;
                            rp_v[2]               <= 1'b1;
                            rp_pkt[2]             <= pack_resp(
                                hum_req_id[hbm_hum_i], 1'b0, hum_mode[hbm_hum_i],
                                hum_is_pt[hbm_hum_i], 1'b0, hum_mtc_hit[hbm_hum_i],
                                1'b0, 1'b0, hum_bursts[hbm_hum_i],
                                hum_is_1w[hbm_hum_i],
                                (hum_is_pt[hbm_hum_i] ? 3'd5 : (hum_is_1w[hbm_hum_i] ? 3'd1 : 3'd0)),
                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                            if (hum_is_1w[hbm_hum_i] && (hum_chunk[hbm_hum_i] <= 5'd1)) begin
                                rf_acc_en_q  <= 1'b1;
                                rf_acc_ch_q  <= hum_chunk[hbm_hum_i][0];
                                rf_acc_lat_q <= 12'd16;
                                rf_acc_hbm_q <= 12'd2;
                                rf_acc_bkr_q <= 8'd0;
                                rf_acc_bkw_q <= 8'd0;
                            end
                        end else begin
                            hum_rem[hbm_hum_i] <= hum_rem[hbm_hum_i] - 8'd1;
                        end
                    end
                end
                // ---- J2: Non-Blocking MSHR HBM Returns ----
                else if (hbm_id_is_mshr && m_valid[hbm_mshr_i]) begin
                    case (m_state[hbm_mshr_i])
                        MS_TAG_HASH_WAIT: begin
                            if (beat_hash_hit && !m_hash_hit[hbm_mshr_i]) begin
                                m_hash_hit[hbm_mshr_i] <= 1'b1;
                                m_hash_way[hbm_mshr_i] <= {m_beat_cnt[hbm_mshr_i][1:0], beat_hash_slot};
                            end
                            if (m_beat_cnt[hbm_mshr_i] == 5'd3) begin
                                m_beat_cnt[hbm_mshr_i] <= 5'd0;
                                if (m_hash_hit[hbm_mshr_i] || beat_hash_hit) begin
                                    m_state[hbm_mshr_i] <= MS_TAG_DESC_CMD;
                                end else begin
                                    m_page_res[hbm_mshr_i] <= 1'b0;
                                    m_state[hbm_mshr_i]    <= MS_MBPF_RD;
                                end
                            end else begin
                                m_beat_cnt[hbm_mshr_i] <= m_beat_cnt[hbm_mshr_i] + 5'd1;
                            end
                        end

                        MS_TAG_DESC_WAIT: begin
                            m_page_res[hbm_mshr_i]   <= 1'b1;
                            m_slab[hbm_mshr_i]       <= hbm_rdata[45:32];
                            m_off[hbm_mshr_i]        <= hbm_rdata[56:46];
                            m_sub_b[hbm_mshr_i]      <= (hbm_rdata[84:80] == 5'd0) ? 5'd6 :
                                                        (hbm_rdata[84:80] > 5'd16) ? 5'd16 : hbm_rdata[84:80];

                            // Refill 16KB MTC entry cleanly
                            mtc_sram_ce    <= 1'b1;
                            mtc_sram_we    <= 1'b1;
                            mtc_sram_addr  <= {m_blk[hbm_mshr_i][9:3], plru_victim(mtc_plru[m_blk[hbm_mshr_i][9:3]])};
                            mtc_data_wdata <= hbm_rdata;
                            mtc_tag_wdata  <= {4{1'b1, 1'b0, 1'b1, m_ext_tag[hbm_mshr_i][3:0], m_blk[hbm_mshr_i][20:10]}};
                            mtc_tag_way_we <= (4'b0001 << plru_victim(mtc_plru[m_blk[hbm_mshr_i][9:3]]));

                            if (hbm_rdata[17:16] == WAY_ZERO) begin
                                // Zero way hit -> return 2 zero beats immediately!
                                m_valid[hbm_mshr_i] <= 1'b0;
                                m_state[hbm_mshr_i] <= MS_FREE;
                                host_rdata_valid    <= 1'b1;
                                host_rdata          <= 256'd0;
                                host_rdata_last     <= 1'b0;
                                host_rdata_id       <= m_req_id[hbm_mshr_i];
                                hrd_ser_v           <= 1'b1;
                                hrd_ser_d1          <= 256'd0;
                                hrd_ser_id          <= m_req_id[hbm_mshr_i];
                                hrd_ser_wr          <= m_wr[hbm_mshr_i];
                                hrd_ser_dbc_hit     <= 1'b0;
                                hrd_ser_zero_hit    <= 1'b1;
                                hrd_ser_coal        <= 1'b0;
                                hrd_ser_mode        <= m_mode[hbm_mshr_i];
                                hrd_ser_resp_pend   <= 1'b1;
                            end else if (hbm_rdata[17:16] == WAY_COMP) begin
                                m_kind[hbm_mshr_i]  <= MK_Q4_COMP_RD;
                                m_state[hbm_mshr_i] <= MS_COMP_HBM_CMD;
                            end else if (hbm_rdata[17:16] == WAY_UNCOMP) begin
                                m_kind[hbm_mshr_i]  <= MK_DIRECT_HBM;
                                m_state[hbm_mshr_i] <= MS_COMP_HBM_CMD;
                            end else begin
                                m_state[hbm_mshr_i] <= MS_MBPF_RD;
                            end
                        end

                        MS_SETHDR_WAIT: begin
                            // BUG-10c + Rev-2 Set Headroom: capture pressure & victim, enqueue VBQ asynchronously!
                            if (hbm_rdata[31] && vbq_has_free) begin
                                vbq_valid[vbq_free_idx] <= 1'b1;
                                // Invalidate victim MTC way immediately so MTC holds zero stale WAY_UNCOMP!
                                mtc_sram_ce    <= 1'b1;
                                mtc_sram_we    <= 1'b0;
                                mtc_sram_addr  <= {m_blk[hbm_mshr_i][9:3], 2'b00};
                                mtc_tag_wdata  <= 72'd0;
                                mtc_tag_way_we <= 4'b0001;
                            end
                            // Demand miss NEVER stalls behind background VBQ — launch CWF backing promote NOW!
                            m_state[hbm_mshr_i] <= MS_BK_PROM_CMD;
                        end

                        MS_COMP_DEC_WAIT: begin
                            if (m_kind[hbm_mshr_i] == MK_DIRECT_HBM) begin
                                host_rdata_valid <= 1'b1;
                                host_rdata       <= hbm_rdata;
                                host_rdata_last  <= (m_beat_cnt[hbm_mshr_i] == 5'd1);
                                host_rdata_id    <= m_req_id[hbm_mshr_i];
                                if (m_beat_cnt[hbm_mshr_i] == 5'd1) begin
                                    m_valid[hbm_mshr_i]   <= 1'b0;
                                    m_state[hbm_mshr_i]   <= MS_FREE;
                                    rp_v[2]               <= 1'b1;
                                    rp_pkt[2]             <= pack_resp(
                                        m_req_id[hbm_mshr_i], 1'b0, m_mode[hbm_mshr_i],
                                        1'b0, 1'b0, m_mtc_hit[hbm_mshr_i], 1'b0, 1'b0, 8'd2,
                                        1'b1, 3'd1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                                    if (m_chunk[hbm_mshr_i] <= 5'd1) begin
                                        rf_acc_en_q  <= 1'b1;
                                        rf_acc_ch_q  <= m_chunk[hbm_mshr_i][0];
                                        rf_acc_lat_q <= 12'd24;
                                        rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[hbm_mshr_i]};
                                        rf_acc_bkr_q <= {3'd0, m_bk_r_acc[hbm_mshr_i]};
                                        rf_acc_bkw_q <= {3'd0, m_bk_w_acc[hbm_mshr_i]};
                                    end
                                end else begin
                                    m_beat_cnt[hbm_mshr_i] <= 5'd1;
                                end
                            end else if ((codec_owner == 3'd1) && (codec_mshr_idx == hbm_mshr_i)) begin
                                // Stream compressed HBM bursts into registered codec_in_data!
                                codec_in_valid <= 1'b1;
                                codec_in_data  <= hbm_rdata;
                                codec_in_cnt   <= codec_in_cnt + 5'd1;
                            end
                        end

                        default: ;
                    endcase
                end
                // ---- J3: Background VBQ HBM Read (Lazy-Compress -> Codec / Incomp -> BeatBuf!) ----
                else if (hbm_id_is_vbq && (vbq_state == 4'd2) && (codec_owner == 3'd3)) begin
                    codec_in_valid <= 1'b1;
                    codec_in_data  <= hbm_rdata;
                    codec_in_cnt   <= codec_in_cnt + 5'd1;
                end else if (hbm_id_is_vbq && (vbq_state == 4'd4)) begin
                    // DATA-R2-02(c): Buffer real HBM incomp victim beats into BeatBuf {3'b100, beat}
                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b1;
                    buf_sram_addr  <= {3'b100, vbq_beat};
                    buf_sram_wdata <= hbm_rdata;
                    if (vbq_beat == 5'd1) begin
                        vbq_beat  <= 5'd0;
                        vbq_state <= 4'd5;
                    end else begin
                        vbq_beat <= vbq_beat + 5'd1;
                    end
                end
                // ---- J4: Staggered Chunk Drain HBM Read (BUG-13b clamped <=16!) ----
                else if (hbm_id_is_drn && drain_active) begin
                    if (drain_st == 4'd1) begin
                        drain_tag_buf <= hbm_rdata;
                        tmp_clamped_b = (hbm_rdata[84:80] == 5'd0) ? 5'd4 :
                                        (hbm_rdata[84:80] > 5'd16) ? 5'd16 : hbm_rdata[84:80];
                        drain_sub_b   <= tmp_clamped_b;
                        if ((hbm_rdata[15:8] != 8'd0) && (hbm_rdata[17:16] == WAY_COMP)) begin
                            // Dirty WAY_COMP -> queue decode CMD cleanly in Block H (BUG-R2-12!)
                            drain_st <= 4'd7;
                        end else if (hbm_rdata[15:8] != 8'd0) begin
                            // DATA-R2-02(c): Dirty WAY_UNCOMP -> read real HBM beats into BeatBuf via Block H!
                            drain_st <= 4'd3;
                        end else begin
                            // Clean descriptor -> advance walk
                            if (drain_walk_idx + 8'd1 >= eff_drain_max) begin
                                drain_st <= 4'd5;
                            end else begin
                                drain_walk_idx <= drain_walk_idx + 8'd1;
                                drain_st       <= 4'd0;
                            end
                        end
                    end else if (drain_st == 4'd2) begin
                        codec_in_valid <= 1'b1;
                        codec_in_data  <= hbm_rdata;
                        codec_in_cnt   <= codec_in_cnt + 5'd1;
                    end else if (drain_st == 4'd8) begin
                        // DATA-R2-02(c): Buffer real dirty WAY_UNCOMP HBM beats into BeatBuf {3'b101, beat}
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b1;
                        buf_sram_addr  <= {3'b101, drain_beat};
                        buf_sram_wdata <= hbm_rdata;
                        if (drain_beat == 5'd1) begin
                            drain_beat <= 5'd0;
                            drain_st   <= 4'd4;
                        end else begin
                            drain_beat <= drain_beat + 5'd1;
                        end
                    end
                end
                // ---- J5: K=16 zsmalloc 2-to-1 Compaction HBM Read (extract 4B back-ptr!) ----
                else if (hbm_id_is_zc && (zc_st == 3'd1)) begin
                    if (zc_beat == 5'd0) zc_backptr_q <= hbm_rdata[31:0];
                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b1;
                    buf_sram_addr  <= {3'b110, zc_beat};
                    buf_sram_wdata <= hbm_rdata;
                    if (zc_beat + 5'd1 >= zc_bursts) begin
                        zc_beat <= 5'd0;
                        zc_st   <= 3'd4; // Queue HBM dest write CMD in Block H (BUG-R2-12!)
                    end else begin
                        zc_beat <= zc_beat + 5'd1;
                    end
                end
            end

            // =================================================================
            // K. Backing-Store Read Data Demux (Non-Blocking CWF Beat-2 Serve!)
            // =================================================================
            if (bk_rdata_valid && bk_rdata_ready && m_valid[bk_rdata_id]) begin
                if (m_state[bk_rdata_id] == MS_BK_BYP_WAIT) begin
                    // 64B (2-beat) MBPF bypass or 1w_64B miss -> emit registered host_rdata!
                    host_rdata_valid <= 1'b1;
                    host_rdata       <= bk_rdata;
                    host_rdata_last  <= (m_beat_cnt[bk_rdata_id] == 5'd1) || bk_rdata_last;
                    host_rdata_id    <= m_req_id[bk_rdata_id];
                    if ((m_beat_cnt[bk_rdata_id] == 5'd1) || bk_rdata_last) begin
                        // BUG-R2-02 + DATA-R2-04 fix: read per-MSHR beat-0 from BeatBuf[0xE0..0xFF], then install 2 bursts into HBM3E!
                        if (!m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B)) begin
                            inst1w_st   <= 3'd4;
                            inst1w_mshr <= bk_rdata_id;
                            inst1w_addr <= {m_chunk[bk_rdata_id][3:0], m_blk[bk_rdata_id][16:0], m_subline[bk_rdata_id], 1'b0};
                            inst1w_b1   <= bk_rdata;
                            m_state[bk_rdata_id] <= MS_FREE; // Keep m_valid=1 for 2 cyc until inst1w reads beat-0!
                        end else begin
                            m_valid[bk_rdata_id] <= 1'b0;
                            m_state[bk_rdata_id] <= MS_FREE;
                        end
                        rp_v[3]               <= 1'b1;
                        rp_pkt[3]             <= pack_resp(
                            m_req_id[bk_rdata_id], m_wr[bk_rdata_id], m_mode[bk_rdata_id],
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                            1'b0, 3'd0, 1'b0, m_mbpf_byp[bk_rdata_id], 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        if (m_chunk[bk_rdata_id] <= 5'd1) begin
                            rf_acc_en_q  <= 1'b1;
                            rf_acc_ch_q  <= m_chunk[bk_rdata_id][0];
                            rf_acc_lat_q <= 12'd80;
                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_rdata_id]} +
                                            ((!m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B)) ? 12'd2 : 12'd0);
                            rf_acc_bkr_q <= {3'd0, m_bk_r_acc[bk_rdata_id]};
                            rf_acc_bkw_q <= {3'd0, m_bk_w_acc[bk_rdata_id]};
                        end
                    end else begin
                        if (!m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B)) begin
                            buf_sram_ce    <= 1'b1;
                            buf_sram_we    <= 1'b1;
                            buf_sram_addr  <= {3'b111, bk_rdata_id};
                            buf_sram_wdata <= bk_rdata;
                        end
                        m_beat_cnt[bk_rdata_id] <= m_beat_cnt[bk_rdata_id] + 5'd1;
                    end
                end else if (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) begin
                    // 512B (16-beat) Promotion with CRITICAL-WORD-FIRST (CWF) on beats 0..1!
                    if (m_beat_cnt[bk_rdata_id] < 5'd2) begin
                        host_rdata_valid <= 1'b1;
                        host_rdata       <= bk_rdata;
                        host_rdata_last  <= (m_beat_cnt[bk_rdata_id] == 5'd1);
                        host_rdata_id    <= m_req_id[bk_rdata_id];
                        if (m_beat_cnt[bk_rdata_id] == 5'd1) begin
                            // CWF COMPLETE ON BEAT 2 — return to CPU immediately while beats 2..15 fill!
                            stat_cwf_serves         <= stat_cwf_serves + 16'd1;
                            rp_v[3]                 <= 1'b1;
                            rp_pkt[3]               <= pack_resp(
                                m_req_id[bk_rdata_id], m_wr[bk_rdata_id], m_mode[bk_rdata_id],
                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                                1'b0, 3'd0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);
                        end
                    end
                    // Write 2-bank DBC on the fly (8 parallel cycles, CWF subline rotated, dedicated bk_fill_even_q!)
                    alloc_dbc_e = m_dbc_entry[bk_rdata_id];
                    if (!m_beat_cnt[bk_rdata_id][0]) begin
                        bk_fill_even_q <= bk_rdata;
                    end else begin
                        dbc0_sram_ce    <= 1'b1;
                        dbc0_sram_we    <= 1'b1;
                        dbc0_sram_addr  <= {alloc_dbc_e, (m_subline[bk_rdata_id] + m_beat_cnt[bk_rdata_id][3:1])};
                        dbc0_data_wdata <= bk_fill_even_q;
                        dbc1_sram_ce    <= 1'b1;
                        dbc1_sram_we    <= 1'b1;
                        dbc1_sram_addr  <= {alloc_dbc_e, (m_subline[bk_rdata_id] + m_beat_cnt[bk_rdata_id][3:1])};
                        dbc1_data_wdata <= bk_rdata;
                    end

                    if ((m_beat_cnt[bk_rdata_id] == 5'd15) || bk_rdata_last) begin
                        if (m_chunk[bk_rdata_id] <= 5'd1) begin
                            rf_acc_en_q  <= 1'b1;
                            rf_acc_ch_q  <= m_chunk[bk_rdata_id][0];
                            rf_acc_lat_q <= 12'd80;
                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_rdata_id]} + 12'd16;
                            rf_acc_bkr_q <= {3'd0, m_bk_r_acc[bk_rdata_id]};
                            rf_acc_bkw_q <= {3'd0, m_bk_w_acc[bk_rdata_id]};
                        end
                        if (m_wr[bk_rdata_id]) begin
                            // DATA-R2-02(b): Overlay real 64B host_wdata from BeatBuf onto promoted DBC subline!
                            dbc_ov_st   <= 3'd1;
                            dbc_ov_mshr <= bk_rdata_id;
                            dbc_ov_ent  <= alloc_dbc_e;
                            dbc_ov_subl <= m_subline[bk_rdata_id];
                            m_state[bk_rdata_id] <= MS_FREE;
                        end else begin
                            // Read promotion complete -> mark DBC valid, wake any coalesced waiters, free MSHR!
                            dbc_v[alloc_dbc_e]   <= 1'b1;
                            dbc_d[alloc_dbc_e]   <= 1'b0;
                            dbc_tag[alloc_dbc_e] <= {m_chunk[bk_rdata_id], m_blk[bk_rdata_id][20:4]};
                            for (k = 0; k < 4; k = k + 1) begin
                                if (coal_valid[k] && (coal_mshr[k] == bk_rdata_id)) begin
                                    coal_ready[k]   <= 1'b1;
                                    coal_dbc_ent[k] <= alloc_dbc_e;
                                end
                            end
                            m_valid[bk_rdata_id] <= 1'b0;
                            m_state[bk_rdata_id] <= MS_FREE;
                        end
                    end else begin
                        m_beat_cnt[bk_rdata_id] <= m_beat_cnt[bk_rdata_id] + 5'd1;
                    end
                end
            end

            // =================================================================
            // L. Codec Skid Output Consumer (8-Cycle 512b DBC Fill + CWF Serve!)
            // =================================================================
            if (c_skid_v) begin
                // ---- L1: Foreground MSHR WAY_COMP / GPU 512B Decode ----
                if (codec_owner == 3'd1) begin
                    // 8-cycle parallel fill of 2-bank DBC (even latched -> odd writes both!)
                    if (!codec_out_cnt[0]) begin
                        dbc_fill_even_q <= c_skid_d;
                    end else begin
                        dbc0_sram_ce    <= 1'b1;
                        dbc0_sram_we    <= 1'b1;
                        dbc0_sram_addr  <= {m_dbc_entry[codec_mshr_idx], codec_out_cnt[3:1]};
                        dbc0_data_wdata <= dbc_fill_even_q;
                        dbc1_sram_ce    <= 1'b1;
                        dbc1_sram_we    <= 1'b1;
                        dbc1_sram_addr  <= {m_dbc_entry[codec_mshr_idx], codec_out_cnt[3:1]};
                        dbc1_data_wdata <= c_skid_d;
                    end

                    // CWF stream demanded 64B subline (2 beats) out immediately as they decode!
                    if (codec_out_cnt[3:1] == m_subline[codec_mshr_idx]) begin
                        host_rdata_valid <= 1'b1;
                        host_rdata       <= c_skid_d;
                        host_rdata_last  <= codec_out_cnt[0];
                        host_rdata_id    <= m_req_id[codec_mshr_idx];
                        if (codec_out_cnt[0]) begin
                            codec_cwf_sent_q      <= 1'b1;
                            stat_cwf_serves       <= stat_cwf_serves + 16'd1;
                            rp_v[4]               <= 1'b1;
                            rp_pkt[4]             <= pack_resp(
                                m_req_id[codec_mshr_idx], m_wr[codec_mshr_idx], m_mode[codec_mshr_idx],
                                1'b0, 1'b0, m_mtc_hit[codec_mshr_idx], 1'b0, 1'b0, {3'd0, m_sub_b[codec_mshr_idx]},
                                1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);
                        end
                    end

                    if ((codec_out_cnt == 5'd15) || c_skid_done) begin
                        if (cfg_dramcache_en && cfg_gpu_flat_mode && (m_mode[codec_mshr_idx] == DC_GPU_512B)) begin
                            gpu_acc_en_q      <= 1'b1;
                            gpu_acc_dbc_hit_q <= 1'b0;
                            gpu_acc_wr_q      <= 1'b0;
                            gpu_acc_c2d_q     <= 1'b0;
                            gpu_acc_comp_b_q  <= m_sub_b[codec_mshr_idx];
                            gpu_acc_sec_b_q   <= m_sec_b[codec_mshr_idx];
                        end
                        if (m_chunk[codec_mshr_idx] <= 5'd1) begin
                            rf_acc_en_q  <= 1'b1;
                            rf_acc_ch_q  <= m_chunk[codec_mshr_idx][0];
                            rf_acc_lat_q <= 12'd40;
                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[codec_mshr_idx]};
                            rf_acc_bkr_q <= 8'd0;
                            rf_acc_bkw_q <= 8'd0;
                        end
                        if (m_wr[codec_mshr_idx]) begin
                            // DATA-R2-02(b) + BUG-R2-22: Overlay real 64B host_wdata from BeatBuf onto decoded DBC subline!
                            // If dbc_ov_st is busy (e.g. from MS_BK_PROM_WAIT wr), latch into 1-entry dbc_ov_pend!
                            if ((dbc_ov_st == 3'd0) && !dbc_ov_pend_v) begin
                                dbc_ov_st   <= 3'd1;
                                dbc_ov_mshr <= codec_mshr_idx;
                                dbc_ov_ent  <= m_dbc_entry[codec_mshr_idx];
                                dbc_ov_subl <= m_subline[codec_mshr_idx];
                            end else begin
                                dbc_ov_pend_v    <= 1'b1;
                                dbc_ov_pend_mshr <= codec_mshr_idx;
                                dbc_ov_pend_ent  <= m_dbc_entry[codec_mshr_idx];
                                dbc_ov_pend_subl <= m_subline[codec_mshr_idx];
                            end
                            m_state[codec_mshr_idx] <= MS_FREE;
                        end else begin
                            // Mark DBC entry valid & wake any coalesced waiters!
                            dbc_v[m_dbc_entry[codec_mshr_idx]]   <= 1'b1;
                            dbc_d[m_dbc_entry[codec_mshr_idx]]   <= 1'b0;
                            dbc_tag[m_dbc_entry[codec_mshr_idx]] <= {m_chunk[codec_mshr_idx], m_blk[codec_mshr_idx][20:4]};
                            for (k = 0; k < 4; k = k + 1) begin
                                if (coal_valid[k] && (coal_mshr[k] == codec_mshr_idx)) begin
                                    coal_ready[k]   <= 1'b1;
                                    coal_dbc_ent[k] <= m_dbc_entry[codec_mshr_idx];
                                end
                            end
                            m_valid[codec_mshr_idx] <= 1'b0;
                            m_state[codec_mshr_idx] <= MS_FREE;
                        end
                        codec_owner             <= 3'd0;
                        codec_out_ready         <= 1'b0;
                        codec_out_cnt           <= 5'd0;
                    end else begin
                        codec_out_cnt <= codec_out_cnt + 5'd1;
                    end
                end
                // ---- L2: GPU / Legacy 512B Write Encode -> K=16 zsmalloc In-Place / LIFO! ----
                else if (codec_owner == 3'd2) begin
                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b1;
                    buf_sram_addr  <= {3'b010, codec_out_cnt};
                    buf_sram_wdata <= c_skid_d;
                    if (c_skid_done) begin
                        tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 :
                                   (c_skid_outb >= 8'd16) ? 4'd15 : (c_skid_outb[3:0] - 4'd1);
                        // Check btt512 for same-class in-place overwrite or cross-class LIFO free!
                        btt_hit_v = 1'b0; btt_hit_i = 4'd0;
                        for (k = 15; k >= 0; k = k - 1) begin
                            if (btt512_v[k] && (btt512_blk[k] == m_blk[codec_mshr_idx])) begin
                                btt_hit_v = 1'b1; btt_hit_i = k[3:0];
                            end
                        end
                        if (btt_hit_v && ((btt512_b[btt_hit_i] - 5'd1) == {1'b0, tmp_cls4})) begin
                            // Same-class in-place overwrite!
                            tmp_slab_addr            = {btt512_slab[btt_hit_i], btt512_off[btt_hit_i]};
                            m_inplace[codec_mshr_idx]<= 1'b1;
                        end else begin
                            if (btt_hit_v) begin
                                // Push old slot onto K=16 LIFO free list (on clk_q4, 0 dead bursts!)
                                z512_free_push_req  <= 1'b1;
                                z512_free_push_cls  <= btt512_b[btt_hit_i][3:0] - 4'd1;
                                z512_free_push_slab <= btt512_slab[btt_hit_i];
                                z512_free_push_off  <= btt512_off[btt_hit_i];
                            end
                            // Pop from K=16 LIFO or bump active slab
                            if (z512_free_valid[tmp_cls4]) begin
                                tmp_slab_addr = {z512_free_slab[tmp_cls4], z512_free_off[tmp_cls4]};
                            end else if (z512_slab_valid[tmp_cls4] && (z512_act_off[tmp_cls4] + {8'd0, tmp_cls4} + 12'd1 <= 12'd2048)) begin
                                tmp_slab_addr = {z512_act_slab[tmp_cls4], z512_act_off[tmp_cls4][10:0]};
                            end else begin
                                tmp_slab_addr = {next_free_slab_id, 11'd0};
                            end
                            z512_alloc_req <= 1'b1;
                            z512_alloc_cls <= tmp_cls4;
                            // Update btt512 entry
                            btt512_v[m_blk[codec_mshr_idx][3:0]]    <= 1'b1;
                            btt512_blk[m_blk[codec_mshr_idx][3:0]]  <= m_blk[codec_mshr_idx];
                            btt512_slab[m_blk[codec_mshr_idx][3:0]] <= tmp_slab_addr[24:11];
                            btt512_off[m_blk[codec_mshr_idx][3:0]]  <= tmp_slab_addr[10:0];
                            btt512_b[m_blk[codec_mshr_idx][3:0]]    <= c_skid_outb[4:0];
                        end
                        // Queue HBM compressed write CMD cleanly in Block H (BUG-R2-12!)
                        hbm_wr_owner    <= 2'd1;
                        hbm_wr_mshr     <= codec_mshr_idx;
                        hbm_wr_cmd_addr <= tmp_slab_addr;
                        hbm_wr_rem      <= c_skid_outb;
                        hbm_wr_idx      <= 8'd0;
                        hbm_wr_from_buf <= 1'b1;
                        hbm_wr_buf_pref <= 2'd2;
                        m_resp_b[codec_mshr_idx] <= c_skid_outb[4:0];
                        m_bypass[codec_mshr_idx] <= c_skid_byp;
                        codec_owner     <= 3'd0;
                        codec_out_ready <= 1'b0;
                        codec_out_cnt   <= 5'd0;
                    end else begin
                        codec_out_cnt <= codec_out_cnt + 5'd1;
                    end
                end
                // ---- L3: Background VBQ Lazy-Victim Encode Output (DATA-R2-02a: store real c_skid_d in BeatBuf!) ----
                else if (codec_owner == 3'd3) begin
                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b1;
                    buf_sram_addr  <= {3'b011, codec_out_cnt};
                    buf_sram_wdata <= c_skid_d;
                    if (c_skid_done) begin
                        codec_owner     <= 3'd0;
                        codec_out_ready <= 1'b0;
                        codec_out_cnt   <= 5'd0;
                        if (c_skid_byp || (c_skid_outb >= 8'd15)) begin
                            // CR < 1.15x incompressible bypass!
                            stat_incomp_byp   <= stat_incomp_byp + 16'd1;
                            vbq_valid[vbq_cur]<= 1'b0;
                            vbq_state         <= 4'd0;
                        end else begin
                            stat_lazy_comps <= stat_lazy_comps + 16'd1;
                            tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 : (c_skid_outb[3:0] - 4'd1);
                            z512_alloc_req  <= 1'b1;
                            z512_alloc_cls  <= tmp_cls4;
                            vbq_comp_b      <= c_skid_outb;
                            vbq_beat        <= 5'd0;
                            vbq_state       <= 4'd7; // Queue HBM write CMD in Block H (BUG-R2-12!)
                        end
                    end else begin
                        codec_out_cnt <= codec_out_cnt + 5'd1;
                    end
                end
                // ---- L4: Staggered Chunk Drain WAY_COMP Decode Output (DATA-R2-02c: store real c_skid_d in BeatBuf!) ----
                else if (codec_owner == 3'd4) begin
                    buf_sram_ce    <= 1'b1;
                    buf_sram_we    <= 1'b1;
                    buf_sram_addr  <= {3'b101, codec_out_cnt};
                    buf_sram_wdata <= c_skid_d;
                    if ((codec_out_cnt == 5'd15) || c_skid_done) begin
                        codec_owner     <= 3'd0;
                        codec_out_ready <= 1'b0;
                        codec_out_cnt   <= 5'd0;
                        drain_st        <= 4'd4; // Ready for backing WB!
                    end else begin
                        codec_out_cnt <= codec_out_cnt + 5'd1;
                    end
                end
            end

            // =================================================================
            // M. Registered HBM & Backing Write Streams (DATA-R2-01/02: 2-Cycle Sync SRAM!)
            // =================================================================
            // M0a: Q4 Write-Miss RFO 64B Overlay (BeatBuf[0..63] -> 2-Bank DBC!)
            if (dbc_ov_st == 3'd1) begin
                if (rd_want_ov) begin
                    buf_sram_ce   <= 1'b1;
                    buf_sram_we   <= 1'b0;
                    buf_sram_addr <= {2'b00, dbc_ov_mshr, 1'b0};
                    dbc_ov_st     <= 3'd2;
                end
            end else if (dbc_ov_st == 3'd2) begin
                dbc_ov_st <= 3'd3;
            end else if (dbc_ov_st == 3'd3) begin
                dbc_ov_b0 <= buf_sram_rdata;
                dbc_ov_st <= 3'd4;
            end else if (dbc_ov_st == 3'd4) begin
                if (rd_want_ov) begin
                    buf_sram_ce   <= 1'b1;
                    buf_sram_we   <= 1'b0;
                    buf_sram_addr <= {2'b00, dbc_ov_mshr, 1'b1};
                    dbc_ov_st     <= 3'd5;
                end
            end else if (dbc_ov_st == 3'd5) begin
                dbc_ov_st <= 3'd6;
            end else if (dbc_ov_st == 3'd6) begin
                if (!(c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0])) begin
                    dbc0_sram_ce    <= 1'b1;
                    dbc0_sram_we    <= 1'b1;
                    dbc0_sram_addr  <= {dbc_ov_ent, dbc_ov_subl};
                    dbc0_data_wdata <= dbc_ov_b0;
                    dbc1_sram_ce    <= 1'b1;
                    dbc1_sram_we    <= 1'b1;
                    dbc1_sram_addr  <= {dbc_ov_ent, dbc_ov_subl};
                    dbc1_data_wdata <= buf_sram_rdata;
                    dbc_v[dbc_ov_ent]   <= 1'b1;
                    dbc_d[dbc_ov_ent]   <= 1'b1;
                    dbc_tag[dbc_ov_ent] <= {m_chunk[dbc_ov_mshr], m_blk[dbc_ov_mshr][20:4]};
                    for (k = 0; k < 4; k = k + 1) begin
                        if (coal_valid[k] && (coal_mshr[k] == dbc_ov_mshr)) begin
                            coal_ready[k]   <= 1'b1;
                            coal_dbc_ent[k] <= dbc_ov_ent;
                        end
                    end
                    m_valid[dbc_ov_mshr] <= 1'b0;
                    if (dbc_ov_pend_v) begin
                        dbc_ov_st     <= 3'd1;
                        dbc_ov_mshr   <= dbc_ov_pend_mshr;
                        dbc_ov_ent    <= dbc_ov_pend_ent;
                        dbc_ov_subl   <= dbc_ov_pend_subl;
                        dbc_ov_pend_v <= 1'b0;
                    end else begin
                        dbc_ov_st     <= 3'd0;
                    end
                end else begin
                    dbc_ov_st <= 3'd4; // Retry beat 1 read cleanly if Codec odd beat wrote DBC
                end
            end else if ((dbc_ov_st == 3'd0) && dbc_ov_pend_v) begin
                // BUG-R2-22: Pop pending overlay if latched on same cycle dbc_ov_st==6 completed (even c_skid_done)
                dbc_ov_st     <= 3'd1;
                dbc_ov_mshr   <= dbc_ov_pend_mshr;
                dbc_ov_ent    <= dbc_ov_pend_ent;
                dbc_ov_subl   <= dbc_ov_pend_subl;
                dbc_ov_pend_v <= 1'b0;
            end

            // M0: 1w_64B+SD Promoted 2-Burst HBM3E Write Data Stream (BUG-R2-02 + DATA-R2-04: BeatBuf[0xE0..0xFF]!)
            if (inst1w_st == 3'd4) begin
                if (rd_want_inst1w) begin
                    buf_sram_ce   <= 1'b1;
                    buf_sram_we   <= 1'b0;
                    buf_sram_addr <= {3'b111, inst1w_mshr};
                    inst1w_st     <= 3'd5;
                end
            end else if (inst1w_st == 3'd5) begin
                inst1w_st <= 3'd6;
            end else if (inst1w_st == 3'd6) begin
                inst1w_b0            <= buf_sram_rdata;
                m_valid[inst1w_mshr] <= 1'b0;
                inst1w_st            <= 3'd1;
            end else if ((inst1w_st == 3'd2) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready)) begin
                hbm_wdata_valid <= 1'b1;
                hbm_wdata       <= inst1w_b0;
                hbm_wdata_last  <= 1'b0;
                inst1w_st       <= 3'd3;
            end else if ((inst1w_st == 3'd3) && (!hbm_wdata_valid || hbm_wdata_ready)) begin
                hbm_wdata_valid <= 1'b1;
                hbm_wdata       <= inst1w_b1;
                hbm_wdata_last  <= 1'b1;
                inst1w_st       <= 3'd0;
            end

            // M1: GPU/Legacy 512B MSHR compressed write stream from BeatBuf -> hbm_wdata (DATA-R2-01a: 2-cyc sync!)
            if (hbm_wr_owner == 2'd2) begin
                if (hbm_wr_buf_pref == 2'd2) begin
                    if (rd_want_m1) begin
                        buf_sram_ce     <= 1'b1;
                        buf_sram_we     <= 1'b0;
                        buf_sram_addr   <= {3'b010, hbm_wr_idx[4:0]};
                        hbm_wr_buf_pref <= 2'd1;
                    end
                end else if (hbm_wr_buf_pref == 2'd1) begin
                    hbm_wr_buf_pref <= 2'd0;
                end else if ((!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5])) begin
                    hbm_wdata_valid <= 1'b1;
                    hbm_wdata       <= buf_sram_rdata;
                    hbm_wdata_last  <= (hbm_wr_rem == 8'd1);
                    if (hbm_wr_rem == 8'd1) begin
                        hbm_wr_owner           <= 2'd0;
                        m_valid[hbm_wr_mshr]   <= 1'b0;
                        m_state[hbm_wr_mshr]   <= MS_FREE;
                        rp_v[5]                <= 1'b1;
                        rp_pkt[5]              <= pack_resp(
                            m_req_id[hbm_wr_mshr], 1'b1, m_mode[hbm_wr_mshr],
                            1'b0, m_tier_b[hbm_wr_mshr], 1'b0,
                            m_bypass[hbm_wr_mshr], m_inplace[hbm_wr_mshr], {3'd0, m_resp_b[hbm_wr_mshr]},
                            1'b0, 3'd0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        // BUG-R2-19: Account GPU Comp 512B write misses in Idle-Tag 3-Wall!
                        if (cfg_dramcache_en && cfg_gpu_flat_mode && (m_mode[hbm_wr_mshr] == DC_GPU_512B)) begin
                            gpu_acc_en_q      <= 1'b1;
                            gpu_acc_dbc_hit_q <= 1'b0;
                            gpu_acc_wr_q      <= 1'b1;
                            gpu_acc_c2d_q     <= 1'b0;
                            gpu_acc_comp_b_q  <= m_resp_b[hbm_wr_mshr];
                            gpu_acc_sec_b_q   <= m_sec_b[hbm_wr_mshr];
                        end
                    end else begin
                        hbm_wr_rem      <= hbm_wr_rem - 8'd1;
                        hbm_wr_idx      <= hbm_wr_idx + 8'd1;
                        hbm_wr_buf_pref <= 2'd2;
                    end
                end else begin
                    hbm_wr_buf_pref <= 2'd2; // Re-read cleanly on backpressure
                end
            end else if (hbm_wr_owner == 2'd3) begin
                // M1b (BUG-R2-07 + DATA-R2-02b): MK_DIRECT_HBM real 2x256b host_wdata from BeatBuf!
                if (hbm_wr_buf_pref == 2'd2) begin
                    if (rd_want_m1) begin
                        buf_sram_ce     <= 1'b1;
                        buf_sram_we     <= 1'b0;
                        buf_sram_addr   <= {2'b00, hbm_wr_mshr, hbm_wr_idx[0]};
                        hbm_wr_buf_pref <= 2'd1;
                    end
                end else if (hbm_wr_buf_pref == 2'd1) begin
                    hbm_wr_buf_pref <= 2'd0;
                end else if ((!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5])) begin
                    hbm_wdata_valid <= 1'b1;
                    hbm_wdata       <= buf_sram_rdata;
                    hbm_wdata_last  <= (hbm_wr_rem == 8'd1);
                    if (hbm_wr_rem == 8'd1) begin
                        hbm_wr_owner         <= 2'd0;
                        m_valid[hbm_wr_mshr] <= 1'b0;
                        m_state[hbm_wr_mshr] <= MS_FREE;
                        rp_v[5]              <= 1'b1;
                        rp_pkt[5]            <= pack_resp(
                            m_req_id[hbm_wr_mshr], 1'b1, m_mode[hbm_wr_mshr],
                            1'b0, 1'b0, m_mtc_hit[hbm_wr_mshr], 1'b0, 1'b0, 8'd2,
                            1'b1, 3'd1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        if (m_chunk[hbm_wr_mshr] <= 5'd1) begin
                            rf_acc_en_q  <= 1'b1;
                            rf_acc_ch_q  <= m_chunk[hbm_wr_mshr][0];
                            rf_acc_lat_q <= 12'd24;
                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[hbm_wr_mshr]};
                            rf_acc_bkr_q <= {3'd0, m_bk_r_acc[hbm_wr_mshr]};
                            rf_acc_bkw_q <= {3'd0, m_bk_w_acc[hbm_wr_mshr]};
                        end
                    end else begin
                        hbm_wr_rem      <= hbm_wr_rem - 8'd1;
                        hbm_wr_idx      <= hbm_wr_idx + 8'd1;
                        hbm_wr_buf_pref <= 2'd2;
                    end
                end else begin
                    hbm_wr_buf_pref <= 2'd2;
                end
            end

            // M2: Background VBQ Dirty-DBC HBM Writeback (DATA-R2-01b: exact 2-cyc sync dbc0+dbc1 read!)
            if (vbq_state == 4'd1) begin
                if (vbq_rd_pipe == 2'd2) begin
                    if (!hbm_cmd_valid && !fe_doing_dbc_rd && (dbc_ov_st != 3'd6) &&
                        !(wcol_active && (wcol_kind == 2'd0)) &&
                        !(c_skid_v && (codec_owner == 3'd1) && codec_out_cnt[0]) &&
                        !(bk_rdata_valid && m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT) && m_beat_cnt[bk_rdata_id][0])) begin
                        dbc0_sram_ce   <= 1'b1;
                        dbc0_sram_we   <= 1'b0;
                        dbc0_sram_addr <= {vbq_dbc_ent[vbq_cur], vbq_beat[3:1]};
                        dbc1_sram_ce   <= 1'b1;
                        dbc1_sram_we   <= 1'b0;
                        dbc1_sram_addr <= {vbq_dbc_ent[vbq_cur], vbq_beat[3:1]};
                        vbq_rd_pipe    <= 2'd1;
                    end
                end else if (vbq_rd_pipe == 2'd1) begin
                    vbq_rd_pipe <= 2'd0;
                end else if (!hbm_wdata_valid || hbm_wdata_ready) begin
                    if (!vbq_beat[0]) begin
                        hbm_wdata_valid <= 1'b1;
                        hbm_wdata       <= dbc0_data_rdata;
                        hbm_wdata_last  <= 1'b0;
                        vbq_dbc_odd_q   <= dbc1_data_rdata;
                        vbq_beat        <= vbq_beat + 5'd1;
                    end else begin
                        hbm_wdata_valid <= 1'b1;
                        hbm_wdata       <= vbq_dbc_odd_q;
                        hbm_wdata_last  <= (vbq_beat == 5'd15);
                        if (vbq_beat == 5'd15) begin
                            vbq_valid[vbq_cur] <= 1'b0;
                            vbq_state          <= 4'd0;
                        end else begin
                            vbq_beat    <= vbq_beat + 5'd1;
                            vbq_rd_pipe <= 2'd2;
                        end
                    end
                end else if (!vbq_beat[0]) begin
                    vbq_rd_pipe <= 2'd2; // Re-read cleanly if backpressured before latching even/odd pair
                end
            end

            // M3: Background VBQ Lazy-Compress HBM Write (DATA-R2-02a: stream real compressed beats from BeatBuf!)
            if (vbq_state == 4'd3) begin
                if (vbq_rd_pipe == 2'd2) begin
                    if (rd_want_vbq) begin
                        buf_sram_ce   <= 1'b1;
                        buf_sram_we   <= 1'b0;
                        buf_sram_addr <= {3'b011, vbq_beat};
                        vbq_rd_pipe   <= 2'd1;
                    end
                end else if (vbq_rd_pipe == 2'd1) begin
                    vbq_rd_pipe <= 2'd0;
                end else if (!hbm_wdata_valid || hbm_wdata_ready) begin
                    hbm_wdata_valid <= 1'b1;
                    hbm_wdata       <= buf_sram_rdata;
                    hbm_wdata_last  <= ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b);
                    if ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b) begin
                        vbq_valid[vbq_cur] <= 1'b0;
                        vbq_state          <= 4'd0;
                    end else begin
                        vbq_beat    <= vbq_beat + 5'd1;
                        vbq_rd_pipe <= 2'd2;
                    end
                end else begin
                    vbq_rd_pipe <= 2'd2;
                end
            end

            // M4: Background VBQ Incomp/Stale Victim Backing Write (DATA-R2-02c: real HBM beats from BeatBuf!)
            if (vbq_state == 4'd6) begin
                if (vbq_rd_pipe == 2'd2) begin
                    if (rd_want_vbq) begin
                        buf_sram_ce   <= 1'b1;
                        buf_sram_we   <= 1'b0;
                        buf_sram_addr <= {3'b100, vbq_beat};
                        vbq_rd_pipe   <= 2'd1;
                    end
                end else if (vbq_rd_pipe == 2'd1) begin
                    vbq_rd_pipe <= 2'd0;
                end else if (!bk_wdata_valid || bk_wdata_ready) begin
                    bk_wdata_valid <= 1'b1;
                    bk_wdata       <= buf_sram_rdata;
                    bk_wdata_last  <= (vbq_beat == 5'd1);
                    if (vbq_beat == 5'd1) begin
                        stat_incomp_byp    <= stat_incomp_byp + 16'd1;
                        vbq_valid[vbq_cur] <= 1'b0;
                        vbq_state          <= 4'd0;
                    end else begin
                        vbq_beat    <= vbq_beat + 5'd1;
                        vbq_rd_pipe <= 2'd2;
                    end
                end else begin
                    vbq_rd_pipe <= 2'd2;
                end
            end

            // M4b (BUG-R2-08 + DATA-R2-02b): MSHR MS_BK_BYP_CMD real 2x256b host_wdata from BeatBuf!
            if (bk_wr_owner == 2'd1) begin
                if (bk_wr_buf_pref == 2'd2) begin
                    if (rd_want_m4b) begin
                        buf_sram_ce    <= 1'b1;
                        buf_sram_we    <= 1'b0;
                        buf_sram_addr  <= {2'b00, bk_wr_mshr, bk_wr_idx[0]};
                        bk_wr_buf_pref <= 2'd1;
                    end
                end else if (bk_wr_buf_pref == 2'd1) begin
                    bk_wr_buf_pref <= 2'd0;
                end else if ((!bk_wdata_valid || bk_wdata_ready) && ((bk_wr_rem != 5'd1) || !rp_v[6])) begin
                    bk_wdata_valid <= 1'b1;
                    bk_wdata       <= buf_sram_rdata;
                    bk_wdata_last  <= (bk_wr_rem == 5'd1);
                    if (bk_wr_rem == 5'd1) begin
                        bk_wr_owner         <= 2'd0;
                        m_valid[bk_wr_mshr] <= 1'b0;
                        m_state[bk_wr_mshr] <= MS_FREE;
                        rp_v[6]             <= 1'b1;
                        rp_pkt[6]           <= pack_resp(
                            m_req_id[bk_wr_mshr], 1'b1, m_mode[bk_wr_mshr],
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                            1'b0, 3'd0, 1'b0, m_mbpf_byp[bk_wr_mshr], 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        if (m_chunk[bk_wr_mshr] <= 5'd1) begin
                            rf_acc_en_q  <= 1'b1;
                            rf_acc_ch_q  <= m_chunk[bk_wr_mshr][0];
                            rf_acc_lat_q <= 12'd80;
                            rf_acc_hbm_q <= {6'd0, m_hbm_b_acc[bk_wr_mshr]};
                            rf_acc_bkr_q <= {3'd0, m_bk_r_acc[bk_wr_mshr]};
                            rf_acc_bkw_q <= {3'd0, m_bk_w_acc[bk_wr_mshr]};
                        end
                    end else begin
                        bk_wr_rem      <= bk_wr_rem - 5'd1;
                        bk_wr_idx      <= bk_wr_idx + 5'd1;
                        bk_wr_buf_pref <= 2'd2;
                    end
                end else begin
                    bk_wr_buf_pref <= 2'd2;
                end
            end

            // M5: Staggered Chunk Drain Backing Write (DATA-R2-02c: real decoded/HBM beats from BeatBuf!)
            if (drain_active && (drain_st == 4'd6)) begin
                if (drain_rd_pipe == 2'd2) begin
                    if (rd_want_drn) begin
                        buf_sram_ce   <= 1'b1;
                        buf_sram_we   <= 1'b0;
                        buf_sram_addr <= {3'b101, drain_beat};
                        drain_rd_pipe <= 2'd1;
                    end
                end else if (drain_rd_pipe == 2'd1) begin
                    drain_rd_pipe <= 2'd0;
                end else if (!bk_wdata_valid || bk_wdata_ready) begin
                    bk_wdata_valid <= 1'b1;
                    bk_wdata       <= buf_sram_rdata;
                    bk_wdata_last  <= (drain_beat == 5'd1);
                    if (drain_beat == 5'd1) begin
                        if (drain_walk_idx + 8'd1 >= eff_drain_max) begin
                            drain_st <= 4'd5;
                        end else begin
                            drain_walk_idx <= drain_walk_idx + 8'd1;
                            drain_st       <= 4'd0;
                        end
                    end else begin
                        drain_beat    <= drain_beat + 5'd1;
                        drain_rd_pipe <= 2'd2;
                    end
                end else begin
                    drain_rd_pipe <= 2'd2;
                end
            end else if (drain_active && (drain_st == 4'd5)) begin
                drain_active                       <= 1'b0;
                stat_chunk_draining[drain_chunk_id]<= 1'b0;
                stat_chunk_drains                  <= stat_chunk_drains + 16'd1;
                drain_st                           <= 4'd0;
            end

            // M6: K=16 zsmalloc 2-to-1 Compaction HBM Destination Write (real relocated BeatBuf payload!)
            if (zc_st == 3'd2) begin
                if (zc_rd_pipe == 2'd2) begin
                    if (rd_want_zc) begin
                        buf_sram_ce   <= 1'b1;
                        buf_sram_we   <= 1'b0;
                        buf_sram_addr <= {3'b110, zc_beat};
                        zc_rd_pipe    <= 2'd1;
                    end
                end else if (zc_rd_pipe == 2'd1) begin
                    zc_rd_pipe <= 2'd0;
                end else if (!hbm_wdata_valid || hbm_wdata_ready) begin
                    hbm_wdata_valid <= 1'b1;
                    hbm_wdata       <= buf_sram_rdata;
                    hbm_wdata_last  <= (zc_beat + 5'd1 >= zc_bursts);
                    if (zc_beat + 5'd1 >= zc_bursts) begin
                        // Atomic MTC update + queue HBM tag write CMD in Block H (BUG-R2-12!)
                        mtc_sram_ce    <= 1'b1;
                        mtc_sram_we    <= 1'b1;
                        mtc_sram_addr  <= {zc_backptr_q[27:21], zc_backptr_q[16:15]};
                        mtc_data_wdata <= {199'd0, zc_dst_off_q, zc_dst_slab_q, 32'd0};
                        mtc_tag_wdata  <= {4{1'b1, 1'b1, 1'b1, zc_backptr_q[31:17]}};
                        mtc_tag_way_we <= (4'b0001 << zc_backptr_q[16:15]);
                        zc_st          <= 3'd5;
                    end else begin
                        zc_beat    <= zc_beat + 5'd1;
                        zc_rd_pipe <= 2'd2;
                    end
                end else begin
                    zc_rd_pipe <= 2'd2;
                end
            end else if ((zc_st == 3'd3) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready)) begin
                hbm_wdata_valid          <= 1'b1;
                hbm_wdata                <= {199'd0, zc_dst_off_q, zc_dst_slab_q, 32'd0};
                hbm_wdata_last           <= 1'b1;
                zc_st                    <= 3'd0;
                compact_2to1_done        <= 1'b1;
                compact_interlock_active <= 1'b0;
                stat_compactions_done    <= stat_compactions_done + 16'd1;
            end
        end
    end

endmodule
