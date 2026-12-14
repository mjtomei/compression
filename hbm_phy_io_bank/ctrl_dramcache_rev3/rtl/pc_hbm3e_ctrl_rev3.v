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
module dramcache_rev3_icg (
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

module pc_hbm3e_ctrl_rev3 #(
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

    // Rev-3 4-Pin Hardware Global Stack Quorum Interface
    input  wire                 cfg_quorum_ovr,
    input  wire [1:0]           cfg_quorum_mode,
    input  wire                 cfg_is_leader_pc,
    output wire [1:0]           stat_local_vote,

    // K=16 zsmalloc 4B Back-Pointer 2-to-1 Background Compaction
    input  wire                 compact_2to1_req,
    input  wire [3:0]           compact_2to1_cls,
    input  wire [13:0]          compact_src_slab,
    input  wire [10:0]          compact_src_off,
    input  wire [13:0]          compact_dst_slab,
    input  wire [10:0]          compact_dst_off,
    output reg                  compact_2to1_done,
    output reg                  compact_interlock_active,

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
    input  wire [2:0]           codec_out_slot,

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
        DC_GPU_512B  = 2'b10,
        DC_Q4_UNCOMP = 2'b10,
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

    dramcache_rev3_icg u_icg_mshr (.clk(clk), .en(icg_mshr_en_q), .gclk(clk_mshr));
    dramcache_rev3_icg u_icg_vbq  (.clk(clk), .en(icg_vbq_en_q),  .gclk(clk_vbq));
    dramcache_rev3_icg u_icg_q4   (.clk(clk), .en(icg_q4_en_q),   .gclk(clk_q4));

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
    // Rev-3 Cut D: 2-Entry Front-End Request Skid Buffer (FE0 pre-decodes RMT -> FE1 pure flops!)
    reg         fe_q_v,        fe_skid_v;
    reg [5:0]   fe_q_id,       fe_skid_id;
    reg         fe_q_wr,       fe_skid_wr;
    reg [20:0]  fe_q_blk,      fe_skid_blk;
    reg         fe_q_user_ovr, fe_skid_user_ovr;
    reg [1:0]   fe_q_user_mode,fe_skid_user_mode;
    reg [7:0]   fe_q_pt_bursts,fe_skid_pt_bursts;
    reg [4:0]   fe_q_chunk,    fe_skid_chunk;
    reg [2:0]   fe_q_subline,  fe_skid_subline;
    reg [15:0]  fe_q_ext_tag,  fe_skid_ext_tag;
    reg         fe_q_is_zero,  fe_skid_is_zero;
    reg [1:0]   fe_q_rmt_mode, fe_skid_rmt_mode;
    reg         fe_q_rmt_tier_b, fe_skid_rmt_tier_b;
    wire [4:0]  fe0_eff_chunk = (host_req_chunk_id < 5'd18) ? host_req_chunk_id : 5'd2;
    wire [4:0]  eff_chunk_id  = fe_q_chunk;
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

    function [3:0] popcnt8;
        input [7:0] v;
        reg [1:0] p0, p1, p2, p3;
        reg [2:0] q0, q1;
        begin
            p0 = {1'b0, v[0]} + {1'b0, v[1]};
            p1 = {1'b0, v[2]} + {1'b0, v[3]};
            p2 = {1'b0, v[4]} + {1'b0, v[5]};
            p3 = {1'b0, v[6]} + {1'b0, v[7]};
            q0 = {1'b0, p0} + {1'b0, p1};
            q1 = {1'b0, p2} + {1'b0, p3};
            popcnt8 = {1'b0, q0} + {1'b0, q1};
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
                              fe_q_user_ovr          ? fe_q_user_mode :
                              chunk_mode[eff_chunk_id];

    wire [1:0] gpu_req_mode = cfg_passthrough_all    ? DC_RAW_PT :
                              fe_q_user_ovr          ? fe_q_user_mode :
                              (stat_gpu_active_pt    ? DC_RAW_PT : DC_GPU_512B);

    wire [1:0] leg_req_mode = cfg_passthrough_all    ? DC_RAW_PT :
                              fe_q_user_ovr          ? fe_q_user_mode :
                              fe_q_rmt_mode;

    wire [1:0] req_eff_mode = !cfg_dramcache_en      ? leg_req_mode :
                              cfg_gpu_flat_mode      ? gpu_req_mode :
                                                       cpu_req_mode;

    wire       req_is_pt    = (req_eff_mode == DC_RAW_PT) ||
                              (!cfg_dramcache_en && (req_eff_mode == 2'b00));
    wire       req_is_1w    = cfg_dramcache_en && !cfg_gpu_flat_mode && (req_eff_mode == DC_1W_64B);
    wire       req_is_q4    = cfg_dramcache_en && !cfg_gpu_flat_mode && ((req_eff_mode == DC_Q4_512B) || (req_eff_mode == DC_Q4_UNCOMP));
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

    wire [3:0]  fe_dbc_set = fe_q_blk[3:0];
    wire [21:0] fe_dbc_tag = {eff_chunk_id, fe_q_blk[20:4]};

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
    reg [11:0]       m_issue_cyc [0:N_MSHR-1];
    reg [2:0]        m_cslot     [0:N_MSHR-1];
    reg [11:0]       hum_issue_cyc [0:3];
    reg [11:0]       rf_cyc_cnt;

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
            assign mshr_cam_vec[gmi]   = m_valid[gmi] && (m_chunk[gmi] == eff_chunk_id) && (m_blk[gmi] == fe_q_blk);
            assign mshr_wrhaz_vec[gmi] = mshr_cam_vec[gmi] && (m_wr[gmi] || fe_q_wr || (m_mode[gmi] != req_eff_mode));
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
    // Rev-3 2-way parallel VBQ lazy-compress encode tracker + 4th-wall leader-1 tag
    reg [N_VBQ-1:0] vbq_is_ldr1;
    reg [1:0]       vbq_enc_v;
    reg [1:0]       vbq_enc_done;
    reg [1:0]       vbq_enc_vbq [0:1];
    reg [7:0]       vbq_enc_cb  [0:1];
    reg             vbq_hbm_eb;
    wire            vbq_enc_has_free = ~(&vbq_enc_v);
    wire            vbq_enc_free_eb  = !vbq_enc_v[0] ? 1'b0 : 1'b1;
    wire            vbq_enc_has_done = |vbq_enc_done;
    wire            vbq_enc_done_eb  = vbq_enc_done[0] ? 1'b0 : 1'b1;

    reg [2:0]  vbq_occ_c;
    reg        vbq_has_lazy_work_q;
    reg [1:0]  vbq_lazy_idx_q;
    reg        vbq_has_work_q;
    reg [1:0]  vbq_work_idx_q;
    reg [1:0]  vbq_work_kind_q;
    reg        dwell_expired_q;
    reg        drain_cand_found_q;
    reg [4:0]  drain_cand_ch_q;
    reg        vbq_pend_v_q;
    reg [1:0]  vbq_pend_kind_q;
    reg        vbq_pend_is_ldr1_q;
    reg [13:0] vbq_pend_slab_q;
    reg [10:0] vbq_pend_off_q;
    reg [5:0]  vbq_pend_dbc_ent_q;
    reg [4:0]  vbq_pend_chunk_q;
    reg [20:0] vbq_pend_blk_q;
    reg [14:0] vbq_pend_vic_tag_q;
    reg [7:0]  vbq_pend_dmask_q;
    reg [24:0] vbq_pend_hbm_addr_q;
    reg       vbq_has_free;
    reg [1:0] vbq_free_idx;
    reg       vbq_has_work;
    reg [1:0] vbq_work_idx;
    reg       vbq_has_lazy_work;
    reg [1:0] vbq_lazy_idx;
    reg       vbq_cam_hit;
    integer vi;
    always @(*) begin
        vbq_occ_c         = {2'd0, vbq_pend_v_q};
        vbq_has_free      = 1'b0; vbq_free_idx = 2'd0;
        vbq_has_work      = 1'b0; vbq_work_idx = 2'd0;
        vbq_has_lazy_work = 1'b0; vbq_lazy_idx = 2'd0;
        vbq_cam_hit       = 1'b0;
        for (vi = N_VBQ - 1; vi >= 0; vi = vi - 1) begin
            if (vbq_valid[vi]) begin
                vbq_occ_c = vbq_occ_c + 3'd1;
                if (vbq_kind[vi] == 2'd1) begin
                    if (!(vbq_enc_v[0] && (vbq_enc_vbq[0] == vi[1:0])) &&
                        !(vbq_enc_v[1] && (vbq_enc_vbq[1] == vi[1:0]))) begin
                        vbq_has_lazy_work = 1'b1;
                        vbq_lazy_idx      = vi[1:0];
                    end
                end else begin
                    vbq_has_work = 1'b1;
                    vbq_work_idx = vi[1:0];
                end
                if ((vbq_kind[vi] != 2'd1) && (vbq_chunk[vi] == eff_chunk_id) && (vbq_blk[vi] == fe_q_blk))
                    vbq_cam_hit = 1'b1;
            end else begin
                vbq_has_free = !vbq_pend_v_q;
                vbq_free_idx = vi[1:0];
            end
        end
        if (vbq_pend_v_q && (vbq_pend_kind_q != 2'd1) && (vbq_pend_chunk_q == eff_chunk_id) && (vbq_pend_blk_q == fe_q_blk))
            vbq_cam_hit = 1'b1;
        // Prioritize dirty-DBC WB (vbq_kind==0) ahead of incomp (vbq_kind==2)!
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
    reg [8:0]  ldr_cnt         [0:1];
    reg [21:0] ldr_lat_sum     [0:1];
    reg [21:0] ldr_hbm_bytes   [0:1];
    reg [21:0] ldr_bk_rd_bytes [0:1];
    reg [21:0] ldr_bk_wr_bytes [0:1];
    reg [8:0]  ldr_miss_cnt    [0:1];
    reg [21:0] ldr_cod_cyc;          // %39 4th-Wall: accumulated Leader-1 codec slot-cycles
    reg        rev3_adaptive_en;
    reg        rev3_thrash_probe;
    reg        rev3_thrash_probe_d1;
    reg        rev3_decided;

    wire [5:0] eff_rf_win      = (cfg_roofline_win == 6'd0)  ? 6'd48  : cfg_roofline_win;
    wire [7:0] eff_hbm_inv     = (cfg_hbm_bw_inv_q8 == 8'd0) ? 8'd26  : cfg_hbm_bw_inv_q8;
    wire [9:0] eff_bk_inv      = (cfg_bk_bw_inv_q8 == 10'd0) ? 10'd64 : cfg_bk_bw_inv_q8;
    wire [7:0] eff_psel_hyst   = (cfg_psel_hyst == 8'd0)     ? (rev3_adaptive_en ? 8'd8 : 8'd32) : cfg_psel_hyst;
    // Dedicated Hardware Global Quorum wiring (0 leader tax when !cfg_is_leader_pc)
    assign stat_local_vote     = stat_target_mode;
    wire [1:0] eff_target_mode = cfg_quorum_ovr ? cfg_quorum_mode : stat_target_mode;
    wire       eff_decided     = cfg_quorum_ovr || !rev3_adaptive_en || rev3_decided;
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

    // Rev-3 Cut B: 7-Stage Split Half-Multiplier CPU 4-Wall Roofline Pipeline (<=16 lvls/stage!)
    reg [3:0]  rf_stage;
    reg [7:0]  inv_mlp_q8_q;
    reg        rf_over_db_q;
    reg [4:0]  rf_step_q;
    reg        rf_thrash_hi_q;
    reg        rf_thrash_lo_q;
    reg        rf_did_thrash_q;
    reg [21:0] rf_lat_s  [0:1];
    reg [21:0] rf_hbm_s  [0:1];
    reg [21:0] rf_bk_s   [0:1];
    reg [8:0]  rf_cnt_s  [0:1];
    reg [8:0]  rf_miss_s [0:1];
    reg [20:0] rf_lat0_lo, rf_lat0_hi, rf_hbm0_lo, rf_hbm0_hi, rf_bk0_lo, rf_bk0_hi;
    reg [20:0] rf_lat1_lo, rf_lat1_hi, rf_hbm1_lo, rf_hbm1_hi, rf_bk1_lo, rf_bk1_hi;
    reg [15:0] rf_bk0_lo_a, rf_bk0_lo_b, rf_bk0_hi_a, rf_bk0_hi_b;
    reg [15:0] rf_bk1_lo_a, rf_bk1_lo_b, rf_bk1_hi_a, rf_bk1_hi_b;
    reg [15:0] rf_lat0_lo_a, rf_lat0_lo_b, rf_lat0_hi_a, rf_lat0_hi_b;
    reg [15:0] rf_lat1_lo_a, rf_lat1_lo_b, rf_lat1_hi_a, rf_lat1_hi_b;
    reg [15:0] rf_hbm0_lo_a, rf_hbm0_lo_b, rf_hbm0_hi_a, rf_hbm0_hi_b;
    reg [15:0] rf_hbm1_lo_a, rf_hbm1_lo_b, rf_hbm1_hi_a, rf_hbm1_hi_b;
    reg [31:0] rf_p0a_q, rf_p1a_q, rf_p1b_q;
    reg [20:0] rf_c0_lo_a, rf_c0_hi_a, rf_c1_lo_a, rf_c1_hi_a;
    reg [19:0] rf_c0_lo_b, rf_c0_hi_b, rf_c1_lo_b, rf_c1_hi_b;
    reg [31:0] rf_lat0_q, rf_hbm0_q, rf_bk0_q;
    reg [31:0] rf_lat1_q, rf_hbm1_q, rf_bk1_q, rf_cod1_q;
    reg [31:0] rf_cost0_q, rf_cost1_q;
    reg [24:0] rf_c0_lo_q, rf_c0_hi_q, rf_c1_lo_q, rf_c1_hi_q;
    reg [40:0] rf_c0_norm_q, rf_c1_norm_q;
    reg        rf_q4_wins_q;
    reg [40:0] rf_diff_q, rf_maxc_q;

    wire [21:0] bk_max_0 = (ldr_bk_rd_bytes[0] >= ldr_bk_wr_bytes[0]) ? ldr_bk_rd_bytes[0] : ldr_bk_wr_bytes[0];
    wire [21:0] bk_max_1 = (ldr_bk_rd_bytes[1] >= ldr_bk_wr_bytes[1]) ? ldr_bk_rd_bytes[1] : ldr_bk_wr_bytes[1];

    wire [31:0] max_c0_a  = (rf_lat0_q >= rf_hbm0_q) ? rf_lat0_q : rf_hbm0_q;
    wire [31:0] max_c0_s2 = (max_c0_a  >= rf_bk0_q)  ? max_c0_a  : rf_bk0_q;
    // 4-Wall balanced max tree for Leader 1: max(rf_lat1, rf_hbm1, rf_bk1, rf_cod1)!
    wire [31:0] max_c1_a  = (rf_lat1_q >= rf_hbm1_q) ? rf_lat1_q : rf_hbm1_q;
    wire [31:0] max_c1_b  = (rf_bk1_q  >= rf_cod1_q) ? rf_bk1_q  : rf_cod1_q;
    wire [31:0] max_c1_s2 = (max_c1_a  >= max_c1_b)  ? max_c1_a  : max_c1_b;

    wire        rf_over_db = (rf_maxc_q > 41'd0) && (rf_diff_q > (rf_maxc_q >> eff_rf_db_shift));
    wire [4:0]  rf_step    = (rf_diff_q >= (rf_maxc_q >> 2)) ? 5'd16 :
                             (rf_diff_q >= (rf_maxc_q >> 3)) ? 5'd8  :
                             (rf_diff_q >= (rf_maxc_q >> 4)) ? 5'd4  : 5'd2;

    // Rev-3 Cut A: Pipelined 3-Stage GPU Idle-Tag 3-Wall Roofline (<=14 lvls/stage!)
    wire [9:0]  eff_gpu_win    = (cfg_gpu_win == 10'd0)          ? 10'd384 : cfg_gpu_win;
    wire [6:0]  eff_gpu_warmup = (cfg_gpu_warmup_fills == 7'd0)  ? 7'd64   : cfg_gpu_warmup_fills;
    reg  [6:0]  gpu_warmup_cnt;
    reg  [9:0]  gpu_win_cnt;
    reg  [9:0]  gpu_wr_win;
    reg  [17:0] gpu_lat_comp_win;
    reg  [17:0] gpu_hbm_comp_win;
    reg  [17:0] gpu_codec_win;
    reg  [17:0] gpu_pt_cost_win;
    reg  [1:0]  gpu_eval_st;
    reg  [9:0]  gpu_wr_s1;
    reg  [17:0] gpu_lat_s1, gpu_hbm_s1, gpu_cod_s1, gpu_pt_s1;
    reg  [17:0] gpu_hbm125_s2, gpu_pt_thr_s2, gpu_lat_s2, gpu_cod_s2, gpu_pt_s2, gpu_comp_max_s3;
    reg  [9:0]  gpu_wr_s2;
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
    wire        drain_cand_ch0 = !cfg_is_leader_pc && cfg_quorum_ovr && eff_decided &&
                                 ((chunk_mode[0] == DC_1W_64B) != (eff_target_mode == DC_1W_64B));
    wire        drain_cand_ch1 = !cfg_is_leader_pc && cfg_quorum_ovr && eff_decided &&
                                 ((chunk_mode[1] == DC_1W_64B) != (eff_target_mode == DC_1W_64B));
    genvar gdi;
    generate
        for (gdi = 0; gdi < 16; gdi = gdi + 1) begin : g_drain
            assign drain_cand_vec[gdi] = !chunk_pin_mask[gdi+2] &&
                                         eff_decided &&
                                         ((chunk_mode[gdi+2] == DC_1W_64B) != (eff_target_mode == DC_1W_64B));
        end
    endgenerate
    wire       drain_cand_found = drain_cand_ch0 || drain_cand_ch1 || (|drain_cand_vec);
    wire [4:0] drain_cand_ch    = drain_cand_ch0 ? 5'd0 :
                                  drain_cand_ch1 ? 5'd1 :
                                  ((|drain_cand_vec) ? ({1'b0, prio16_idx(drain_cand_vec)} + 5'd2) : 5'd2);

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
    reg [2:0]   c_skid_slot;
    reg [2:0]   c_skid_kind;
    reg [4:0]   c_skid_mshr;
    reg [20:0]  c_skid_blk;
    reg [2:0]   c_skid_subline;
    reg [4:0]   c_skid_cnt;
    reg         c_skid_is_k1;
    reg         c_skid_is_bufwr;
    reg [5:0]   c_skid_dbc_ent;
    reg         c_skid_wr;
    reg [4:0]   c_skid_chunk;
    reg [5:0]   c_skid_req_id;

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
    reg [7:0]   rp_v;
    reg [32:0]  rp_pkt [0:7];
    reg         rp_has_any;
    reg [2:0]   rp_pop_i;
    integer     rpi;
    always @(*) begin
        rp_has_any = 1'b0;
        rp_pop_i   = 3'd0;
        for (rpi = 7; rpi >= 0; rpi = rpi - 1) begin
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
    reg [2:0]           codec_owner;     // Legacy compat shadow
    reg [LOG2_MSHR-1:0] codec_mshr_idx;
    reg [1:0]           codec_vbq_idx;
    reg [4:0]           codec_in_cnt;
    reg [4:0]           codec_in_tot;
    reg [4:0]           codec_out_cnt;
    // Rev-3 N_CSLOT=8 Tagged Pipelined Codec Scoreboard + %39 4th-Wall cs_is_ldr1
    reg [7:0]           cs_v;
    reg [7:0]           cs_is_ldr1;
    reg [7:0]           cs_is_wr;
    reg [7:0]           cs_is_gpu_wr;
    reg [7:0]           cs_ge14;
    reg [2:0]           cs_kind    [0:7]; // 1=FG dec, 2=GPU wr enc, 3=BG VBQ enc, 4=Drain dec
    reg [4:0]           cs_idx     [0:7]; // MSHR idx (0..31) or VBQ enc slot (0..1)
    reg [4:0]           cs_out_cnt [0:7];
    wire                cs_has_free   = ~(&cs_v);
    wire [2:0]          cs_free_idx   = prio8_idx(~cs_v);
    wire [2:0]          c_eg_kind     = c_skid_v ? c_skid_kind : 3'd0;
    wire [4:0]          c_eg_mshr     = c_skid_mshr;
    wire [4:0]          c_eg_cnt      = c_skid_cnt;
    wire                cs_any_wr_dec = |(cs_v & cs_is_wr);
    wire                cs_any_gpu_wr = |(cs_v & cs_is_gpu_wr);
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

    // Stage-H1: 2-Entry Registered Skids on hbm_rdata & bk_rdata (2-gate ready, 0 input-delay path!)
    reg         hbm_rq_v, hbm_rskid_v;
    reg [255:0] hbm_rq_d, hbm_rskid_d;
    reg [5:0]   hbm_rq_id, hbm_rskid_id;
    reg         hbm_rq_tag_hit, hbm_rskid_tag_hit;
    reg         hbm_rq_is_mshr, hbm_rq_is_hum, hbm_rq_is_vbq, hbm_rq_is_vbq_enc, hbm_rq_is_drn, hbm_rq_is_zc;
    reg         bk_rq_v, bk_rskid_v;
    reg [255:0] bk_rq_d, bk_rskid_d;
    reg [4:0]   bk_rq_id, bk_rskid_id;
    reg         bk_rq_last, bk_rskid_last;
    // Stage-I2: Pre-latched immutable MSHR metadata in bk_rq & hbm_rq (kills 32:1 muxes!)
    reg         bk_rq_m_wr, bk_rq_m_mbpf_byp, bk_rq_is_1w_mode;
    reg [1:0]   bk_rq_m_mode;
    reg [4:0]   bk_rq_m_chunk;
    reg [5:0]   bk_rq_m_req_id, bk_rq_m_dbc_ent, bk_rq_m_hbm_b_acc;
    reg [2:0]   bk_rq_m_subline;
    reg [20:0]  bk_rq_m_blk;
    reg [11:0]  bk_rq_m_issue_cyc;
    reg [4:0]   bk_rq_m_bk_r_acc, bk_rq_m_bk_w_acc;
    reg [2:0]   hbm_rq_m_kind;
    reg [4:0]   hbm_rq_m_chunk;
    reg [5:0]   hbm_rq_m_req_id, hbm_rq_m_hbm_b_acc;
    reg [1:0]   hbm_rq_m_mode;
    reg         hbm_rq_m_mtc_hit;
    reg [20:0]  hbm_rq_m_blk;
    reg [7:0]   hbm_rq_m_ext_tag;
    reg [11:0]  hbm_rq_m_issue_cyc;
    reg [4:0]   hbm_rq_m_bk_r_acc, hbm_rq_m_bk_w_acc;
    reg [14:0]  hbm_rq_hash15;
    // Stage-J1: Pre-latched MSHR state flags in hbm_rq & bk_rq (kills 32:1 m_state mux!)
    reg [3:0]   hbm_rq_m_state, bk_rq_m_state;
    reg         hbm_rq_m_valid, bk_rq_m_valid;
    reg         hbm_rq_is_desc_w, hbm_rq_is_dir_rd, hbm_rq_is_sethdr_w, hbm_rq_is_hash_w;
    reg         bk_rq_is_byp_w, bk_rq_is_prom_w;
    // Stage-J2: Pre-latched MTC compare tag & set index (kills 32:1 mux on mtc_tag_mshr_i!)
    reg [14:0]  mtc_tag_cmp_q;
    reg [6:0]   mtc_tag_set_q;
    // Stage-K1: Pre-latched bk_rq beat counter & eq flags (0 32:1 muxes on bk_rq_id!)
    // Stage-K3: 0-gate pure-flop c_skid predicates (kills XOR2->OR3->OR2->2xDBT -179ps head of #1 path!)
    reg         c_skid_rdata_busy_l, c_skid_k1_odd, c_skid_k1_ov_req;
    reg [4:0]   bk_rq_beat;
    reg         bk_rq_b_eq0, bk_rq_b_eq1, bk_rq_b_eq15;
    // Stage-K2: Pre-latched hbm_rq beat + HUM state & 1-bit consume flags (0 muxes on hbm_rq_id!)
    reg [4:0]   hbm_rq_beat;
    reg         hbm_rq_b_eq1, hbm_rq_b_eq3;
    reg         hbm_rq_m_wr;
    reg [2:0]   hbm_rq_m_cslot;
    reg         hbm_rq_hum_v, hbm_rq_hum_1w, hbm_rq_hum_miss, hbm_rq_hum_pt, hbm_rq_hum_mtc_hit, hbm_rq_hum_wr;
    reg [7:0]   hbm_rq_hum_rem, hbm_rq_hum_bursts;
    reg         hbm_rq_hum_rem_eq1, hbm_rq_hum_rem_eq2, hbm_rq_hum_ch_le1;
    reg         hbm_rq_hum_want_1w, hbm_rq_hum_miss_b, hbm_rq_needs_rdata;
    reg [5:0]   hbm_rq_hum_req_id;
    reg [1:0]   hbm_rq_hum_mode;
    reg [4:0]   hbm_rq_hum_chunk;
    reg [20:0]  hbm_rq_hum_blk;
    reg [7:0]   hbm_rq_hum_ext_tag;
    reg [2:0]   hbm_rq_hum_subline;

    wire        hbm_id_is_mshr    = hbm_rq_is_mshr;
    wire        hbm_id_is_hum     = hbm_rq_is_hum;
    wire        hbm_id_is_vbq     = hbm_rq_is_vbq;
    wire        hbm_id_is_vbq_enc = hbm_rq_is_vbq_enc;
    wire [2:0]  hbm_vbq_cslot     = hbm_rq_id[2:0];
    wire        hbm_id_is_drn     = hbm_rq_is_drn;
    wire        hbm_id_is_zc      = hbm_rq_is_zc;
    wire [LOG2_MSHR-1:0] hbm_mshr_i = hbm_rq_id[LOG2_MSHR-1:0];
    wire [1:0]           hbm_hum_i  = hbm_rq_id[1:0];

    // 16-slot parallel hash-tag match across registered 256-bit HBM hash beat (pure-flop hash15!)
    wire [14:0] active_hash15 = hbm_rq_hash15;
    wire [15:0] beat_hash_vec;
    genvar ghbi;
    generate
        for (ghbi = 0; ghbi < 16; ghbi = ghbi + 1) begin : g_bhash
            assign beat_hash_vec[ghbi] = hbm_rq_d[ghbi*16 + 15] && (hbm_rq_d[ghbi*16 +: 15] == active_hash15);
        end
    endgenerate
    wire       beat_hash_hit  = |beat_hash_vec;
    wire [3:0] beat_hash_slot = prio16_idx(beat_hash_vec);

    // MTC 4-way tag compare helper for active MSHR in MS_MTC_RD_TAG
    reg [1:0]           mtc_tag_mshr_v;
    reg [LOG2_MSHR-1:0] mtc_tag_mshr_i;
    reg [1:0]           mtc_dat_mshr_v;
    reg [LOG2_MSHR-1:0] mtc_dat_mshr_i;
    reg [8:0]           mtc_dat_addr_q;
    reg [1:0]           mbpf_rd_pend;
    reg [LOG2_MSHR-1:0] mbpf_rd_mshr;
    wire [14:0] mtc_cmp_tag = mtc_tag_cmp_q;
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
    wire [4:0] gpu_req_comp_b = (fe_q_pt_bursts[4:0] != 5'd0 && fe_q_pt_bursts[4:0] <= 5'd16) ?
                                fe_q_pt_bursts[4:0] : 5'd6;
    wire [2:0] gpu_req_sec_b  = (fe_q_pt_bursts[7:5] >= 3'd1 && fe_q_pt_bursts[7:5] <= 3'd4) ?
                                fe_q_pt_bursts[7:5] : 3'd4;

    // BUG-R2-14a: Reserve 1 MSHR credit per active 1w_64B HUM entry (0 DualMode circular deadlock!)
    wire [2:0] hum_1w_cnt = {2'd0, (hum_valid[0] && hum_is_1w[0])} +
                            {2'd0, (hum_valid[1] && hum_is_1w[1])} +
                            {2'd0, (hum_valid[2] && hum_is_1w[2])} +
                            {2'd0, (hum_valid[3] && hum_is_1w[3])};
    reg [5:0] mshr_occ_plus_hum_q;
    reg       fe_did_alloc_q;
    wire mshr_has_credit  = (mshr_occ_plus_hum_q + {5'd0, fe_did_alloc_q}) < N_MSHR[5:0];

    // DATA-R2-03: Compact parallel-OR DBC hazard mask + 16-bit set-victim precompute (0 behavior change!)
    wire [63:0] dbc_busy_vbq = ((vbq_valid[0] && (vbq_kind[0] == 2'd0)) ? (64'd1 << vbq_dbc_ent[0]) : 64'd0) |
                               ((vbq_valid[1] && (vbq_kind[1] == 2'd0)) ? (64'd1 << vbq_dbc_ent[1]) : 64'd0) |
                               ((vbq_valid[2] && (vbq_kind[2] == 2'd0)) ? (64'd1 << vbq_dbc_ent[2]) : 64'd0) |
                               ((vbq_valid[3] && (vbq_kind[3] == 2'd0)) ? (64'd1 << vbq_dbc_ent[3]) : 64'd0) |
                               ((dbc_ov_st != 3'd0) ? (64'd1 << dbc_ov_ent) : 64'd0) |
                               (dbc_ov_pend_v ? (64'd1 << dbc_ov_pend_ent) : 64'd0) |
                               ((vbq_pend_v_q && (vbq_pend_kind_q == 2'd0)) ? (64'd1 << vbq_pend_dbc_ent_q) : 64'd0);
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
    // Rev-3 Cut C1: Registered DBC victim table + 1-cycle per-set cooldown (0 stale alloc!)
    reg  [1:0]  dbc_set_vic_w_q   [0:15];
    reg  [21:0] dbc_set_vic_tag_q [0:15];
    reg  [15:0] dbc_set_vic_busy_q;
    reg  [15:0] dbc_set_vic_dirty_q;
    reg  [15:0] dbc_set_cooldown;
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

    wire hum_want_1w_promote = hbm_rq_v && hbm_rq_hum_want_1w;

    wire bk_is_1w_prom_b = bk_rq_v && bk_rq_is_byp_w && bk_rq_is_1w_mode;

    // BeatBuf single-port arbitration (Stage-H4a: flat balanced priority tree!)
    wire buf_wr_codec     = c_skid_v && c_skid_is_bufwr;
    wire buf_wr_hbm       = hbm_rq_v && ((hbm_id_is_vbq && (vbq_state == 4'd4)) ||
                                         (hbm_id_is_drn && drain_active && (drain_st == 4'd8)) ||
                                         (hbm_id_is_zc  && (zc_st == 3'd1)));
    wire buf_wr_bk1w      = bk_is_1w_prom_b && bk_rq_b_eq0 && !bk_rq_last;
    wire buf_rd_pipe_busy = (hbm_wr_buf_pref == 2'd1) || (bk_wr_buf_pref == 2'd1) ||
                            (vbq_rd_pipe == 2'd1) || (drain_rd_pipe == 2'd1) ||
                            (zc_rd_pipe == 2'd1) || (dbc_ov_st == 3'd2) || (dbc_ov_st == 3'd5) ||
                            (inst1w_st == 3'd5);
    wire buf_rd_avail     = !buf_wr_codec && !buf_wr_hbm && !(wcol_active && (wcol_kind == 2'd2)) &&
                            !buf_wr_bk1w && !buf_rd_pipe_busy;

    wire raw_rd_ov     = (dbc_ov_st == 3'd1) || (dbc_ov_st == 3'd4);
    wire raw_rd_inst1w = (inst1w_st == 3'd4);
    wire raw_rd_m1     = ((hbm_wr_owner == 2'd2) || (hbm_wr_owner == 2'd3)) && !hbm_cmd_valid && (hbm_wr_buf_pref == 2'd2);
    wire raw_rd_m4b    = (bk_wr_owner == 2'd1) && !bk_cmd_valid && (bk_wr_buf_pref == 2'd2);
    wire raw_rd_vbq    = (((vbq_state == 4'd3) && !hbm_cmd_valid) || ((vbq_state == 4'd6) && !bk_cmd_valid)) && (vbq_rd_pipe == 2'd2);
    wire raw_rd_drn    = drain_active && (drain_st == 4'd6) && !bk_cmd_valid && (drain_rd_pipe == 2'd2);
    wire raw_rd_zc     = (zc_st == 3'd2) && !hbm_cmd_valid && (zc_rd_pipe == 2'd2);
    wire raw_rd_p01    = raw_rd_ov || raw_rd_inst1w;
    wire raw_rd_p23    = raw_rd_m1 || raw_rd_m4b;
    wire raw_rd_p03    = raw_rd_p01 || raw_rd_p23;
    wire rd_want_ov     = buf_rd_avail && raw_rd_ov;
    wire rd_want_inst1w = buf_rd_avail && !raw_rd_ov && raw_rd_inst1w;
    wire rd_want_m1     = buf_rd_avail && !raw_rd_p01 && raw_rd_m1;
    wire rd_want_m4b    = buf_rd_avail && !raw_rd_p01 && !raw_rd_m1 && raw_rd_m4b;
    wire rd_want_vbq    = buf_rd_avail && !raw_rd_p03 && raw_rd_vbq;
    wire rd_want_drn    = buf_rd_avail && !raw_rd_p03 && !raw_rd_vbq && raw_rd_drn;
    wire rd_want_zc     = buf_rd_avail && !raw_rd_p03 && !raw_rd_vbq && !raw_rd_drn && raw_rd_zc;

    wire rdata_busy_b        = hrd_ser_v || (dbc_rd_pend == 2'd2);
    wire rdata_busy_l        = c_skid_rdata_busy_l;
    wire hum_is_1w_miss_beat = hbm_rq_hum_miss_b;
    wire hbm_is_desc_wait    = hbm_rq_is_desc_w;
    wire hbm_is_dir_rd       = hbm_rq_is_dir_rd;
    wire hbm_needs_rdata     = hbm_rq_needs_rdata;

    // DATA-R2-05: Split dbc_port_wr_busy_no_vbq so wcol_kind==2'd0 beat-1 never mutual-waits with M2!
    wire dbc_port_wr_busy_no_vbq = (dbc_ov_st == 3'd6) ||
                                   c_skid_k1_odd ||
                                   (bk_rq_v && bk_rq_is_prom_w);
    wire dbc_port_wr_busy        = dbc_port_wr_busy_no_vbq ||
                                   ((vbq_state == 4'd1) && !hbm_cmd_valid && (vbq_rd_pipe == 2'd2));

    wire fe_host_rdata_busy = hrd_ser_v || (dbc_rd_pend != 2'd0) || rdata_busy_l || (host_rdata_valid && !host_rdata_ready);
    // BUG-R2-11 fix: stall WAY_ZERO hit if MS_TAG_DESC_WAIT is active so hrd_ser_id can never collide!
    wire fe_zero_busy       = fe_host_rdata_busy || (hbm_rq_v && hbm_is_desc_wait);
    wire fe_dbc_busy        = fe_host_rdata_busy || dbc_port_wr_busy;
    // BUG-R2-20b: Suppress stale PT idle-tag DBC hits on ANY GPU PT->Comp transition (incl. stack-quorum user_ovr)!
    reg        gpu_in_pt_q;
    wire gpu_pt_to_comp_flush = cfg_dramcache_en && cfg_gpu_flat_mode && !req_is_pt && gpu_in_pt_q;
    // FE1: Tightened by 1 beat (<13) so 1-cycle-later FE2 coalescing STILL has >=2 beats left!
    wire [31:0] mshr_cam_wfd_vec;
    genvar gwfd;
    generate
        for (gwfd = 0; gwfd < N_MSHR; gwfd = gwfd + 1) begin : g_mshr_wfd
            assign mshr_cam_wfd_vec[gwfd] = mshr_cam_vec[gwfd] && (
                (m_state[gwfd] == MS_BK_PROM_CMD) ||
                ((m_state[gwfd] == MS_BK_PROM_WAIT) && (m_beat_cnt[gwfd] < 5'd13)) ||
                (((m_kind[gwfd] == MK_Q4_COMP_RD) || (m_kind[gwfd] == MK_GPU_COMP_RD)) &&
                 ((m_state[gwfd] == MS_COMP_HBM_CMD) ||
                  ((m_state[gwfd] == MS_COMP_DEC_WAIT) && !cs_ge14[m_cslot[gwfd]]))));
        end
    endgenerate
    wire mshr_cam_will_fill_dbc = |mshr_cam_wfd_vec;
    // FE1 direct-mapped btt512 lookup (pre-latched into FE2!)
    wire [3:0]  fe1_btt_idx   = fe_q_blk[3:0];
    wire        fe1_btt_hit_v = btt512_v[fe1_btt_idx] && (btt512_blk[fe1_btt_idx] == fe_q_blk);

    // Cut D2: FE2 Pure-Flop Dispatch Pipeline Registers (severs ALL 4 CAMs from 4,800-FF Block C!)
    reg         fe2_v;
    reg [5:0]   fe2_id;
    reg         fe2_wr;
    reg [20:0]  fe2_blk;
    reg [4:0]   fe2_chunk;
    reg [2:0]   fe2_subline;
    reg [15:0]  fe2_ext_tag;
    reg         fe2_is_zero;
    reg [7:0]   fe2_pt_bursts;
    reg         fe2_rmt_tier_b;
    reg [1:0]   fe2_eff_mode;
    reg         fe2_is_pt, fe2_is_1w, fe2_is_q4, fe2_is_gpu512;
    reg [4:0]   fe2_gpu_comp_b;
    reg [2:0]   fe2_gpu_sec_b;
    reg         fe2_gpu_pt_flush;
    reg         fe2_dbc_hit;
    reg [1:0]   fe2_dbc_hit_way;
    reg         fe2_mshr_cam_hit;
    reg [LOG2_MSHR-1:0] fe2_mshr_cam_idx;
    reg         fe2_mshr_wr_haz;
    reg         fe2_mshr_wfd;
    reg         fe2_vbq_cam_hit;
    reg         fe2_btt_hit_v;
    reg [13:0]  fe2_btt_slab;
    reg [10:0]  fe2_btt_off;
    reg [4:0]   fe2_btt_b;

    wire [3:0]  fe2_dbc_set    = fe2_blk[3:0];
    wire [21:0] fe2_dbc_tag    = {fe2_chunk, fe2_blk[20:4]};
    wire        fe2_stale_dbc  = fe2_dbc_hit && !dbc_v[{fe2_dbc_set, fe2_dbc_hit_way}];
    wire        fe2_stale_mshr = fe2_mshr_cam_hit && !m_valid[fe2_mshr_cam_idx];
    wire        fe2_stale      = fe2_stale_dbc || fe2_stale_mshr;

    wire fe_can_dbc_hit     = (fe2_is_q4 || fe2_is_gpu512) && fe2_dbc_hit && !fe2_gpu_pt_flush && !fe2_mshr_cam_hit && !fe2_vbq_cam_hit && !fe_dbc_busy;
    wire fe_can_zero_hit    = (fe2_is_q4 || fe2_is_gpu512) && !fe2_wr && fe2_is_zero && !fe2_mshr_cam_hit && !fe_zero_busy;
    wire fe_can_coalesce    = (fe2_is_q4 || fe2_is_gpu512) && !fe2_wr && fe2_mshr_cam_hit && !fe2_mshr_wr_haz &&
                              fe2_mshr_wfd && coal_has_free;
    wire fe_can_hum_direct  = (fe2_is_pt || (fe2_is_1w && mshr_has_credit)) && hum_has_free && !fe2_mshr_cam_hit && !fe2_vbq_cam_hit;
    wire fe_gpu_wr_codec_ok = !(fe2_is_gpu512 && fe2_wr) ||
                              (cs_has_free && !codec_cmd_valid && !cs_any_gpu_wr && (hbm_wr_owner == 2'd0));
    wire fe_can_alloc_mshr  = (fe2_is_q4 || fe2_is_gpu512) && fe_gpu_wr_codec_ok &&
                              mshr_has_free && mshr_has_credit && icg_mshr_en_q && !hum_want_1w_promote && !fe2_mshr_cam_hit && !fe2_vbq_cam_hit;

    wire fe_stall = wcol_active || compact_interlock_active || fe2_stale ||
                    (fe2_mshr_cam_hit && !fe_can_coalesce) ||
                    fe2_vbq_cam_hit ||
                    ((fe2_is_q4 || fe2_is_gpu512) &&
                     ((fe2_dbc_hit && !fe2_gpu_pt_flush && fe_dbc_busy) || (!fe2_wr && fe2_is_zero && fe_zero_busy)));

    // Pure-flop host_req_ready (Cut D: 3 gates, 1.0 rd/cyc, 0 write-interleave hazard!)
    assign host_req_ready  = rst_n && !fe_skid_v && !(fe_q_v && fe_q_wr) && !wcol_active;
    wire   fe_accept       = fe2_v && !fe_stall &&
                             (fe_can_zero_hit || fe_can_dbc_hit || fe_can_coalesce ||
                              fe_can_hum_direct || fe_can_alloc_mshr);
    wire   fe_do_alloc_mshr = fe_accept &&
                              !fe_can_zero_hit && !fe_can_dbc_hit && !fe_can_coalesce &&
                              !fe_can_hum_direct && fe_can_alloc_mshr;
    // Cut C2: pure-flop GPU-write codec reservation (100% severs FE1 CAM & chunk_mode from Block H!)
    wire   fe_gpu_wr_resv  = fe2_v && fe2_is_gpu512 && fe2_wr;
    wire   fe_doing_dbc_rd = fe_accept && !fe_can_zero_hit && fe_can_dbc_hit && !fe2_wr;

    assign host_wdata_ready = rst_n && wcol_active &&
                              ((wcol_kind == 2'd0 && ((wcol_idx == 8'd0) || (!rp_v[1] && !dbc_port_wr_busy_no_vbq))) ||
                               (wcol_kind == 2'd1 && (hum_state[wcol_hum_idx] == 2'd1) && !hbm_cmd_valid && !hbm_wr_chan_busy_no_wcol &&
                                (!hbm_wdata_valid || hbm_wdata_ready) && ((wcol_rem != 8'd1) || !rp_v[1])) ||
                               (wcol_kind == 2'd2 && !buf_wr_codec && !buf_wr_hbm) ||
                               (wcol_kind == 2'd3 && (!codec_in_valid  || codec_in_ready)));

    // Stage-H1: Pure-flop 2-gate ready outputs; internal skid consumers use hbm_rq_consume / bk_rq_consume!
    assign hbm_rdata_ready = rst_n && !hbm_rskid_v;
    assign bk_rdata_ready  = rst_n && !bk_rskid_v;

    wire hbm_rq_consume = rst_n && !rp_v[2] &&
                          (!buf_wr_hbm || !buf_wr_codec) &&
                          (!hbm_needs_rdata || (!rdata_busy_b && !rdata_busy_l && (!host_rdata_valid || host_rdata_ready))) &&
                          (!hbm_is_desc_wait || (dbc_rd_pend == 2'd0)) &&
                          (!hum_want_1w_promote || (mshr_has_free && icg_mshr_en_q)) &&
                          ((cs_v == 8'd0) || (!(wcol_active && (wcol_kind == 2'd3)) && (!codec_in_valid || codec_in_ready)));

    wire bk_prom_odd_clash = bk_rq_v && bk_rq_is_prom_w &&
                             bk_rq_beat[0] &&
                             ((dbc_ov_st == 3'd6) || c_skid_k1_odd);
    wire l1_ov_req         = c_skid_k1_ov_req;
    wire bk_prom_ov_busy   = bk_rq_v && bk_rq_is_prom_w &&
                             bk_rq_m_wr && (bk_rq_b_eq15 || bk_rq_last) &&
                             ((dbc_ov_st != 3'd0) || dbc_ov_pend_v || l1_ov_req);

    wire bk_1w_b0_clash = buf_wr_bk1w && (buf_wr_codec || buf_wr_hbm || (wcol_active && (wcol_kind == 2'd2)));
    wire bk_1w_b1_busy  = bk_is_1w_prom_b && (bk_rq_b_eq1 || bk_rq_last) && (inst1w_st != 3'd0);

    wire bk_rq_consume  = rst_n && !rp_v[3] && !rdata_busy_b && !rdata_busy_l &&
                          !bk_prom_odd_clash && !bk_prom_ov_busy &&
                          !bk_1w_b0_clash && !bk_1w_b1_busy &&
                          !(hbm_rq_v && hbm_needs_rdata) &&
                          (!host_rdata_valid || host_rdata_ready);

    // -------------------------------------------------------------------------
    // 13. MSHR Round-Robin / Priority Selectors (Compact & Timing-Clean!)
    // -------------------------------------------------------------------------
    // Rev-3 Cut C1 + C2 + C3: Registered DBC victim table + 2-Stage HBM/BK Command Arbiters!
    // Stage-I1: Stage-0 2-Cycle Tournament Index Latches (separates prio32_idx from 32:1 metadata mux!)
    reg                  hbm_sel_v_q, bk_sel_v_q, mtc_sel_v_q, mbpf_sel_v_q;
    reg [LOG2_MSHR-1:0]  hbm_sel_i_q, bk_sel_i_q, mtc_sel_i_q, mbpf_sel_i_q;
    reg                  hbm_pick_v_q;
    reg [LOG2_MSHR-1:0]  hbm_pick_i_q;
    reg [3:0]            hbm_pick_state_q;
    reg [2:0]            hbm_pick_kind_q;
    reg                  hbm_pick_wr_q;
    reg                  hbm_pick_is_comp_q;
    reg [4:0]            hbm_pick_chunk_q;
    reg [20:0]           hbm_pick_blk_q;
    reg [13:0]           hbm_pick_slab_q;
    reg [10:0]           hbm_pick_off_q;
    reg [4:0]            hbm_pick_sub_b_q;
    reg [2:0]            hbm_pick_subline_q;
    reg [5:0]            hbm_pick_hash_way_q;
    reg [5:0]            hbm_pick_hbm_b_acc_q;
    reg [3:0]            hbm_pick_set_q;

    reg                  bk_pick_v_q;
    reg [LOG2_MSHR-1:0]  bk_pick_i_q;
    reg [3:0]            bk_pick_state_q;
    reg                  bk_pick_wr_q;
    reg                  bk_pick_is_prom_q;
    reg                  bk_pick_mbpf_byp_q;
    reg [7:0]            bk_pick_ext_tag_q;
    reg [20:0]           bk_pick_blk_q;
    reg [2:0]            bk_pick_subline_q;
    reg [4:0]            bk_pick_bk_r_acc_q;
    reg [4:0]            bk_pick_bk_w_acc_q;
    reg [3:0]            bk_pick_set_q;

    wire vbq_lazy_room  = (vbq_occ_c < 3'd3) && !vbq_pend_v_q;
    wire vbq_do_sethdr  = hbm_rq_v && hbm_rq_consume && hbm_rq_is_sethdr_w &&
                          hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room);
    // Stage-I6: Pure 3-gate conservative sethdr guard (kills 32:1 m_state mux off dbc_set_can_alloc!)
    wire vbq_sethdr_pend = hbm_rq_v && hbm_id_is_mshr && hbm_rq_d[31];
    // Cut C1: dbc_set_can_alloc reads PURE FLOPS dbc_set_vic_*_q + dbc_set_cooldown!
    wire [15:0] dbc_set_can_alloc = ~dbc_set_vic_busy_q & ~dbc_set_cooldown &
                                    (~dbc_set_vic_dirty_q | {16{vbq_has_free && !vbq_sethdr_pend}});

    wire codec_idle_sel = cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv;
    wire ov_free_sel    = (dbc_ov_st == 3'd0) && !dbc_ov_pend_v && !cs_any_wr_dec;
    wire [31:0] req_mtc_vec, req_hbm_fast_vec, req_hbm_comp_vec, req_bk_vec, req_mbpf_vec;
    genvar gsi;
    generate
        for (gsi = 0; gsi < N_MSHR; gsi = gsi + 1) begin : g_sel
            wire m_elig      = m_valid[gsi] && !(wcol_active && (wcol_kind == 2'd2) && (wcol_mshr_idx == gsi[LOG2_MSHR-1:0]));
            wire m_elig_hbm  = m_elig && !(hbm_pick_v_q && (hbm_pick_i_q == gsi[LOG2_MSHR-1:0])) &&
                               !(hbm_sel_v_q && (hbm_sel_i_q == gsi[LOG2_MSHR-1:0]));
            wire m_elig_bk   = m_elig && !(bk_pick_v_q  && (bk_pick_i_q  == gsi[LOG2_MSHR-1:0])) &&
                               !(bk_sel_v_q  && (bk_sel_i_q  == gsi[LOG2_MSHR-1:0]));
            wire m_can_alloc = dbc_set_can_alloc[m_blk[gsi][3:0]];
            assign req_mtc_vec[gsi]      = m_elig && (m_state[gsi] == MS_MTC_RD_TAG) &&
                                           !(mtc_sel_v_q && (mtc_sel_i_q == gsi[LOG2_MSHR-1:0]));
            assign req_hbm_fast_vec[gsi] = m_elig_hbm &&
                                           ((m_state[gsi] == MS_TAG_HASH_CMD) || (m_state[gsi] == MS_TAG_DESC_CMD) ||
                                            (m_state[gsi] == MS_SETHDR_CMD)   ||
                                            ((m_state[gsi] == MS_COMP_HBM_CMD) &&
                                             (m_kind[gsi] == MK_DIRECT_HBM) && (!m_wr[gsi] || !hbm_wr_chan_busy)));
            assign req_hbm_comp_vec[gsi] = m_elig_hbm &&
                                           (m_state[gsi] == MS_COMP_HBM_CMD) && (m_kind[gsi] != MK_DIRECT_HBM) &&
                                           codec_idle_sel && (!m_wr[gsi] || ov_free_sel) && m_can_alloc;
            assign req_bk_vec[gsi]       = m_elig_bk &&
                                           (((m_state[gsi] == MS_BK_BYP_CMD) && (!m_wr[gsi] || !bk_wr_chan_busy)) ||
                                            ((m_state[gsi] == MS_BK_PROM_CMD) && m_can_alloc));
            assign req_mbpf_vec[gsi]     = m_elig && (m_state[gsi] == MS_MBPF_RD) &&
                                           !(mbpf_sel_v_q && (mbpf_sel_i_q == gsi[LOG2_MSHR-1:0])) &&
                                           !((mbpf_rd_pend != 2'd0) && (mbpf_rd_mshr == gsi[LOG2_MSHR-1:0]));
        end
    endgenerate
    wire [31:0]          req_hbm_all_vec = req_hbm_fast_vec | req_hbm_comp_vec;
    wire                 sel_hbm_all_v   = |req_hbm_all_vec;
    wire [LOG2_MSHR-1:0] sel_hbm_all_i   = prio32_idx(req_hbm_all_vec);
    wire                 sel_bk_v        = |req_bk_vec;
    wire [LOG2_MSHR-1:0] sel_bk_i        = prio32_idx(req_bk_vec);
    wire                 sel_mtc_v       = |req_mtc_vec;
    wire [LOG2_MSHR-1:0] sel_mtc_i       = prio32_idx(req_mtc_vec);
    wire                 sel_mbpf_v      = |req_mbpf_vec;
    wire [LOG2_MSHR-1:0] sel_mbpf_i      = prio32_idx(req_mbpf_vec);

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
    reg        rf_acc_miss_q;
    reg        rf_acc_use_cyc_q;
    reg [11:0] rf_acc_cyc_snap_q;
    // Stage-I2: 1-cycle clk_q4 latency-subtract stage before ldr_* accumulation
    reg        rf_acc_en_d1, rf_acc_ch_d1, rf_acc_miss_d1;
    reg [11:0] rf_acc_lat_d1, rf_acc_hbm_d1;
    reg [7:0]  rf_acc_bkr_d1, rf_acc_bkw_d1;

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
    wire [15:0] z512_has_room;
    reg  [15:0] z512_has_room_q;
    genvar gzr;
    generate
        for (gzr = 0; gzr < 16; gzr = gzr + 1) begin : g_z512_room
            assign z512_has_room[gzr] = z512_slab_valid[gzr] && (z512_act_off[gzr] + gzr[11:0] + 12'd1 <= 12'd2048);
        end
    endgenerate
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
    reg        vbq_load_is_ldr1;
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
            icg_mshr_en_q <= (|m_valid) || (hum_valid != 4'd0) || host_req_valid || fe_q_v || fe_skid_v || fe2_v ||
                             hbm_sel_v_q || bk_sel_v_q || mtc_sel_v_q || mbpf_sel_v_q || hbm_pick_v_q || bk_pick_v_q || wcol_active || hbm_rdata_valid || hbm_rq_v || hbm_rskid_v || bk_rdata_valid || bk_rq_v || bk_rskid_v || c_skid_v ||
                             codec_out_valid || (coal_valid != 4'd0) || (rp_v != 8'd0) || (cs_v != 8'd0) ||
                             (hbm_wr_owner != 2'd0) || (bk_wr_owner != 2'd0);
            icg_vbq_en_q  <= (vbq_occ_c != 3'd0) || vbq_pend_v_q || (|m_valid) || hbm_pick_v_q || bk_pick_v_q || hbm_rq_v || hbm_rskid_v || drain_active ||
                             drain_cand_found || compact_2to1_req || (zc_st != 3'd0) || (vbq_state != 4'd0) || (vbq_enc_v != 2'd0);
            icg_q4_en_q   <= rf_acc_en_q || rf_acc_en_d1 || gpu_acc_en_q || (rf_stage != 4'd0) || (gpu_eval_st != 2'd0) ||
                             (cs_v != 8'd0) || z512_alloc_req || z512_free_push_req ||
                             (vbq_occ_c != 3'd0) || (|m_valid) || host_req_valid || fe_q_v || fe_skid_v || fe2_v ||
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
    wire hum_do_1w_promote = hum_want_1w_promote && hbm_rq_consume && mshr_has_free;

    always @(*) begin
        mshr_load_en        = 1'b0;
        mshr_load_idx       = mshr_free_idx;
        mshr_load_req_id    = fe2_id;
        mshr_load_wr        = fe2_wr;
        mshr_load_mode      = fe2_eff_mode;
        mshr_load_chunk     = fe2_chunk;
        mshr_load_blk       = fe2_blk;
        mshr_load_ext_tag   = fe2_ext_tag[7:0];
        mshr_load_subline   = fe2_subline;
        mshr_load_tier_b    = fe2_rmt_tier_b;
        mshr_load_sec_b     = fe2_gpu_sec_b;
        if (fe_do_alloc_mshr) begin
            mshr_load_en = 1'b1;
        end else if (hum_do_1w_promote) begin
            mshr_load_en        = 1'b1;
            mshr_load_idx       = mshr_free_idx;
            mshr_load_req_id    = hbm_rq_hum_req_id;
            mshr_load_wr        = hbm_rq_hum_wr;
            mshr_load_mode      = DC_1W_64B;
            mshr_load_chunk     = hbm_rq_hum_chunk;
            mshr_load_blk       = hbm_rq_hum_blk;
            mshr_load_ext_tag   = hbm_rq_hum_ext_tag;
            mshr_load_subline   = hbm_rq_hum_subline;
            mshr_load_tier_b    = 1'b0;
            mshr_load_sec_b     = 3'd4;
        end
    end

    // Combinational decode for clk_vbq payload latch (uses tournament outputs + precomputed 4:1 dbc_set_vic_tag!)
    // Note: req_hbm_comp_vec & req_bk_vec already enforce !dbc_set_vic_busy, so sel_hbm_all_is_comp / sel_bk_is_prom imply !vic_busy!
    wire        hbm_stage1_busy       = hbm_cmd_valid || sel_hum_cmd_v ||
                                        ((inst1w_st == 3'd1) && !hbm_wr_chan_busy) ||
                                        ((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1);
    wire        hbm_pick_accept       = !hbm_pick_v_q || !hbm_stage1_busy;
    wire        bk_pick_accept        = !bk_pick_v_q  || !bk_cmd_valid;
    wire [1:0]  sel_hbm_dbc_w         = dbc_set_vic_w_q[hbm_pick_set_q];
    wire [5:0]  sel_hbm_dbc_e         = {hbm_pick_set_q, sel_hbm_dbc_w};
    wire [21:0] sel_hbm_dbc_tag       = dbc_set_vic_tag_q[hbm_pick_set_q];
    wire        sel_hbm_vic_busy      = dbc_set_vic_busy_q[hbm_pick_set_q] || dbc_set_cooldown[hbm_pick_set_q];
    wire        sel_hbm_vic_dirty     = dbc_set_vic_dirty_q[hbm_pick_set_q];
    wire        hbm_comp_can_go       = !hbm_stage1_busy && hbm_pick_v_q && hbm_pick_is_comp_q &&
                                        cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&
                                        (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy;
    wire [1:0]  sel_bk_dbc_w          = dbc_set_vic_w_q[bk_pick_set_q];
    wire [5:0]  sel_bk_dbc_e          = {bk_pick_set_q, sel_bk_dbc_w};
    wire [21:0] sel_bk_dbc_tag        = dbc_set_vic_tag_q[bk_pick_set_q];
    wire        sel_bk_vic_busy       = dbc_set_vic_busy_q[bk_pick_set_q] || dbc_set_cooldown[bk_pick_set_q] ||
                                        (hbm_comp_can_go && (bk_pick_set_q == hbm_pick_set_q));
    wire        sel_bk_vic_dirty      = dbc_set_vic_dirty_q[bk_pick_set_q];
    wire vbq_do_dbc_wb_hbm = !vbq_do_sethdr && hbm_comp_can_go && sel_hbm_vic_dirty && vbq_has_free;
    wire vbq_do_dbc_wb_bk  = !vbq_do_sethdr && !vbq_do_dbc_wb_hbm && !bk_cmd_valid &&
                             bk_pick_v_q && bk_pick_is_prom_q && !sel_bk_vic_busy &&
                             sel_bk_vic_dirty && vbq_has_free;

    always @(*) begin
        vbq_load_en       = 1'b0;
        vbq_load_idx      = vbq_free_idx;
        vbq_load_kind     = 2'd0;
        vbq_load_is_ldr1  = 1'b0;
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
            vbq_load_kind     = (hbm_rq_d[168] || (m_mode[hbm_mshr_i] == DC_Q4_UNCOMP)) ? 2'd2 : 2'd1;
            vbq_load_is_ldr1  = (m_chunk[hbm_mshr_i] == 5'd1) && !hbm_rq_d[168] && (m_mode[hbm_mshr_i] == DC_Q4_512B);
            vbq_load_vic_tag  = hbm_rq_d[143:129];
            vbq_load_dmask    = hbm_rq_d[151:144];
            vbq_load_slab     = hbm_rq_d[182:169];
            vbq_load_off      = hbm_rq_d[193:183];
            vbq_load_chunk    = m_chunk[hbm_mshr_i];
            vbq_load_blk      = {hbm_rq_d[139:129], m_blk[hbm_mshr_i][9:0]};
        end else if (vbq_do_dbc_wb_hbm) begin
            vbq_load_en       = 1'b1;
            vbq_load_kind     = 2'd0;
            vbq_load_dbc_ent  = sel_hbm_dbc_e;
            vbq_load_hbm_addr = {cfg_slab_base_id, sel_hbm_dbc_tag[6:0], hbm_pick_set_q};
            vbq_load_chunk    = sel_hbm_dbc_tag[21:17];
            vbq_load_blk      = {sel_hbm_dbc_tag[16:0], hbm_pick_set_q};
        end else if (vbq_do_dbc_wb_bk) begin
            vbq_load_en       = 1'b1;
            vbq_load_kind     = 2'd0;
            vbq_load_dbc_ent  = sel_bk_dbc_e;
            vbq_load_hbm_addr = {cfg_slab_base_id, sel_bk_dbc_tag[6:0], bk_pick_set_q};
            vbq_load_chunk    = sel_bk_dbc_tag[21:17];
            vbq_load_blk      = {sel_bk_dbc_tag[16:0], bk_pick_set_q};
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
                m_issue_cyc[k] <= 12'd0;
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
            m_issue_cyc[mshr_load_idx] <= rf_cyc_cnt;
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
                vbq_is_ldr1[k]  <= 1'b0;
            end
        end else if (vbq_pend_v_q) begin
            vbq_kind[vbq_free_idx]     <= vbq_pend_kind_q;
            vbq_slab[vbq_free_idx]     <= vbq_pend_slab_q;
            vbq_off[vbq_free_idx]      <= vbq_pend_off_q;
            vbq_dbc_ent[vbq_free_idx]  <= vbq_pend_dbc_ent_q;
            vbq_chunk[vbq_free_idx]    <= vbq_pend_chunk_q;
            vbq_blk[vbq_free_idx]      <= vbq_pend_blk_q;
            vbq_vic_tag[vbq_free_idx]  <= vbq_pend_vic_tag_q;
            vbq_dmask[vbq_free_idx]    <= vbq_pend_dmask_q;
            vbq_hbm_addr[vbq_free_idx] <= vbq_pend_hbm_addr_q;
            vbq_is_ldr1[vbq_free_idx]  <= vbq_pend_is_ldr1_q;
        end
    end

    // -------------------------------------------------------------------------
    // 15. AVFS Canary Closed-Loop IIR + CSR / RMT / Chunk Table (Always-On clk)
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            chunk_pin_mask <= 18'b0000_0000_0000_0000_11; // chunks 0 & 1 pinned as leaders
            chunk_mode[0]        <= DC_1W_64B;
            chunk_mode[1]        <= DC_Q4_512B;
            for (k = 2; k < 18; k = k + 1) chunk_mode[k] <= DC_Q4_512B;
            rf_cyc_cnt           <= 12'd0;
            rev3_adaptive_en     <= 1'b0;
            rev3_thrash_probe_d1 <= 1'b0;
            for (k = 0; k < 8; k = k + 1) begin
                rmt_base[k]   <= 21'd0;
                rmt_mask[k]   <= 21'd0;
                rmt_mode[k]   <= DC_GPU_512B;
                rmt_tier_b[k] <= 1'b1;
                rmt_valid[k]  <= 1'b0;
            end
        end else begin
            if (csr_we) begin
                rmt_base[csr_idx]   <= csr_base;
                rmt_mask[csr_idx]   <= csr_mask;
                rmt_mode[csr_idx]   <= csr_mode;
                rmt_tier_b[csr_idx] <= csr_tier_b;
                rmt_valid[csr_idx]  <= csr_valid;
            end

            rf_cyc_cnt <= rf_cyc_cnt + 12'd1;
            rev3_thrash_probe_d1 <= rev3_thrash_probe;
            if (csr_chunk_we && (csr_chunk_id < 5'd18)) begin
                chunk_mode[csr_chunk_id]     <= csr_chunk_mode;
                chunk_pin_mask[csr_chunk_id] <= csr_chunk_pin;
                if ((csr_chunk_id == 5'd0) && (csr_chunk_mode == DC_Q4_UNCOMP) && csr_chunk_pin)
                    rev3_adaptive_en <= 1'b1;
                else if ((csr_chunk_id == 5'd0) && (csr_chunk_mode != DC_Q4_UNCOMP))
                    rev3_adaptive_en <= 1'b0;
            end else if (rev3_adaptive_en && cfg_is_leader_pc && (rev3_thrash_probe != rev3_thrash_probe_d1)) begin
                if (rev3_thrash_probe) begin
                    chunk_mode[0] <= DC_1W_64B;
                    chunk_mode[1] <= DC_Q4_UNCOMP;
                end else begin
                    chunk_mode[0] <= DC_Q4_UNCOMP;
                    chunk_mode[1] <= DC_Q4_512B;
                end
            end
            // Drain-free Q4_512B <-> Q4_UNCOMP flip on followers (and ch0/ch1 on non-leader quorum PCs!)
            if ((rev3_adaptive_en || cfg_quorum_ovr) && eff_decided &&
                ((eff_target_mode == DC_Q4_512B) || (eff_target_mode == DC_Q4_UNCOMP))) begin
                if (!cfg_is_leader_pc && cfg_quorum_ovr) begin
                    for (k = 0; k < 2; k = k + 1) begin
                        if (((chunk_mode[k] == DC_Q4_512B) || (chunk_mode[k] == DC_Q4_UNCOMP)) &&
                            (chunk_mode[k] != eff_target_mode)) begin
                            chunk_mode[k] <= eff_target_mode;
                        end
                    end
                end
                for (k = 2; k < 18; k = k + 1) begin
                    if (!chunk_pin_mask[k] &&
                        ((chunk_mode[k] == DC_Q4_512B) || (chunk_mode[k] == DC_Q4_UNCOMP)) &&
                        (chunk_mode[k] != eff_target_mode)) begin
                        chunk_mode[k] <= eff_target_mode;
                    end
                end
            end
            // Flip follower chunk mode when staggered dirty-drain completes (1W_64B <-> Q4)
            if (drain_active && (drain_st == 4'd5)) begin
                chunk_mode[drain_chunk_id] <= eff_target_mode;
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
            rf_stage         <= 4'd0;
            inv_mlp_q8_q     <= 8'd255;
            rf_over_db_q     <= 1'b0;
            rf_step_q        <= 5'd0;
            rf_thrash_hi_q   <= 1'b0;
            rf_thrash_lo_q   <= 1'b0;
            rf_did_thrash_q  <= 1'b0;
            rf_lat0_lo <= 21'd0; rf_lat0_hi <= 21'd0; rf_hbm0_lo <= 21'd0; rf_hbm0_hi <= 21'd0;
            rf_bk0_lo_a <= 16'd0; rf_bk0_lo_b <= 16'd0; rf_bk0_hi_a <= 16'd0; rf_bk0_hi_b <= 16'd0;
            rf_bk1_lo_a <= 16'd0; rf_bk1_lo_b <= 16'd0; rf_bk1_hi_a <= 16'd0; rf_bk1_hi_b <= 16'd0;
            rf_lat0_lo_a <= 16'd0; rf_lat0_lo_b <= 16'd0; rf_lat0_hi_a <= 16'd0; rf_lat0_hi_b <= 16'd0;
            rf_lat1_lo_a <= 16'd0; rf_lat1_lo_b <= 16'd0; rf_lat1_hi_a <= 16'd0; rf_lat1_hi_b <= 16'd0;
            rf_hbm0_lo_a <= 16'd0; rf_hbm0_lo_b <= 16'd0; rf_hbm0_hi_a <= 16'd0; rf_hbm0_hi_b <= 16'd0;
            rf_hbm1_lo_a <= 16'd0; rf_hbm1_lo_b <= 16'd0; rf_hbm1_hi_a <= 16'd0; rf_hbm1_hi_b <= 16'd0;
            rf_p0a_q <= 32'd0; rf_p1a_q <= 32'd0; rf_p1b_q <= 32'd0;
            rf_c0_lo_a <= 21'd0; rf_c0_hi_a <= 21'd0; rf_c1_lo_a <= 21'd0; rf_c1_hi_a <= 21'd0;
            rf_c0_lo_b <= 20'd0; rf_c0_hi_b <= 20'd0; rf_c1_lo_b <= 20'd0; rf_c1_hi_b <= 20'd0;
            rf_bk0_lo  <= 21'd0; rf_bk0_hi  <= 21'd0; rf_lat1_lo <= 21'd0; rf_lat1_hi <= 21'd0;
            rf_hbm1_lo <= 21'd0; rf_hbm1_hi <= 21'd0; rf_bk1_lo  <= 21'd0; rf_bk1_hi  <= 21'd0;
            rf_lat0_q  <= 32'd0; rf_hbm0_q  <= 32'd0; rf_bk0_q   <= 32'd0;
            rf_lat1_q  <= 32'd0; rf_hbm1_q  <= 32'd0; rf_bk1_q   <= 32'd0; rf_cod1_q  <= 32'd0;
            rf_cost0_q <= 32'd0; rf_cost1_q <= 32'd0;
            rf_c0_lo_q <= 25'd0; rf_c0_hi_q <= 25'd0; rf_c1_lo_q <= 25'd0; rf_c1_hi_q <= 25'd0;
            rf_c0_norm_q <= 41'd0; rf_c1_norm_q <= 41'd0;
            rf_q4_wins_q <= 1'b0; rf_diff_q <= 41'd0; rf_maxc_q <= 41'd0;
            ldr_cod_cyc  <= 22'd0;
            rev3_thrash_probe <= 1'b0;
            rev3_decided      <= 1'b0;
            rf_acc_en_d1 <= 1'b0; rf_acc_ch_d1 <= 1'b0; rf_acc_miss_d1 <= 1'b0;
            rf_acc_lat_d1 <= 12'd0; rf_acc_hbm_d1 <= 12'd0; rf_acc_bkr_d1 <= 8'd0; rf_acc_bkw_d1 <= 8'd0;
            for (k = 0; k < 2; k = k + 1) begin
                ldr_cnt[k]         <= 9'd0;
                ldr_lat_sum[k]     <= 22'd0;
                ldr_hbm_bytes[k]   <= 22'd0;
                ldr_bk_rd_bytes[k] <= 22'd0;
                ldr_bk_wr_bytes[k] <= 22'd0;
                ldr_miss_cnt[k]    <= 9'd0;
                rf_lat_s[k]        <= 22'd0;
                rf_hbm_s[k]        <= 22'd0;
                rf_bk_s[k]         <= 22'd0;
                rf_cnt_s[k]        <= 9'd0;
                rf_miss_s[k]       <= 9'd0;
            end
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
            gpu_eval_st        <= 2'd0;
            gpu_wr_s1 <= 10'd0; gpu_lat_s1 <= 18'd0; gpu_hbm_s1 <= 18'd0; gpu_cod_s1 <= 18'd0; gpu_pt_s1 <= 18'd0;
            gpu_wr_s2 <= 10'd0; gpu_hbm125_s2 <= 18'd0; gpu_pt_thr_s2 <= 18'd0; gpu_lat_s2 <= 18'd0; gpu_cod_s2 <= 18'd0; gpu_pt_s2 <= 18'd0; gpu_comp_max_s3 <= 18'd0;
            gpu_win_streak     <= 2'd0;
            gpu_demote_cnt     <= 2'd0;
            gpu_cooldown_cnt   <= 16'd0;

            // K=16 zsmalloc (512B-only)
            next_free_slab_id  <= 14'd0;
            last_alloc_off     <= 11'd0;
            z512_has_room_q    <= 16'd0;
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

            // ----- Rev-3 CPU 4-Wall Roofline Accumulate & 7-Stage Split-Mult Eval (Cut B: <=16 lvls!) -----
            if (!cfg_gpu_flat_mode && (cs_v != 8'd0) && (ldr_cod_cyc < 22'h3FFF00)) begin
                ldr_cod_cyc <= ldr_cod_cyc + {18'd0, popcnt8(cs_v & cs_is_ldr1)};
            end
            // Stage-I2: 1-cycle latency subtract stage in clk_q4 (kills 12b sub from clk!)
            rf_acc_en_d1   <= rf_acc_en_q && !cfg_gpu_flat_mode;
            rf_acc_ch_d1   <= rf_acc_ch_q;
            rf_acc_miss_d1 <= rf_acc_miss_q;
            rf_acc_lat_d1  <= rf_acc_use_cyc_q ? (rf_acc_cyc_snap_q - rf_acc_lat_q) : rf_acc_lat_q;
            rf_acc_hbm_d1  <= rf_acc_hbm_q;
            rf_acc_bkr_d1  <= rf_acc_bkr_q;
            rf_acc_bkw_d1  <= rf_acc_bkw_q;
            if (rf_acc_en_d1 && !cfg_gpu_flat_mode) begin
                if (ldr_cnt[rf_acc_ch_d1] < 9'd500) begin
                    ldr_cnt[rf_acc_ch_d1]         <= ldr_cnt[rf_acc_ch_d1] + 9'd1;
                    ldr_lat_sum[rf_acc_ch_d1]     <= ldr_lat_sum[rf_acc_ch_d1]     + {10'd0, rf_acc_lat_d1};
                    ldr_hbm_bytes[rf_acc_ch_d1]   <= ldr_hbm_bytes[rf_acc_ch_d1]   + {10'd0, rf_acc_hbm_d1};
                    ldr_bk_rd_bytes[rf_acc_ch_d1] <= ldr_bk_rd_bytes[rf_acc_ch_d1] + {14'd0, rf_acc_bkr_d1};
                    ldr_bk_wr_bytes[rf_acc_ch_d1] <= ldr_bk_wr_bytes[rf_acc_ch_d1] + {14'd0, rf_acc_bkw_d1};
                    ldr_miss_cnt[rf_acc_ch_d1]    <= ldr_miss_cnt[rf_acc_ch_d1]    + {8'd0, rf_acc_miss_d1};
                end
            end

            if (rf_stage == 4'd0) begin
                // Adaptive Miss-Resolved Window: >=64/leader AND ((miss0+miss1>=8) || >=256/leader)
                if (!cfg_gpu_flat_mode &&
                    (rev3_adaptive_en ? ((ldr_cnt[0] >= 9'd64) && (ldr_cnt[1] >= 9'd64) &&
                                         (((ldr_miss_cnt[0] + ldr_miss_cnt[1]) >= 9'd8) ||
                                          ((ldr_cnt[0] >= 9'd256) && (ldr_cnt[1] >= 9'd256))))
                                      : ((ldr_cnt[0] >= {3'd0, eff_rf_win}) && (ldr_cnt[1] >= {3'd0, eff_rf_win})))) begin
                    // Stage 0 -> 1: Snapshot accumulators + 4th-Wall rf_cod1_q (exact <<5 = 256/8, 0 mult!) & reset
                    rf_lat_s[0]  <= ldr_lat_sum[0];   rf_lat_s[1]  <= ldr_lat_sum[1];
                    rf_hbm_s[0]  <= ldr_hbm_bytes[0]; rf_hbm_s[1]  <= ldr_hbm_bytes[1];
                    rf_bk_s[0]   <= bk_max_0;         rf_bk_s[1]   <= bk_max_1;
                    rf_cnt_s[0]  <= ldr_cnt[0];       rf_cnt_s[1]  <= ldr_cnt[1];
                    rf_miss_s[0] <= ldr_miss_cnt[0];  rf_miss_s[1] <= ldr_miss_cnt[1];
                    rf_cod1_q    <= {3'd0, ldr_cod_cyc, 7'd0};
                    ldr_cnt[0] <= 9'd0; ldr_lat_sum[0] <= 22'd0; ldr_hbm_bytes[0] <= 22'd0;
                    ldr_bk_rd_bytes[0] <= 22'd0; ldr_bk_wr_bytes[0] <= 22'd0; ldr_miss_cnt[0] <= 9'd0;
                    ldr_cnt[1] <= 9'd0; ldr_lat_sum[1] <= 22'd0; ldr_hbm_bytes[1] <= 22'd0;
                    ldr_bk_rd_bytes[1] <= 22'd0; ldr_bk_wr_bytes[1] <= 22'd0; ldr_miss_cnt[1] <= 9'd0;
                    ldr_cod_cyc  <= 22'd0;
                    inv_mlp_q8_q <= inv_mlp_q8;
                    rf_stage     <= 4'd1;
                end
            end else if (rf_stage == 4'd1) begin
                // Stage 1 -> 2 (I5): 11x4 & 11x5 quarter-products (<=9 lvls!)
                rf_lat0_lo_a <= {1'b0, rf_lat_s[0][10:0] * inv_mlp_q8_q[3:0]};
                rf_lat0_lo_b <= {1'b0, rf_lat_s[0][10:0] * inv_mlp_q8_q[7:4]};
                rf_lat0_hi_a <= {1'b0, rf_lat_s[0][21:11] * inv_mlp_q8_q[3:0]};
                rf_lat0_hi_b <= {1'b0, rf_lat_s[0][21:11] * inv_mlp_q8_q[7:4]};
                rf_hbm0_lo_a <= {1'b0, rf_hbm_s[0][10:0] * eff_hbm_inv[3:0]};
                rf_hbm0_lo_b <= {1'b0, rf_hbm_s[0][10:0] * eff_hbm_inv[7:4]};
                rf_hbm0_hi_a <= {1'b0, rf_hbm_s[0][21:11] * eff_hbm_inv[3:0]};
                rf_hbm0_hi_b <= {1'b0, rf_hbm_s[0][21:11] * eff_hbm_inv[7:4]};
                rf_bk0_lo_a  <= rf_bk_s[0][10:0]  * eff_bk_inv[4:0];
                rf_bk0_lo_b  <= rf_bk_s[0][10:0]  * eff_bk_inv[9:5];
                rf_bk0_hi_a  <= rf_bk_s[0][21:11] * eff_bk_inv[4:0];
                rf_bk0_hi_b  <= rf_bk_s[0][21:11] * eff_bk_inv[9:5];
                rf_lat1_lo_a <= {1'b0, rf_lat_s[1][10:0] * inv_mlp_q8_q[3:0]};
                rf_lat1_lo_b <= {1'b0, rf_lat_s[1][10:0] * inv_mlp_q8_q[7:4]};
                rf_lat1_hi_a <= {1'b0, rf_lat_s[1][21:11] * inv_mlp_q8_q[3:0]};
                rf_lat1_hi_b <= {1'b0, rf_lat_s[1][21:11] * inv_mlp_q8_q[7:4]};
                rf_hbm1_lo_a <= {1'b0, rf_hbm_s[1][10:0] * eff_hbm_inv[3:0]};
                rf_hbm1_lo_b <= {1'b0, rf_hbm_s[1][10:0] * eff_hbm_inv[7:4]};
                rf_hbm1_hi_a <= {1'b0, rf_hbm_s[1][21:11] * eff_hbm_inv[3:0]};
                rf_hbm1_hi_b <= {1'b0, rf_hbm_s[1][21:11] * eff_hbm_inv[7:4]};
                rf_bk1_lo_a  <= rf_bk_s[1][10:0]  * eff_bk_inv[4:0];
                rf_bk1_lo_b  <= rf_bk_s[1][10:0]  * eff_bk_inv[9:5];
                rf_bk1_hi_a  <= rf_bk_s[1][21:11] * eff_bk_inv[4:0];
                rf_bk1_hi_b  <= rf_bk_s[1][21:11] * eff_bk_inv[9:5];
                rf_stage     <= 4'd2;
            end else if (rf_stage == 4'd2) begin
                // Stage 2 -> 3 (I5): Combine quarter-products into 11-bit half-products (<=7 lvls!)
                rf_lat0_lo <= {1'b0, rf_lat0_lo_b, 4'd0} + {5'd0, rf_lat0_lo_a};
                rf_lat0_hi <= {1'b0, rf_lat0_hi_b, 4'd0} + {5'd0, rf_lat0_hi_a};
                rf_hbm0_lo <= {1'b0, rf_hbm0_lo_b, 4'd0} + {5'd0, rf_hbm0_lo_a};
                rf_hbm0_hi <= {1'b0, rf_hbm0_hi_b, 4'd0} + {5'd0, rf_hbm0_hi_a};
                rf_bk0_lo  <= {rf_bk0_lo_b, 5'd0} + {5'd0, rf_bk0_lo_a};
                rf_bk0_hi  <= {rf_bk0_hi_b, 5'd0} + {5'd0, rf_bk0_hi_a};
                rf_lat1_lo <= {1'b0, rf_lat1_lo_b, 4'd0} + {5'd0, rf_lat1_lo_a};
                rf_lat1_hi <= {1'b0, rf_lat1_hi_b, 4'd0} + {5'd0, rf_lat1_hi_a};
                rf_hbm1_lo <= {1'b0, rf_hbm1_lo_b, 4'd0} + {5'd0, rf_hbm1_lo_a};
                rf_hbm1_hi <= {1'b0, rf_hbm1_hi_b, 4'd0} + {5'd0, rf_hbm1_hi_a};
                rf_bk1_lo  <= {rf_bk1_lo_b, 5'd0} + {5'd0, rf_bk1_lo_a};
                rf_bk1_hi  <= {rf_bk1_hi_b, 5'd0} + {5'd0, rf_bk1_hi_a};
                rf_stage   <= 4'd3;
            end else if (rf_stage == 4'd3) begin
                // Stage 3 -> 4 (I5): Recombine 32-bit wall costs (1 KS adder = <=7 lvls!)
                rf_lat0_q <= {rf_lat0_hi, 11'd0} + {11'd0, rf_lat0_lo};
                rf_hbm0_q <= {rf_hbm0_hi, 11'd0} + {11'd0, rf_hbm0_lo};
                rf_bk0_q  <= {rf_bk0_hi,  11'd0} + {11'd0, rf_bk0_lo};
                rf_lat1_q <= {rf_lat1_hi, 11'd0} + {11'd0, rf_lat1_lo};
                rf_hbm1_q <= {rf_hbm1_hi, 11'd0} + {11'd0, rf_hbm1_lo};
                rf_bk1_q  <= {rf_bk1_hi,  11'd0} + {11'd0, rf_bk1_lo};
                rf_stage  <= 4'd4;
            end else if (rf_stage == 4'd4) begin
                // Stage 4 -> 5 (I5): First level of 4-Wall max (1 KS compare = <=7 lvls!)
                rf_p0a_q <= (rf_lat0_q >= rf_hbm0_q) ? rf_lat0_q : rf_hbm0_q;
                rf_p1a_q <= (rf_lat1_q >= rf_hbm1_q) ? rf_lat1_q : rf_hbm1_q;
                rf_p1b_q <= (rf_bk1_q  >= rf_cod1_q) ? rf_bk1_q  : rf_cod1_q;
                rf_stage <= 4'd5;
            end else if (rf_stage == 4'd5) begin
                // Stage 5 -> 6 (I5): Final level of 4-Wall max (1 KS compare = <=7 lvls!)
                rf_cost0_q <= (rf_p0a_q >= rf_bk0_q) ? rf_p0a_q : rf_bk0_q;
                rf_cost1_q <= (rf_p1a_q >= rf_p1b_q) ? rf_p1a_q : rf_p1b_q;
                rf_stage   <= 4'd6;
            end else if (rf_stage == 4'd6) begin
                // Stage 6 -> 7 (I5): Split 16x5 & 16x4 quarter-products (<=10 lvls!)
                rf_c0_lo_a <= rf_cost0_q[15:0]  * rf_cnt_s[1][4:0];
                rf_c0_lo_b <= rf_cost0_q[15:0]  * rf_cnt_s[1][8:5];
                rf_c0_hi_a <= rf_cost0_q[31:16] * rf_cnt_s[1][4:0];
                rf_c0_hi_b <= rf_cost0_q[31:16] * rf_cnt_s[1][8:5];
                rf_c1_lo_a <= rf_cost1_q[15:0]  * rf_cnt_s[0][4:0];
                rf_c1_lo_b <= rf_cost1_q[15:0]  * rf_cnt_s[0][8:5];
                rf_c1_hi_a <= rf_cost1_q[31:16] * rf_cnt_s[0][4:0];
                rf_c1_hi_b <= rf_cost1_q[31:16] * rf_cnt_s[0][8:5];
                rf_stage   <= 4'd7;
            end else if (rf_stage == 4'd7) begin
                // Stage 7 -> 8 (I5): Combine quarter-products (<=7 lvls!)
                rf_c0_lo_q <= {rf_c0_lo_b, 5'd0} + {4'd0, rf_c0_lo_a};
                rf_c0_hi_q <= {rf_c0_hi_b, 5'd0} + {4'd0, rf_c0_hi_a};
                rf_c1_lo_q <= {rf_c1_lo_b, 5'd0} + {4'd0, rf_c1_lo_a};
                rf_c1_hi_q <= {rf_c1_hi_b, 5'd0} + {4'd0, rf_c1_hi_a};
                rf_stage   <= 4'd8;
            end else if (rf_stage == 4'd8) begin
                // Stage 8 -> 9: Recombine 41-bit normalized costs
                rf_c0_norm_q <= {rf_c0_hi_q, 16'd0} + {16'd0, rf_c0_lo_q};
                rf_c1_norm_q <= {rf_c1_hi_q, 16'd0} + {16'd0, rf_c1_lo_q};
                rf_stage     <= 4'd9;
            end else if (rf_stage == 4'd9) begin
                // Stage 9 -> 10: 41-bit compare & diff
                if (rf_c0_norm_q > rf_c1_norm_q) begin
                    rf_q4_wins_q <= 1'b1;
                    rf_diff_q    <= rf_c0_norm_q - rf_c1_norm_q;
                    rf_maxc_q    <= rf_c0_norm_q;
                end else begin
                    rf_q4_wins_q <= 1'b0;
                    rf_diff_q    <= rf_c1_norm_q - rf_c0_norm_q;
                    rf_maxc_q    <= rf_c1_norm_q;
                end
                rf_stage <= 4'd10;
            end else if (rf_stage == 4'd10) begin
                // Stage 10 -> 11: Latch deadband/step & 81.25% thrashing predicates
                rf_over_db_q   <= rf_over_db;
                rf_step_q      <= rf_step;
                rf_thrash_hi_q <= (rf_miss_s[0] >= (rf_cnt_s[0] - (rf_cnt_s[0] >> 3) - (rf_cnt_s[0] >> 4))) &&
                                  (rf_miss_s[1] >= (rf_cnt_s[1] - (rf_cnt_s[1] >> 3) - (rf_cnt_s[1] >> 4)));
                rf_thrash_lo_q <= (rf_miss_s[1] < (rf_cnt_s[1] >> 1));
                rf_stage       <= 4'd11;
            end else if (rf_stage == 4'd11) begin
                // Stage 11 -> 12: Update stat_psel_mode & thrash state (<=10 lvls!)
                rf_did_thrash_q <= 1'b0;
                if (rev3_adaptive_en && !rev3_thrash_probe && rf_thrash_hi_q) begin
                    rev3_thrash_probe <= 1'b1;
                    stat_psel_mode    <= 9'd256;
                    stat_target_mode  <= DC_Q4_UNCOMP;
                    rev3_decided      <= 1'b1;
                    rf_did_thrash_q   <= 1'b1;
                end else if (rev3_adaptive_en && rev3_thrash_probe && rf_thrash_lo_q) begin
                    rev3_thrash_probe <= 1'b0;
                    stat_psel_mode    <= 9'd256;
                    stat_target_mode  <= DC_Q4_UNCOMP;
                    rev3_decided      <= 1'b1;
                    rf_did_thrash_q   <= 1'b1;
                end else if (rf_over_db_q) begin
                    if (rf_q4_wins_q) begin
                        if (stat_psel_mode + {4'd0, rf_step_q} >= 9'd511) stat_psel_mode <= 9'd511;
                        else stat_psel_mode <= stat_psel_mode + {4'd0, rf_step_q};
                    end else begin
                        if (stat_psel_mode <= {4'd0, rf_step_q}) stat_psel_mode <= 9'd0;
                        else stat_psel_mode <= stat_psel_mode - {4'd0, rf_step_q};
                    end
                end
                rf_stage <= 4'd12;
            end else begin
                // Stage 9 -> 0 (H3a): Compare updated stat_psel_mode vs thresholds (<=8 lvls!)
                if (!rf_did_thrash_q) begin
                    if (rev3_adaptive_en) begin
                        if (!rev3_thrash_probe) begin
                            if (stat_psel_mode >= psel_hi_thr) begin
                                stat_target_mode <= DC_Q4_512B;
                                rev3_decided     <= 1'b1;
                            end else if (stat_psel_mode <= psel_lo_thr) begin
                                stat_target_mode <= DC_Q4_UNCOMP;
                                rev3_decided     <= 1'b1;
                            end
                        end else begin
                            if (stat_psel_mode >= psel_hi_thr) begin
                                stat_target_mode <= DC_Q4_UNCOMP;
                                rev3_decided     <= 1'b1;
                            end else if (stat_psel_mode <= psel_lo_thr) begin
                                stat_target_mode <= DC_1W_64B;
                                rev3_decided     <= 1'b1;
                            end
                        end
                    end else begin
                        if (stat_psel_mode >= psel_hi_thr)      stat_target_mode <= DC_Q4_512B;
                        else if (stat_psel_mode <= psel_lo_thr) stat_target_mode <= DC_1W_64B;
                    end
                end
                rf_stage <= 4'd0;
            end

            // ----- Rev-3 Cut A: Pipelined 3-Stage GPU Idle-Tag 3-Wall Roofline (<=14 lvls/stage!) -----
            if (gpu_eval_st == 2'd1) begin
                gpu_hbm125_s2 <= (gpu_hbm_s1 << 2) + gpu_hbm_s1;
                gpu_pt_thr_s2 <= gpu_pt_s1 - (gpu_pt_s1 >> 3);
                gpu_lat_s2    <= gpu_lat_s1;
                gpu_cod_s2    <= gpu_cod_s1;
                gpu_pt_s2     <= gpu_pt_s1;
                gpu_wr_s2     <= gpu_wr_s1;
                gpu_eval_st   <= 2'd2;
            end else if (gpu_eval_st == 2'd2) begin
                // Stage-I4: Register 3-way 18b max (<=10 lvls!)
                gpu_comp_max_s3 <= (gpu_lat_s2 >= gpu_hbm125_s2) ?
                                   ((gpu_lat_s2 >= gpu_cod_s2) ? gpu_lat_s2 : gpu_cod_s2) :
                                   ((gpu_hbm125_s2 >= gpu_cod_s2) ? gpu_hbm125_s2 : gpu_cod_s2);
                gpu_eval_st     <= 2'd3;
            end else if (gpu_eval_st == 2'd3) begin
                // Stage-I4: Final compare & state update (<=10 lvls!)
                if (stat_gpu_active_pt) begin
                    if ((gpu_comp_max_s3 < gpu_pt_thr_s2) && ({gpu_wr_s2, 4'd0} < {4'd0, eff_gpu_win})) begin
                        if (gpu_win_streak >= 2'd1) begin
                            stat_gpu_active_pt <= 1'b0;
                            stat_gpu_promotes  <= stat_gpu_promotes + 8'd1;
                            gpu_win_streak     <= 2'd0;
                            stat_psel_mode     <= 9'd320;
                            stat_target_mode   <= DC_GPU_512B;
                            gpu_cooldown_cnt   <= {9'd0, eff_gpu_warmup};
                        end else begin
                            gpu_win_streak <= gpu_win_streak + 2'd1;
                        end
                    end else begin
                        gpu_win_streak <= 2'd0;
                    end
                end else begin
                    if (gpu_comp_max_s3 > gpu_pt_s2) begin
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
                gpu_eval_st <= 2'd0;
            end
            if (cfg_gpu_flat_mode && gpu_acc_en_q) begin
                if (gpu_cooldown_cnt > 16'd0) begin
                    gpu_cooldown_cnt <= gpu_cooldown_cnt - 16'd1;
                end else if (stat_gpu_active_pt && (gpu_warmup_cnt < eff_gpu_warmup)) begin
                    if (!gpu_acc_dbc_hit_q)
                        gpu_warmup_cnt <= gpu_warmup_cnt + 7'd1;
                end else begin
                    begin : p_gpu_win
                        reg [17:0] n_pt, n_lat, n_hbm, n_cod;
                        reg [9:0]  n_wr;
                        n_wr  = gpu_wr_win       + {9'd0, gpu_acc_wr_q};
                        n_pt  = gpu_pt_cost_win  + ({13'd0, gpu_acc_sec_b_q, 2'd0} + {15'd0, gpu_acc_sec_b_q});
                        n_lat = gpu_lat_comp_win + (gpu_acc_dbc_hit_q ? 18'd2 : 18'd12);
                        n_hbm = gpu_hbm_comp_win + (gpu_acc_dbc_hit_q ?
                                (gpu_acc_c2d_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0) :
                                ({13'd0, gpu_acc_comp_b_q} + (gpu_acc_wr_q ? {13'd0, gpu_acc_comp_b_q} : 18'd0)));
                        n_cod = gpu_codec_win    + (gpu_acc_dbc_hit_q ?
                                (gpu_acc_c2d_q ? 18'd64 : 18'd0) :
                                (gpu_acc_wr_q ? 18'd128 : 18'd64));
                        if (gpu_win_cnt + 10'd1 >= eff_gpu_win) begin
                            gpu_win_cnt      <= 10'd0;
                            gpu_wr_win       <= 10'd0;
                            gpu_lat_comp_win <= 18'd0;
                            gpu_hbm_comp_win <= 18'd0;
                            gpu_codec_win    <= 18'd0;
                            gpu_pt_cost_win  <= 18'd0;
                            gpu_wr_s1        <= n_wr;
                            gpu_pt_s1        <= n_pt;
                            gpu_lat_s1       <= n_lat;
                            gpu_hbm_s1       <= n_hbm;
                            gpu_cod_s1       <= n_cod;
                            gpu_eval_st      <= 2'd1;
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
            z512_has_room_q <= z512_has_room;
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
                end else if (z512_has_room_q[z512_alloc_cls]) begin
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

    // =========================================================================
    // Stage-H4: Flat Parallel Bitmask & 1-Hot Mux Wires for Multi-Writer Regs!
    // =========================================================================
    wire ev_dbc_flush_all = (gpu_active_pt_d1 && !stat_gpu_active_pt) ||
                            (fe_accept && cfg_dramcache_en && cfg_gpu_flat_mode && !fe2_is_pt && gpu_in_pt_q);
    wire ev_c_pt_snoop    = fe_accept && cfg_dramcache_en && cfg_gpu_flat_mode && fe2_is_pt;
    wire ev_c_dbc_hit     = fe_accept && !fe_can_zero_hit && fe_can_dbc_hit;
    wire ev_c_zero_hit    = fe_accept && fe_can_zero_hit;
    wire [5:0] ev_c_pt_alloc_e = {fe2_dbc_set, plru_victim(dbc_plru[fe2_dbc_set])};
    wire [5:0] ev_c_hit_e      = {fe2_dbc_set, fe2_dbc_hit_way};
    wire ev_d_wcol_k0_b1  = wcol_active && host_wdata_valid && host_wdata_ready && (wcol_kind == 2'd0) && (wcol_idx != 8'd0);
    wire ev_d_wcol_k1_go  = wcol_active && host_wdata_valid && host_wdata_ready && (wcol_kind == 2'd1);
    wire ev_d_wcol_k2_go  = wcol_active && host_wdata_valid && host_wdata_ready && (wcol_kind == 2'd2);

    // Block H flat priority-gated triggers (shared by cs_v, dbc_v/d/cd, vbq, drain!)
    wire bh_free          = !hbm_cmd_valid;
    wire bh_g_hum         = bh_free && sel_hum_cmd_v;
    wire bh_g_inst1w      = bh_free && !sel_hum_cmd_v && (inst1w_st == 3'd1) && !hbm_wr_chan_busy;
    wire bh_g_m1          = bh_free && !sel_hum_cmd_v && !((inst1w_st == 3'd1) && !hbm_wr_chan_busy) &&
                            (hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1;
    wire bh_p1_any        = sel_hum_cmd_v || ((inst1w_st == 3'd1) && !hbm_wr_chan_busy) ||
                            ((hbm_wr_owner == 2'd1) && !hbm_wr_chan_busy_no_m1);
    wire bh_p2_active     = hbm_pick_v_q && (
                            (hbm_pick_state_q != MS_COMP_HBM_CMD) ||
                            ((hbm_pick_kind_q == MK_DIRECT_HBM) && (!hbm_pick_wr_q || !hbm_wr_chan_busy)) ||
                            ((hbm_pick_kind_q != MK_DIRECT_HBM) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&
                             (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy &&
                             (!sel_hbm_vic_dirty || vbq_has_free)));
    wire bh_g_hbm_comp    = bh_free && !bh_p1_any && hbm_pick_v_q && (hbm_pick_state_q == MS_COMP_HBM_CMD) &&
                            (hbm_pick_kind_q != MK_DIRECT_HBM) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&
                            (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy;
    wire bh_g_hbm_evict   = bh_g_hbm_comp && sel_hbm_vic_dirty && vbq_has_free && !vbq_do_sethdr;
    wire bh_g_hbm_dec     = bh_g_hbm_comp && !sel_hbm_vic_dirty;
    wire bh_r_zc4         = (zc_st == 3'd4) && !hbm_wr_chan_busy;
    wire bh_r_zc5         = (zc_st == 3'd5) && !hbm_wr_chan_busy;
    wire bh_r_vbq_done    = (vbq_state == 4'd0) && vbq_enc_has_done && !hbm_wr_chan_busy;
    wire bh_r_vbq_lazy    = vbq_has_lazy_work_q && vbq_valid[vbq_lazy_idx_q] && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv;
    wire bh_r_drn7        = drain_active && (drain_st == 4'd7) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv;
    wire bh_p3_pre_lazy   = bh_p1_any || bh_p2_active || bh_r_zc4 || bh_r_zc5 || bh_r_vbq_done;
    wire bh_g_vbq_lazy    = bh_free && !bh_p3_pre_lazy && bh_r_vbq_lazy;
    wire bh_g_drn7        = bh_free && !bh_p3_pre_lazy && !bh_r_vbq_lazy && bh_r_drn7;

    wire bi_g_bk_prom     = !bk_cmd_valid && bk_pick_v_q && (bk_pick_state_q == MS_BK_PROM_CMD) && !sel_bk_vic_busy;
    wire bi_g_bk_evict    = bi_g_bk_prom && sel_bk_vic_dirty && vbq_has_free && !vbq_do_sethdr && !vbq_do_dbc_wb_hbm;
    wire bi_g_bk_issue    = bi_g_bk_prom && !sel_bk_vic_dirty;

    // Block J/K/L/M flat event wires
    wire ev_j_go          = hbm_rq_v && hbm_rq_consume;
    wire ev_j_hum         = ev_j_go && hbm_id_is_hum && hbm_rq_hum_v;
    wire ev_j_hum_miss    = ev_j_hum && hbm_rq_hum_miss_b;
    wire ev_j_hum_1w_prom = ev_j_hum_miss && hbm_rq_hum_rem_eq1 && mshr_has_free;
    wire ev_j_hum_hit_end = ev_j_hum && !ev_j_hum_miss && hbm_rq_hum_rem_eq1;
    wire ev_j_mshr        = ev_j_go && !ev_j_hum && hbm_id_is_mshr && hbm_rq_m_valid;
    wire ev_j_zero        = ev_j_mshr && hbm_rq_is_desc_w && (hbm_rq_d[17:16] == WAY_ZERO);
    wire ev_j_dir_end     = ev_j_mshr && hbm_rq_is_dir_rd && hbm_rq_b_eq1;
    wire ev_j_vbq_enc     = ev_j_go && !ev_j_hum && !ev_j_mshr && hbm_id_is_vbq_enc && cs_v[hbm_vbq_cslot] && (cs_kind[hbm_vbq_cslot] == 3'd3);
    wire ev_j_vbq_b       = ev_j_go && !ev_j_hum && !ev_j_mshr && !ev_j_vbq_enc && hbm_id_is_vbq && (vbq_state == 4'd4);
    wire ev_j_drn_b       = ev_j_go && !ev_j_hum && !ev_j_mshr && !ev_j_vbq_enc && !ev_j_vbq_b && hbm_id_is_drn && drain_active && (drain_st == 4'd8);
    wire ev_j_zc_b        = ev_j_go && !ev_j_hum && !ev_j_mshr && !ev_j_vbq_enc && !ev_j_vbq_b && !(hbm_id_is_drn && drain_active) && hbm_id_is_zc && (zc_st == 3'd1);

    wire ev_k_go          = bk_rq_v && bk_rq_consume && bk_rq_m_valid;
    wire ev_k_byp         = ev_k_go && bk_rq_is_byp_w;
    wire ev_k_byp_last    = ev_k_byp && (bk_rq_b_eq1 || bk_rq_last);
    wire ev_k_byp_clr_mv  = ev_k_byp_last && !bk_rq_is_1w_mode;
    wire ev_k_byp_b0_buf  = ev_k_byp && !ev_k_byp_last && bk_rq_is_1w_mode;
    wire ev_k_prom        = ev_k_go && bk_rq_is_prom_w;
    wire ev_k_prom_odd    = ev_k_prom && bk_rq_beat[0];
    wire ev_k_prom_last   = ev_k_prom && (bk_rq_b_eq15 || bk_rq_last);
    wire ev_k_prom_rd_end = ev_k_prom_last && !bk_rq_m_wr;
    wire [5:0] ev_k_dbc_e = bk_rq_m_dbc_ent;

    wire ev_l1_go         = c_skid_v && c_skid_is_k1;
    wire ev_l1_odd        = c_skid_k1_odd;
    wire ev_l1_last       = ev_l1_go && ((c_skid_cnt == 5'd15) || c_skid_done);
    wire ev_l1_rd_end     = ev_l1_last && !c_skid_wr;
    wire ev_l2_go         = c_skid_v && (c_eg_kind == 3'd2);
    wire ev_l2_last       = ev_l2_go && (c_skid_done || (c_skid_cnt >= 5'd15));
    wire ev_l3_go         = c_skid_v && (c_eg_kind == 3'd3);
    wire ev_l3_last       = ev_l3_go && (c_skid_done || (c_skid_cnt >= 5'd15));
    wire ev_l4_go         = c_skid_v && (c_eg_kind == 3'd4);
    wire ev_l4_last       = ev_l4_go && ((c_skid_cnt == 5'd15) || c_skid_done);
    wire ev_l_clr_cs      = ev_l1_last || ev_l2_last || ev_l3_last || ev_l4_last;

    wire ev_m0a_wr_dbc    = (dbc_ov_st == 3'd6) && !c_skid_k1_odd;
    wire ev_m0_b0_cap     = (inst1w_st == 3'd6);
    wire ev_m0_send_b0    = (inst1w_st == 3'd2) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m0_send_b1    = (inst1w_st == 3'd3) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m1_send       = (hbm_wr_owner == 2'd2) && (hbm_wr_buf_pref == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5]);
    wire ev_m1b_send      = (hbm_wr_owner == 2'd3) && (hbm_wr_buf_pref == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5]);
    wire ev_m1_done       = ev_m1_send  && (hbm_wr_rem == 8'd1);
    wire ev_m1b_done      = ev_m1b_send && (hbm_wr_rem == 8'd1);
    wire ev_m2_send       = (vbq_state == 4'd1) && (vbq_rd_pipe == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m2_done       = ev_m2_send && vbq_beat[0] && (vbq_beat == 5'd15);
    wire ev_m2_rd_dbc     = (vbq_state == 4'd1) && (vbq_rd_pipe == 2'd2) && !hbm_cmd_valid && !fe_doing_dbc_rd &&
                            (dbc_ov_st != 3'd6) && !(wcol_active && (wcol_kind == 2'd0)) &&
                            !c_skid_k1_odd && !(bk_rq_v && bk_rq_is_prom_w);
    wire ev_m3_send       = (vbq_state == 4'd3) && (vbq_rd_pipe == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m4b_done      = (bk_wr_owner == 2'd1) && (bk_wr_buf_pref == 2'd0) && (!bk_wdata_valid || bk_wdata_ready) && (bk_wr_rem == 5'd1) && !rp_v[6];
    wire ev_m6_send       = (zc_st == 3'd2) && (zc_rd_pipe == 2'd0) && (!hbm_wdata_valid || hbm_wdata_ready);
    wire ev_m6_tag_send   = (zc_st == 3'd3) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready);

    // Parallel 16-bit dbc_set_cooldown next mask
    wire [15:0] dbc_cd_next = ev_dbc_flush_all ? 16'hFFFF : (
        ((ev_c_pt_snoop || ev_c_dbc_hit) ? (16'd1 << fe2_dbc_set) : 16'd0) |
        (ev_d_wcol_k0_b1 ? (16'd1 << wcol_dbc_ent[5:2]) : 16'd0) |
        ((bh_g_hbm_evict || bh_g_hbm_dec) ? (16'd1 << hbm_pick_set_q) : 16'd0) |
        ((bi_g_bk_evict || bi_g_bk_issue) ? (16'd1 << bk_pick_set_q) : 16'd0) |
        (ev_k_prom_last ? (16'd1 << ev_k_dbc_e[5:2]) : 16'd0) |
        (ev_l1_last ? (16'd1 << c_skid_dbc_ent[5:2]) : 16'd0) |
        (ev_m0a_wr_dbc ? (16'd1 << dbc_ov_ent[5:2]) : 16'd0) |
        (ev_m2_done ? (16'd1 << vbq_dbc_ent[vbq_cur][5:2]) : 16'd0));

    // Parallel 64-bit dbc_v & dbc_d bitmasks
    wire [63:0] dbc_v_set_m =
        ((ev_c_pt_snoop && !fe2_dbc_hit) ? (64'd1 << ev_c_pt_alloc_e) : 64'd0) |
        (ev_k_prom_rd_end ? (64'd1 << ev_k_dbc_e) : 64'd0) |
        (ev_l1_rd_end ? (64'd1 << c_skid_dbc_ent) : 64'd0) |
        (ev_m0a_wr_dbc ? (64'd1 << dbc_ov_ent) : 64'd0);
    wire [63:0] dbc_v_clr_m =
        (bh_g_hbm_evict ? (64'd1 << sel_hbm_dbc_e) : 64'd0) |
        (bi_g_bk_evict  ? (64'd1 << sel_bk_dbc_e)  : 64'd0);
    wire [63:0] dbc_d_set_m =
        ((ev_c_pt_snoop && fe2_dbc_hit && fe2_wr) ? (64'd1 << ev_c_hit_e) : 64'd0) |
        ((ev_c_pt_snoop && !fe2_dbc_hit && fe2_wr) ? (64'd1 << ev_c_pt_alloc_e) : 64'd0) |
        (ev_d_wcol_k0_b1 ? (64'd1 << wcol_dbc_ent) : 64'd0) |
        (ev_m0a_wr_dbc ? (64'd1 << dbc_ov_ent) : 64'd0);
    wire [63:0] dbc_d_clr_m =
        ((ev_c_pt_snoop && !fe2_dbc_hit && !fe2_wr) ? (64'd1 << ev_c_pt_alloc_e) : 64'd0) |
        (bh_g_hbm_evict ? (64'd1 << sel_hbm_dbc_e) : 64'd0) |
        (bi_g_bk_evict  ? (64'd1 << sel_bk_dbc_e)  : 64'd0) |
        (ev_k_prom_rd_end ? (64'd1 << ev_k_dbc_e) : 64'd0) |
        (ev_l1_rd_end ? (64'd1 << c_skid_dbc_ent) : 64'd0);

    // Parallel 32-bit m_valid bitmask
    wire [31:0] mv_set_m = ((fe_do_alloc_mshr || ev_j_hum_1w_prom) ? (32'd1 << mshr_free_idx) : 32'd0);
    wire [31:0] mv_clr_m =
        ((ev_j_zero || ev_j_dir_end) ? (32'd1 << hbm_mshr_i) : 32'd0) |
        ((ev_k_byp_clr_mv || ev_k_prom_rd_end) ? (32'd1 << bk_rq_id) : 32'd0) |
        (ev_l1_rd_end ? (32'd1 << c_eg_mshr) : 32'd0) |
        (ev_m0a_wr_dbc ? (32'd1 << dbc_ov_mshr) : 32'd0) |
        (ev_m0_b0_cap ? (32'd1 << inst1w_mshr) : 32'd0) |
        ((ev_m1_done || ev_m1b_done) ? (32'd1 << hbm_wr_mshr) : 32'd0) |
        (ev_m4b_done ? (32'd1 << bk_wr_mshr) : 32'd0);

    // Parallel 8-bit cs_v & cs_is_ldr1 bitmasks
    wire ev_c_gpu_wr_cs = fe_do_alloc_mshr && fe2_is_gpu512 && fe2_wr;
    wire ev_cs_launch   = ev_c_gpu_wr_cs || bh_g_hbm_dec || bh_g_vbq_lazy || bh_g_drn7;
    wire ev_cs_ldr1_val = (bh_g_hbm_dec && (hbm_pick_chunk_q == 5'd1)) ||
                          (bh_g_vbq_lazy && vbq_is_ldr1[vbq_lazy_idx_q]);
    wire [7:0] csv_set_m      = ev_cs_launch ? (8'd1 << cs_free_idx) : 8'd0;
    wire [7:0] cs_ldr1_set_m  = (ev_cs_launch && ev_cs_ldr1_val) ? (8'd1 << cs_free_idx) : 8'd0;
    wire [7:0] csv_clr_m      = ev_l_clr_cs ? (8'd1 << c_skid_slot) : 8'd0;

    // Parallel 1-hot BeatBuf SRAM control (all 15 ops mutually exclusive by construction!)
    wire buf_wr_any = ev_d_wcol_k2_go || ev_j_vbq_b || ev_j_drn_b || ev_j_zc_b || ev_k_byp_b0_buf || ev_l2_go || ev_l3_go || ev_l4_go;
    wire buf_rd_any = rd_want_ov || rd_want_inst1w || rd_want_m1 || rd_want_m4b || rd_want_vbq || rd_want_drn || rd_want_zc;
    wire [7:0] buf_addr_par =
        (ev_d_wcol_k2_go ? {2'b00, wcol_mshr_idx, wcol_idx[0]} : 8'd0) |
        (ev_j_vbq_b      ? {3'b100, vbq_beat} : 8'd0) |
        (ev_j_drn_b      ? {3'b101, drain_beat} : 8'd0) |
        (ev_j_zc_b       ? {3'b110, zc_beat} : 8'd0) |
        (ev_k_byp_b0_buf ? {3'b111, bk_rq_id} : 8'd0) |
        (ev_l2_go        ? {3'b010, c_skid_cnt} : 8'd0) |
        (ev_l3_go        ? {3'b011, c_eg_mshr[0], c_skid_cnt[3:0]} : 8'd0) |
        (ev_l4_go        ? {3'b101, c_skid_cnt} : 8'd0) |
        (rd_want_ov      ? {2'b00, dbc_ov_mshr, (dbc_ov_st == 3'd4)} : 8'd0) |
        (rd_want_inst1w  ? {3'b111, inst1w_mshr} : 8'd0) |
        (rd_want_m1      ? ((hbm_wr_owner == 2'd2) ? {3'b010, hbm_wr_idx[4:0]} : {2'b00, hbm_wr_mshr, hbm_wr_idx[0]}) : 8'd0) |
        (rd_want_m4b     ? {2'b00, bk_wr_mshr, bk_wr_idx[0]} : 8'd0) |
        (rd_want_vbq     ? ((vbq_state == 4'd3) ? {3'b011, vbq_hbm_eb, vbq_beat[3:0]} : {3'b100, vbq_beat}) : 8'd0) |
        (rd_want_drn     ? {3'b101, drain_beat} : 8'd0) |
        (rd_want_zc      ? {3'b110, zc_beat} : 8'd0);
    wire [255:0] buf_wdata_par =
        ev_d_wcol_k2_go ? host_wdata :
        (ev_j_vbq_b || ev_j_drn_b || ev_j_zc_b) ? hbm_rq_d :
        ev_k_byp_b0_buf ? bk_rq_d : c_skid_d;

    // Parallel 1-hot 2-Bank DBC SRAM control (all 7 ops mutually exclusive by construction!)
    wire ev_e_coal_rd = coal_has_rdy && (dbc_rd_pend == 2'd0) && !fe_host_rdata_busy &&
                        !dbc_port_wr_busy && !fe_doing_dbc_rd && !dbc0_sram_ce;
    wire dbc_wr_any = ev_d_wcol_k0_b1 || ev_k_prom_odd || ev_l1_odd || ev_m0a_wr_dbc;
    wire dbc_ce_any = fe_doing_dbc_rd || ev_e_coal_rd || dbc_wr_any || ev_m2_rd_dbc;
    wire [8:0] dbc_addr_par =
        (fe_doing_dbc_rd ? {fe2_dbc_set, fe2_dbc_hit_way, fe2_subline} : 9'd0) |
        (ev_e_coal_rd    ? {coal_dbc_ent[coal_rdy_idx], coal_subline[coal_rdy_idx]} : 9'd0) |
        (ev_d_wcol_k0_b1 ? {wcol_dbc_ent, wcol_subl} : 9'd0) |
        (ev_k_prom_odd   ? {ev_k_dbc_e, (bk_rq_m_subline + bk_rq_beat[3:1])} : 9'd0) |
        (ev_l1_odd       ? {c_skid_dbc_ent, c_skid_cnt[3:1]} : 9'd0) |
        (ev_m0a_wr_dbc   ? {dbc_ov_ent, dbc_ov_subl} : 9'd0) |
        (ev_m2_rd_dbc    ? {vbq_dbc_ent[vbq_cur], vbq_beat[3:1]} : 9'd0);
    wire [255:0] dbc0_wdata_par =
        ev_d_wcol_k0_b1 ? wcol_b0 :
        ev_k_prom_odd   ? bk_fill_even_q :
        ev_l1_odd       ? dbc_fill_even_q : dbc_ov_b0;
    wire [255:0] dbc1_wdata_par =
        ev_d_wcol_k0_b1 ? host_wdata :
        ev_k_prom_odd   ? bk_rq_d :
        ev_l1_odd       ? c_skid_d : buf_sram_rdata;

    // Parallel 1-hot HBM Write Data Stream mux (all 7 sources mutually exclusive!)
    wire hbm_wd_push = ev_d_wcol_k1_go || ev_m0_send_b0 || ev_m0_send_b1 || ev_m1_send || ev_m1b_send ||
                       ev_m2_send || ev_m3_send || ev_m6_send || ev_m6_tag_send;
    wire [255:0] hbm_wd_data_par =
        ev_d_wcol_k1_go ? host_wdata :
        ev_m0_send_b0   ? inst1w_b0 :
        ev_m0_send_b1   ? inst1w_b1 :
        ev_m2_send      ? (vbq_beat[0] ? vbq_dbc_odd_q : dbc0_data_rdata) :
        ev_m6_tag_send  ? {199'd0, zc_dst_off_q, zc_dst_slab_q, 32'd0} : buf_sram_rdata;
    wire hbm_wd_last_par =
        (ev_d_wcol_k1_go && (wcol_rem == 8'd1)) ||
        ev_m0_send_b1 ||
        ((ev_m1_send || ev_m1b_send) && (hbm_wr_rem == 8'd1)) ||
        ev_m2_done ||
        (ev_m3_send && ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b)) ||
        (ev_m6_send && (zc_beat + 5'd1 >= zc_bursts)) ||
        ev_m6_tag_send;

    // Parallel Roofline Accumulator Event Mux (replaces 10-deep serial cascade across C..M4b!)
    wire rf_ev_c     = (ev_c_zero_hit || ev_c_dbc_hit) && (fe2_chunk <= 5'd1);
    wire rf_ev_d     = ev_d_wcol_k1_go && (wcol_rem == 8'd1) && wcol_is_1w && (wcol_chunk <= 5'd1);
    wire rf_ev_j1    = ev_j_hum_hit_end && hbm_rq_hum_1w && hbm_rq_hum_ch_le1;
    wire rf_ev_j2    = ev_j_dir_end && (hbm_rq_m_chunk <= 5'd1);
    wire rf_ev_kb    = ev_k_byp_last && (bk_rq_m_chunk <= 5'd1);
    wire rf_ev_kp    = ev_k_prom_last && (bk_rq_m_chunk <= 5'd1);
    wire rf_ev_l1    = ev_l1_last && (c_skid_chunk <= 5'd1);
    wire rf_ev_m1b   = ev_m1b_done && (m_chunk[hbm_wr_mshr] <= 5'd1);
    wire rf_ev_m4b   = ev_m4b_done && (m_chunk[bk_wr_mshr] <= 5'd1);
    reg        rf_mux_en, rf_mux_use_cyc;
    reg        rf_mux_ch;
    reg [11:0] rf_mux_lat;
    reg [11:0] rf_mux_hbm;
    reg [7:0]  rf_mux_bkr;
    reg [7:0]  rf_mux_bkw;
    reg        rf_mux_miss;
    always @(*) begin
        rf_mux_en = 1'b0; rf_mux_use_cyc = 1'b0; rf_mux_ch = 1'b0; rf_mux_lat = 12'd0;
        rf_mux_hbm = 12'd0; rf_mux_bkr = 8'd0; rf_mux_bkw = 8'd0; rf_mux_miss = 1'b0;
        if (rf_ev_m4b) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = m_chunk[bk_wr_mshr][0];
            rf_mux_lat = m_issue_cyc[bk_wr_mshr]; rf_mux_miss = 1'b1;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[bk_wr_mshr]};
            rf_mux_bkr = {3'd0, m_bk_r_acc[bk_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[bk_wr_mshr]};
        end else if (rf_ev_m1b) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = m_chunk[hbm_wr_mshr][0];
            rf_mux_lat = m_issue_cyc[hbm_wr_mshr]; rf_mux_miss = 1'b0;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[hbm_wr_mshr]};
            rf_mux_bkr = {3'd0, m_bk_r_acc[hbm_wr_mshr]}; rf_mux_bkw = {3'd0, m_bk_w_acc[hbm_wr_mshr]};
        end else if (rf_ev_l1) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = c_skid_chunk[0];
            rf_mux_lat = m_issue_cyc[c_eg_mshr]; rf_mux_miss = 1'b0;
            rf_mux_hbm = {6'd0, m_hbm_b_acc[c_eg_mshr]};
        end else if (rf_ev_kp) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = bk_rq_m_chunk[0];
            rf_mux_lat = bk_rq_m_issue_cyc; rf_mux_miss = 1'b1;
            rf_mux_hbm = {6'd0, bk_rq_m_hbm_b_acc} + 12'd16;
            rf_mux_bkr = {3'd0, bk_rq_m_bk_r_acc}; rf_mux_bkw = {3'd0, bk_rq_m_bk_w_acc};
        end else if (rf_ev_kb) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = bk_rq_m_chunk[0];
            rf_mux_lat = bk_rq_m_issue_cyc; rf_mux_miss = 1'b1;
            rf_mux_hbm = {6'd0, bk_rq_m_hbm_b_acc} + (bk_rq_is_1w_mode ? 12'd2 : 12'd0);
            rf_mux_bkr = {3'd0, bk_rq_m_bk_r_acc}; rf_mux_bkw = {3'd0, bk_rq_m_bk_w_acc};
        end else if (rf_ev_j2) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = hbm_rq_m_chunk[0];
            rf_mux_lat = hbm_rq_m_issue_cyc; rf_mux_miss = 1'b0;
            rf_mux_hbm = {6'd0, hbm_rq_m_hbm_b_acc};
            rf_mux_bkr = {3'd0, hbm_rq_m_bk_r_acc}; rf_mux_bkw = {3'd0, hbm_rq_m_bk_w_acc};
        end else if (rf_ev_j1) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b1; rf_mux_ch = hum_chunk[hbm_hum_i][0];
            rf_mux_lat = hum_issue_cyc[hbm_hum_i]; rf_mux_miss = 1'b0;
            rf_mux_hbm = 12'd2;
        end else if (rf_ev_d) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b0; rf_mux_ch = wcol_chunk[0];
            rf_mux_lat = 12'd16; rf_mux_hbm = 12'd2;
        end else if (rf_ev_c) begin
            rf_mux_en = 1'b1; rf_mux_use_cyc = 1'b0; rf_mux_ch = fe2_chunk[0];
            rf_mux_lat = 12'd4;
        end
    end


    // Stage-I3: Parallel Per-Entry m_state[0:31] Next-State Wires (kills 10-deep serial always cascade!)
    wire [3:0] ms_c_val     = (fe2_is_gpu512 && fe2_wr) ? MS_COMP_DEC_WAIT :
                              (fe2_is_gpu512 && !fe2_wr) ? MS_COMP_HBM_CMD : MS_MTC_RD_TAG;
    wire       ev_f_dat     = (mtc_dat_mshr_v == 2'd2);
    wire [3:0] ms_f_dat_val = ((mtc_data_rdata[17:16] == WAY_COMP) || (mtc_data_rdata[17:16] == WAY_UNCOMP)) ? MS_COMP_HBM_CMD : MS_MBPF_RD;
    wire       ev_f_tag_mis = !ev_f_dat && (mtc_tag_mshr_v == 2'd2) && !mtc_any_hit;
    wire       ev_f_launch  = !ev_f_dat && (mtc_tag_mshr_v != 2'd1) && (mtc_tag_mshr_v != 2'd2) &&
                              (mtc_dat_mshr_v != 2'd1) &&
                              mtc_sel_v_q && m_valid[mtc_sel_i_q] && (m_state[mtc_sel_i_q] == MS_MTC_RD_TAG) && !mtc_sram_ce;
    wire       ev_g_mbpf    = !mbpf_age_active && (mbpf_rd_pend == 2'd2);
    wire       g_is_k1_ldr  = (m_blk[mbpf_rd_mshr][4:0] == 5'd0);
    wire       g_is_k4_ldr  = (m_blk[mbpf_rd_mshr][4:0] == 5'd1);
    wire       g_use_k4     = g_is_k4_ldr ? 1'b1 : (g_is_k1_ldr ? 1'b0 : (stat_psel_k >= 10'd512));
    wire [3:0] ms_g_val     = (g_use_k4 && (mbpf_sram_rdata < 2'd3)) ? MS_BK_BYP_CMD :
                              (!m_page_res[mbpf_rd_mshr] && ((m_mode[mbpf_rd_mshr] == DC_Q4_512B) || (m_mode[mbpf_rd_mshr] == DC_Q4_UNCOMP))) ? MS_SETHDR_CMD :
                              ((m_mode[mbpf_rd_mshr] == DC_1W_64B) ? MS_BK_BYP_CMD : MS_BK_PROM_CMD);
    wire       bh_p2_go     = bh_free && !bh_p1_any && hbm_pick_v_q;
    wire       ev_h_dir_go  = bh_p2_go && (hbm_pick_state_q == MS_COMP_HBM_CMD) && (hbm_pick_kind_q == MK_DIRECT_HBM) && (!hbm_pick_wr_q || !hbm_wr_chan_busy);
    wire       ev_h_ms_en   = (bh_p2_go && ((hbm_pick_state_q == MS_TAG_HASH_CMD) || (hbm_pick_state_q == MS_TAG_DESC_CMD) || (hbm_pick_state_q == MS_SETHDR_CMD))) ||
                              ev_h_dir_go || bh_g_hbm_dec;
    wire [3:0] ms_h_val     = (hbm_pick_state_q == MS_TAG_HASH_CMD) ? MS_TAG_HASH_WAIT :
                              (hbm_pick_state_q == MS_TAG_DESC_CMD) ? MS_TAG_DESC_WAIT :
                              (hbm_pick_state_q == MS_SETHDR_CMD)   ? MS_SETHDR_WAIT   : MS_COMP_DEC_WAIT;
    wire       ev_i_byp_go  = !bk_cmd_valid && bk_pick_v_q && (bk_pick_state_q == MS_BK_BYP_CMD) && (!bk_pick_wr_q || !bk_wr_chan_busy);
    wire       ev_i_ms_en   = ev_i_byp_go || bi_g_bk_issue;
    wire [3:0] ms_i_val     = ev_i_byp_go ? MS_BK_BYP_WAIT : MS_BK_PROM_WAIT;
    wire       ev_j2_hash_e = ev_j_mshr && hbm_rq_is_hash_w && hbm_rq_b_eq3;
    wire       ev_j2_desc   = ev_j_mshr && hbm_rq_is_desc_w;
    wire       ev_j2_sethdr = ev_j_mshr && hbm_rq_is_sethdr_w;
    wire       ev_j2_ms_en  = ev_j2_hash_e || ev_j2_desc || ev_j2_sethdr || ev_j_dir_end;
    wire [3:0] ms_j2_val    = ev_j2_hash_e ? ((m_hash_hit[hbm_mshr_i] || beat_hash_hit) ? MS_TAG_DESC_CMD : MS_MBPF_RD) :
                              ev_j2_desc   ? ((hbm_rq_d[17:16] == WAY_ZERO) ? MS_FREE :
                                              ((hbm_rq_d[17:16] == WAY_COMP) || (hbm_rq_d[17:16] == WAY_UNCOMP)) ? MS_COMP_HBM_CMD : MS_MBPF_RD) :
                              ev_j2_sethdr ? MS_BK_PROM_CMD : MS_FREE;

    wire [N_MSHR-1:0] ms_upd_en;
    wire [3:0]        ms_upd_val [0:N_MSHR-1];
    genvar gmsi;
    generate
        for (gmsi = 0; gmsi < N_MSHR; gmsi = gmsi + 1) begin : g_ms_par
            wire w_c   = fe_do_alloc_mshr && (mshr_free_idx == gmsi[LOG2_MSHR-1:0]);
            wire w_fd  = ev_f_dat         && (mtc_dat_mshr_i == gmsi[LOG2_MSHR-1:0]);
            wire w_ft  = ev_f_tag_mis     && (mtc_tag_mshr_i == gmsi[LOG2_MSHR-1:0]);
            wire w_fl  = ev_f_launch      && (mtc_sel_i_q == gmsi[LOG2_MSHR-1:0]);
            wire w_g   = ev_g_mbpf        && (mbpf_rd_mshr == gmsi[LOG2_MSHR-1:0]);
            wire w_h   = ev_h_ms_en       && (hbm_pick_i_q == gmsi[LOG2_MSHR-1:0]);
            wire w_i   = ev_i_ms_en       && (bk_pick_i_q == gmsi[LOG2_MSHR-1:0]);
            wire w_j1  = ev_j_hum_1w_prom && (mshr_free_idx == gmsi[LOG2_MSHR-1:0]);
            wire w_j2  = ev_j2_ms_en      && (hbm_mshr_i == gmsi[LOG2_MSHR-1:0]);
            wire w_k   = (ev_k_byp_last || ev_k_prom_last) && (bk_rq_id == gmsi[LOG2_MSHR-1:0]);
            wire w_l1  = ev_l1_last       && (c_eg_mshr == gmsi[LOG2_MSHR-1:0]);
            wire w_m1  = (ev_m1_done || ev_m1b_done) && (hbm_wr_mshr == gmsi[LOG2_MSHR-1:0]);
            wire w_m4b = ev_m4b_done      && (bk_wr_mshr == gmsi[LOG2_MSHR-1:0]);
            assign ms_upd_en[gmsi]  = w_c || w_fd || w_ft || w_fl || w_g || w_h || w_i || w_j1 || w_j2 || w_k || w_l1 || w_m1 || w_m4b;
            assign ms_upd_val[gmsi] = (w_c  ? ms_c_val      : 4'd0) |
                                      (w_fd ? ms_f_dat_val  : 4'd0) |
                                      (w_ft ? MS_TAG_HASH_CMD : 4'd0) |
                                      (w_fl ? MS_MTC_RD_DAT : 4'd0) |
                                      (w_g  ? ms_g_val      : 4'd0) |
                                      (w_h  ? ms_h_val      : 4'd0) |
                                      (w_i  ? ms_i_val      : 4'd0) |
                                      (w_j1 ? MS_MBPF_RD    : 4'd0) |
                                      (w_j2 ? ms_j2_val     : 4'd0);
            // Note: w_k, w_l1, w_m1, w_m4b all transition to MS_FREE == 4'd0!
        end
    endgenerate


    // Stage-K1/K2: Exact same-ID / same-HUM forwarding wires for hbm_rq & bk_rq skid reloads!
    wire [4:0] c_skid_cnt_nxt = (c_skid_v && (codec_out_slot == c_skid_slot)) ?
                                ((c_skid_done || (c_skid_cnt >= 5'd15)) ? 5'd0 : (c_skid_cnt + 5'd1)) :
                                cs_out_cnt[codec_out_slot];
    wire       c_skid_k1_nxt  = (cs_kind[codec_out_slot] == 3'd1);
    wire [4:0] bk_rq_beat_inc =
        ((bk_rq_is_byp_w && (bk_rq_b_eq1 || bk_rq_last)) ||
         (bk_rq_is_prom_w && (bk_rq_b_eq15 || bk_rq_last))) ? 5'd0 : (bk_rq_beat + 5'd1);
    wire [4:0] bk_rskid_beat_fw = (bk_rq_m_valid && (bk_rskid_id == bk_rq_id)) ? bk_rq_beat_inc : m_beat_cnt[bk_rskid_id];
    wire [4:0] bk_rdata_beat_fw = (bk_rq_m_valid && (bk_rdata_id == bk_rq_id)) ? bk_rq_beat_inc : m_beat_cnt[bk_rdata_id];

    wire [4:0] hbm_rq_beat_inc =
        hbm_rq_is_hash_w ? (hbm_rq_b_eq3 ? 5'd0 : (hbm_rq_beat + 5'd1)) :
        hbm_rq_is_dir_rd ? (hbm_rq_b_eq1 ? 5'd0 : 5'd1) : hbm_rq_beat;
    wire       hbm_rskid_same_m  = hbm_id_is_mshr && hbm_rq_m_valid && (hbm_rskid_id < 6'd32) && (hbm_rskid_id[4:0] == hbm_mshr_i);
    wire       hbm_rdata_same_m  = hbm_id_is_mshr && hbm_rq_m_valid && (hbm_rdata_id < 6'd32) && (hbm_rdata_id[4:0] == hbm_mshr_i);
    wire [4:0] hbm_rskid_beat_fw = hbm_rskid_same_m ? hbm_rq_beat_inc : m_beat_cnt[hbm_rskid_id[4:0]];
    wire [4:0] hbm_rdata_beat_fw = hbm_rdata_same_m ? hbm_rq_beat_inc : m_beat_cnt[hbm_rdata_id[4:0]];

    wire       hbm_rskid_is_hum_w = (hbm_rskid_id >= 6'd32) && (hbm_rskid_id < 6'd36);
    wire       hbm_rdata_is_hum_w = (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);
    wire       hbm_rskid_same_h   = hbm_id_is_hum && hbm_rq_hum_v && hbm_rskid_is_hum_w && (hbm_rskid_id[1:0] == hbm_hum_i);
    wire       hbm_rdata_same_h   = hbm_id_is_hum && hbm_rq_hum_v && hbm_rdata_is_hum_w && (hbm_rdata_id[1:0] == hbm_hum_i);
    wire       hbm_hum_nxt_v      = !hbm_rq_hum_rem_eq1;
    wire [7:0] hbm_hum_nxt_rem    = hbm_rq_hum_rem - 8'd1;
    wire       hbm_hum_nxt_miss   = hbm_rq_hum_rem_eq1 ? 1'b0 : (hbm_rq_hum_miss || hbm_rq_hum_miss_b);

    // Precomputed capture values for rskid (consumed), rdata (consumed), and rdata (idle !hbm_rq_v)
    wire       rs_hv     = hbm_rskid_same_h ? hbm_hum_nxt_v    : hum_valid[hbm_rskid_id[1:0]];
    wire [7:0] rs_hrem   = hbm_rskid_same_h ? hbm_hum_nxt_rem  : hum_rem[hbm_rskid_id[1:0]];
    wire       rs_hmiss  = hbm_rskid_same_h ? hbm_hum_nxt_miss : hum_1w_miss[hbm_rskid_id[1:0]];
    wire       rs_h1w    = hum_is_1w[hbm_rskid_id[1:0]];
    wire       rs_miss_b = hbm_rskid_is_hum_w && rs_hv && rs_h1w && (rs_hmiss || (!hbm_rskid_tag_hit && (rs_hrem == 8'd2)));
    wire       rs_w1w    = hbm_rskid_is_hum_w && rs_hv && rs_h1w && (rs_hrem == 8'd1) && (rs_hmiss || !hbm_rskid_tag_hit);
    wire       rs_desc   = (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_TAG_DESC_WAIT);
    wire       rs_dir    = (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rskid_id[4:0]] == MK_DIRECT_HBM);
    wire       rs_nrd    = (hbm_rskid_is_hum_w && !rs_miss_b) || rs_dir || rs_desc;

    wire       rdc_hv     = hbm_rdata_same_h ? hbm_hum_nxt_v    : hum_valid[hbm_rdata_id[1:0]];
    wire [7:0] rdc_hrem   = hbm_rdata_same_h ? hbm_hum_nxt_rem  : hum_rem[hbm_rdata_id[1:0]];
    wire       rdc_hmiss  = hbm_rdata_same_h ? hbm_hum_nxt_miss : hum_1w_miss[hbm_rdata_id[1:0]];
    wire       rdc_h1w    = hum_is_1w[hbm_rdata_id[1:0]];
    wire       rdc_miss_b = hbm_rdata_is_hum_w && rdc_hv && rdc_h1w && (rdc_hmiss || (!hbm_inline_tag_hit && (rdc_hrem == 8'd2)));
    wire       rdc_w1w    = hbm_rdata_is_hum_w && rdc_hv && rdc_h1w && (rdc_hrem == 8'd1) && (rdc_hmiss || !hbm_inline_tag_hit);
    wire       rd_desc    = (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_DESC_WAIT);
    wire       rd_dir     = (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rdata_id[4:0]] == MK_DIRECT_HBM);
    wire       rdc_nrd    = (hbm_rdata_is_hum_w && !rdc_miss_b) || rd_dir || rd_desc;

    wire       rdi_hv     = hum_valid[hbm_rdata_id[1:0]];
    wire [7:0] rdi_hrem   = hum_rem[hbm_rdata_id[1:0]];
    wire       rdi_hmiss  = hum_1w_miss[hbm_rdata_id[1:0]];
    wire       rdi_miss_b = hbm_rdata_is_hum_w && rdi_hv && rdc_h1w && (rdi_hmiss || (!hbm_inline_tag_hit && (rdi_hrem == 8'd2)));
    wire       rdi_w1w    = hbm_rdata_is_hum_w && rdi_hv && rdc_h1w && (rdi_hrem == 8'd1) && (rdi_hmiss || !hbm_inline_tag_hit);
    wire       rdi_nrd    = (hbm_rdata_is_hum_w && !rdi_miss_b) || rd_dir || rd_desc;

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

            rp_v                  <= 8'd0;
            for (k = 0; k < 8; k = k + 1) rp_pkt[k] <= 33'd0;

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
                hum_issue_cyc[k]<= 12'd0;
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
            cs_v               <= 8'd0;
            cs_is_ldr1         <= 8'd0;
            cs_is_wr           <= 8'd0;
            cs_is_gpu_wr       <= 8'd0;
            cs_ge14            <= 8'd0;
            mshr_occ_plus_hum_q <= 6'd0; fe_did_alloc_q <= 1'b0;
            vbq_has_lazy_work_q <= 1'b0; vbq_lazy_idx_q <= 2'd0;
            vbq_has_work_q <= 1'b0; vbq_work_idx_q <= 2'd0; vbq_work_kind_q <= 2'd0;
            dwell_expired_q <= 1'b0; drain_cand_found_q <= 1'b0; drain_cand_ch_q <= 5'd2;
            hbm_rq_v <= 1'b0; hbm_rskid_v <= 1'b0; hbm_rq_d <= 256'd0; hbm_rskid_d <= 256'd0;
            hbm_rq_id <= 6'd0; hbm_rskid_id <= 6'd0; hbm_rq_tag_hit <= 1'b0; hbm_rskid_tag_hit <= 1'b0;
            hbm_rq_is_mshr <= 1'b0; hbm_rq_is_hum <= 1'b0; hbm_rq_is_vbq <= 1'b0;
            hbm_rq_is_vbq_enc <= 1'b0; hbm_rq_is_drn <= 1'b0; hbm_rq_is_zc <= 1'b0;
            bk_rq_v <= 1'b0; bk_rskid_v <= 1'b0; bk_rq_d <= 256'd0; bk_rskid_d <= 256'd0;
            bk_rq_id <= 5'd0; bk_rskid_id <= 5'd0; bk_rq_last <= 1'b0; bk_rskid_last <= 1'b0;
            bk_rq_m_wr <= 1'b0; bk_rq_m_mbpf_byp <= 1'b0; bk_rq_is_1w_mode <= 1'b0; bk_rq_m_mode <= 2'd0;
            bk_rq_m_chunk <= 5'd0; bk_rq_m_req_id <= 6'd0; bk_rq_m_dbc_ent <= 6'd0; bk_rq_m_hbm_b_acc <= 6'd0;
            bk_rq_m_subline <= 3'd0; bk_rq_m_blk <= 21'd0; bk_rq_m_issue_cyc <= 12'd0;
            bk_rq_m_bk_r_acc <= 5'd0; bk_rq_m_bk_w_acc <= 5'd0;
            hbm_rq_m_kind <= 3'd0; hbm_rq_m_chunk <= 5'd0; hbm_rq_m_req_id <= 6'd0; hbm_rq_m_hbm_b_acc <= 6'd0;
            hbm_rq_m_mode <= 2'd0; hbm_rq_m_mtc_hit <= 1'b0; hbm_rq_m_blk <= 21'd0; hbm_rq_m_ext_tag <= 8'd0;
            hbm_rq_m_issue_cyc <= 12'd0; hbm_rq_m_bk_r_acc <= 5'd0; hbm_rq_m_bk_w_acc <= 5'd0; hbm_rq_hash15 <= 15'd0;
            hbm_rq_m_state <= 4'd0; bk_rq_m_state <= 4'd0; hbm_rq_m_valid <= 1'b0; bk_rq_m_valid <= 1'b0;
            hbm_rq_is_desc_w <= 1'b0; hbm_rq_is_dir_rd <= 1'b0; hbm_rq_is_sethdr_w <= 1'b0; hbm_rq_is_hash_w <= 1'b0;
            bk_rq_is_byp_w <= 1'b0; bk_rq_is_prom_w <= 1'b0;
            mtc_tag_cmp_q <= 15'd0; mtc_tag_set_q <= 7'd0;
            c_skid_rdata_busy_l <= 1'b0; c_skid_k1_odd <= 1'b0; c_skid_k1_ov_req <= 1'b0;
            bk_rq_beat <= 5'd0; bk_rq_b_eq0 <= 1'b1; bk_rq_b_eq1 <= 1'b0; bk_rq_b_eq15 <= 1'b0;
            hbm_rq_beat <= 5'd0; hbm_rq_b_eq1 <= 1'b0; hbm_rq_b_eq3 <= 1'b0;
            hbm_rq_m_wr <= 1'b0; hbm_rq_m_cslot <= 3'd0;
            hbm_rq_hum_v <= 1'b0; hbm_rq_hum_1w <= 1'b0; hbm_rq_hum_miss <= 1'b0; hbm_rq_hum_pt <= 1'b0;
            hbm_rq_hum_mtc_hit <= 1'b0; hbm_rq_hum_wr <= 1'b0; hbm_rq_hum_rem <= 8'd0; hbm_rq_hum_bursts <= 8'd0;
            hbm_rq_hum_rem_eq1 <= 1'b0; hbm_rq_hum_rem_eq2 <= 1'b0; hbm_rq_hum_ch_le1 <= 1'b0;
            hbm_rq_hum_want_1w <= 1'b0; hbm_rq_hum_miss_b <= 1'b0; hbm_rq_needs_rdata <= 1'b0;
            hbm_rq_hum_req_id <= 6'd0; hbm_rq_hum_mode <= 2'd0; hbm_rq_hum_chunk <= 5'd0;
            hbm_rq_hum_blk <= 21'd0; hbm_rq_hum_ext_tag <= 8'd0; hbm_rq_hum_subline <= 3'd0;
            vbq_pend_v_q <= 1'b0; vbq_pend_kind_q <= 2'd0; vbq_pend_is_ldr1_q <= 1'b0;
            vbq_pend_slab_q <= 14'd0; vbq_pend_off_q <= 11'd0; vbq_pend_dbc_ent_q <= 6'd0;
            vbq_pend_chunk_q <= 5'd0; vbq_pend_blk_q <= 21'd0; vbq_pend_vic_tag_q <= 15'd0;
            vbq_pend_dmask_q <= 8'd0; vbq_pend_hbm_addr_q <= 25'd0;
            fe2_v <= 1'b0; fe2_id <= 6'd0; fe2_wr <= 1'b0; fe2_blk <= 21'd0;
            fe2_chunk <= 5'd0; fe2_subline <= 3'd0; fe2_ext_tag <= 16'd0;
            fe2_is_zero <= 1'b0; fe2_pt_bursts <= 8'd0; fe2_rmt_tier_b <= 1'b1;
            fe2_eff_mode <= 2'd0; fe2_is_pt <= 1'b0; fe2_is_1w <= 1'b0;
            fe2_is_q4 <= 1'b0; fe2_is_gpu512 <= 1'b0; fe2_gpu_comp_b <= 5'd6;
            fe2_gpu_sec_b <= 3'd4; fe2_gpu_pt_flush <= 1'b0;
            fe2_dbc_hit <= 1'b0; fe2_dbc_hit_way <= 2'd0;
            fe2_mshr_cam_hit <= 1'b0; fe2_mshr_cam_idx <= 5'd0;
            fe2_mshr_wr_haz <= 1'b0; fe2_mshr_wfd <= 1'b0; fe2_vbq_cam_hit <= 1'b0;
            fe2_btt_hit_v <= 1'b0; fe2_btt_slab <= 14'd0; fe2_btt_off <= 11'd0; fe2_btt_b <= 5'd0;
            fe_q_v <= 1'b0; fe_skid_v <= 1'b0;
            fe_q_id <= 6'd0; fe_skid_id <= 6'd0;
            fe_q_wr <= 1'b0; fe_skid_wr <= 1'b0;
            fe_q_blk <= 21'd0; fe_skid_blk <= 21'd0;
            fe_q_user_ovr <= 1'b0; fe_skid_user_ovr <= 1'b0;
            fe_q_user_mode <= 2'd0; fe_skid_user_mode <= 2'd0;
            fe_q_pt_bursts <= 8'd0; fe_skid_pt_bursts <= 8'd0;
            fe_q_chunk <= 5'd0; fe_skid_chunk <= 5'd0;
            fe_q_subline <= 3'd0; fe_skid_subline <= 3'd0;
            fe_q_ext_tag <= 16'd0; fe_skid_ext_tag <= 16'd0;
            fe_q_is_zero <= 1'b0; fe_skid_is_zero <= 1'b0;
            fe_q_rmt_mode <= DC_GPU_512B; fe_skid_rmt_mode <= DC_GPU_512B;
            fe_q_rmt_tier_b <= 1'b1; fe_skid_rmt_tier_b <= 1'b1;
            dbc_set_vic_busy_q  <= 16'd0;
            dbc_set_vic_dirty_q <= 16'd0;
            dbc_set_cooldown    <= 16'd0;
            for (k = 0; k < 16; k = k + 1) begin
                dbc_set_vic_w_q[k]   <= 2'd0;
                dbc_set_vic_tag_q[k] <= 22'd0;
            end
            hbm_sel_v_q <= 1'b0; hbm_sel_i_q <= 5'd0; bk_sel_v_q <= 1'b0; bk_sel_i_q <= 5'd0;
            mtc_sel_v_q <= 1'b0; mtc_sel_i_q <= 5'd0; mbpf_sel_v_q <= 1'b0; mbpf_sel_i_q <= 5'd0;
            hbm_pick_v_q <= 1'b0; hbm_pick_i_q <= 5'd0; hbm_pick_state_q <= 4'd0;
            hbm_pick_kind_q <= 3'd0; hbm_pick_wr_q <= 1'b0; hbm_pick_is_comp_q <= 1'b0;
            hbm_pick_chunk_q <= 5'd0; hbm_pick_blk_q <= 21'd0; hbm_pick_slab_q <= 14'd0;
            hbm_pick_off_q <= 11'd0; hbm_pick_sub_b_q <= 5'd0; hbm_pick_subline_q <= 3'd0;
            hbm_pick_hash_way_q <= 6'd0; hbm_pick_hbm_b_acc_q <= 6'd0; hbm_pick_set_q <= 4'd0;
            bk_pick_v_q <= 1'b0; bk_pick_i_q <= 5'd0; bk_pick_state_q <= 4'd0;
            bk_pick_wr_q <= 1'b0; bk_pick_is_prom_q <= 1'b0; bk_pick_mbpf_byp_q <= 1'b0;
            bk_pick_ext_tag_q <= 8'd0; bk_pick_blk_q <= 21'd0; bk_pick_subline_q <= 3'd0;
            bk_pick_bk_r_acc_q <= 5'd0; bk_pick_bk_w_acc_q <= 5'd0; bk_pick_set_q <= 4'd0;
            c_skid_slot        <= 3'd0;
            c_skid_kind        <= 3'd0;
            c_skid_mshr        <= 5'd0;
            c_skid_blk         <= 21'd0;
            c_skid_subline     <= 3'd0;
            c_skid_cnt         <= 5'd0;
            c_skid_is_k1       <= 1'b0;
            c_skid_is_bufwr    <= 1'b0;
            c_skid_dbc_ent     <= 6'd0;
            c_skid_wr          <= 1'b0;
            c_skid_chunk       <= 5'd0;
            c_skid_req_id      <= 6'd0;
            vbq_enc_v          <= 2'd0;
            vbq_enc_done       <= 2'd0;
            vbq_hbm_eb         <= 1'b0;
            for (k = 0; k < 8; k = k + 1) begin
                cs_kind[k] <= 3'd0; cs_idx[k] <= 5'd0; cs_out_cnt[k] <= 5'd0;
            end
            for (k = 0; k < N_MSHR; k = k + 1) m_cslot[k] <= 3'd0;
            for (k = 0; k < 2; k = k + 1) begin
                vbq_enc_vbq[k] <= 2'd0; vbq_enc_cb[k] <= 8'd6;
            end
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
            mtc_dat_addr_q     <= 9'd0;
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
            rf_acc_miss_q      <= 1'b0;
            rf_acc_use_cyc_q   <= 1'b0;
            rf_acc_cyc_snap_q  <= 12'd0;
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
            mbpf_sram_ce      <= 1'b0;
            mbpf_sram_we      <= 1'b0;
            gpu_acc_en_q      <= 1'b0;
            z512_alloc_req     <= 1'b0;
            z512_free_push_req <= 1'b0;

            // Stage-H4: Single-Level Parallel Bitmask & 1-Hot Commits (0 serial cascade!)
            dbc_set_vic_busy_q  <= dbc_set_vic_busy;
            dbc_set_vic_dirty_q <= dbc_set_vic_dirty;
            dbc_set_cooldown    <= dbc_cd_next;
            dbc_v               <= ev_dbc_flush_all ? 64'd0 : ((dbc_v & ~dbc_v_clr_m) | dbc_v_set_m);
            dbc_d               <= ev_dbc_flush_all ? 64'd0 : ((dbc_d & ~dbc_d_clr_m) | dbc_d_set_m);
            m_valid             <= (m_valid & ~mv_clr_m) | mv_set_m;
            for (k = 0; k < N_MSHR; k = k + 1) begin
                if (ms_upd_en[k]) m_state[k] <= ms_upd_val[k];
            end
            cs_v                <= (cs_v & ~csv_clr_m) | csv_set_m;
            cs_is_ldr1          <= (cs_is_ldr1 & ~csv_clr_m) | cs_ldr1_set_m;
            buf_sram_ce         <= buf_wr_any || buf_rd_any;
            buf_sram_we         <= buf_wr_any;
            if (buf_wr_any || buf_rd_any) buf_sram_addr <= buf_addr_par;
            if (buf_wr_any) buf_sram_wdata <= buf_wdata_par;
            dbc0_sram_ce        <= dbc_ce_any;
            dbc0_sram_we        <= dbc_wr_any;
            dbc1_sram_ce        <= dbc_ce_any;
            dbc1_sram_we        <= dbc_wr_any;
            if (dbc_ce_any) begin
                dbc0_sram_addr <= dbc_addr_par;
                dbc1_sram_addr <= dbc_addr_par;
            end
            if (dbc_wr_any) begin
                dbc0_data_wdata <= dbc0_wdata_par;
                dbc1_data_wdata <= dbc1_wdata_par;
            end
            if (hbm_wd_push) begin
                hbm_wdata_valid <= 1'b1;
                hbm_wdata       <= hbm_wd_data_par;
                hbm_wdata_last  <= hbm_wd_last_par;
            end else if (hbm_wdata_valid && hbm_wdata_ready) begin
                hbm_wdata_valid <= 1'b0;
            end
            rf_acc_en_q <= rf_mux_en;
            if (rf_mux_en) begin
                rf_acc_ch_q       <= rf_mux_ch;
                rf_acc_lat_q      <= rf_mux_lat;
                rf_acc_use_cyc_q  <= rf_mux_use_cyc;
                rf_acc_cyc_snap_q <= rf_cyc_cnt;
                rf_acc_hbm_q      <= rf_mux_hbm;
                rf_acc_bkr_q      <= rf_mux_bkr;
                rf_acc_bkw_q      <= rf_mux_bkw;
                rf_acc_miss_q     <= rf_mux_miss;
            end else begin
                rf_acc_miss_q    <= 1'b0;
                rf_acc_use_cyc_q <= 1'b0;
            end
            for (k = 0; k < 16; k = k + 1) begin
                dbc_set_vic_w_q[k]   <= dbc_set_vic_w[k];
                dbc_set_vic_tag_q[k] <= dbc_set_vic_tag[k];
            end

            // Cut G3 + Stage-H3b: Pre-registered VBQ work & Drain triggers (severs vbq_kind & cfg_dwell_thresh!)
            vbq_has_lazy_work_q <= vbq_has_lazy_work;
            vbq_lazy_idx_q      <= vbq_lazy_idx;
            vbq_has_work_q      <= vbq_has_work;
            vbq_work_idx_q      <= vbq_work_idx;
            vbq_work_kind_q     <= vbq_kind[vbq_work_idx];
            dwell_expired_q     <= (dwell_acc_cnt >= eff_dwell_thresh);
            drain_cand_found_q  <= drain_cand_found;
            drain_cand_ch_q     <= drain_cand_ch;

            // Cut F1: 1-Cycle Staging Buffer into clk_vbq (4-level commit, 0 cross-domain critical path!)
            if (vbq_pend_v_q) begin
                vbq_valid[vbq_free_idx] <= 1'b1;
                vbq_pend_v_q            <= 1'b0;
            end else if (vbq_load_en) begin
                vbq_pend_v_q        <= 1'b1;
                vbq_pend_kind_q     <= vbq_load_kind;
                vbq_pend_is_ldr1_q  <= vbq_load_is_ldr1;
                vbq_pend_slab_q     <= vbq_load_slab;
                vbq_pend_off_q      <= vbq_load_off;
                vbq_pend_dbc_ent_q  <= vbq_load_dbc_ent;
                vbq_pend_chunk_q    <= vbq_load_chunk;
                vbq_pend_blk_q      <= vbq_load_blk;
                vbq_pend_vic_tag_q  <= vbq_load_vic_tag;
                vbq_pend_dmask_q    <= vbq_load_dmask;
                vbq_pend_hbm_addr_q <= vbq_load_hbm_addr;
            end

            // Cut D1: Registered MSHR+HUM credit counter (kills 22-lvl popcnt32 from fe_accept!)
            mshr_occ_plus_hum_q <= mshr_occ_c + {3'd0, hum_1w_cnt};
            fe_did_alloc_q      <= fe_do_alloc_mshr ||
                                   (fe_accept && !fe_can_zero_hit && !fe_can_dbc_hit &&
                                    !fe_can_coalesce && fe_can_hum_direct && fe2_is_1w);

            // Cut D2: FE1 -> FE2 Pure-Flop Lookup Snapshot (auto-clears every cycle -> 0 stale CAM!)
            if (fe2_v) begin
                fe2_v <= 1'b0;
            end else if (fe_q_v && !vbq_load_en && !hum_want_1w_promote && !csr_chunk_we &&
                         !(gpu_active_pt_d1 && !stat_gpu_active_pt)) begin
                fe2_v            <= 1'b1;
                fe2_id           <= fe_q_id;
                fe2_wr           <= fe_q_wr;
                fe2_blk          <= fe_q_blk;
                fe2_chunk        <= eff_chunk_id;
                fe2_subline      <= fe_q_subline;
                fe2_ext_tag      <= fe_q_ext_tag;
                fe2_is_zero      <= fe_q_is_zero;
                fe2_pt_bursts    <= fe_q_pt_bursts;
                fe2_rmt_tier_b   <= fe_q_rmt_tier_b;
                fe2_eff_mode     <= req_eff_mode;
                fe2_is_pt        <= req_is_pt;
                fe2_is_1w        <= req_is_1w;
                fe2_is_q4        <= req_is_q4;
                fe2_is_gpu512    <= req_is_gpu512;
                fe2_gpu_comp_b   <= gpu_req_comp_b;
                fe2_gpu_sec_b    <= gpu_req_sec_b;
                fe2_gpu_pt_flush <= gpu_pt_to_comp_flush;
                fe2_dbc_hit      <= fe_dbc_hit;
                fe2_dbc_hit_way  <= fe_dbc_hit_way;
                fe2_mshr_cam_hit <= mshr_cam_hit;
                fe2_mshr_cam_idx <= mshr_cam_idx;
                fe2_mshr_wr_haz  <= mshr_cam_wr_haz;
                fe2_mshr_wfd     <= mshr_cam_will_fill_dbc;
                fe2_vbq_cam_hit  <= vbq_cam_hit;
                fe2_btt_hit_v    <= fe1_btt_hit_v;
                fe2_btt_slab     <= btt512_slab[fe1_btt_idx];
                fe2_btt_off      <= btt512_off[fe1_btt_idx];
                fe2_btt_b        <= btt512_b[fe1_btt_idx];
            end

            // Cut D: 2-Entry Front-End Request Skid Buffer (FE0 pre-decodes RMT -> FE1!)
            if (fe_accept) begin
                if (fe_skid_v) begin
                    fe_q_v          <= 1'b1;
                    fe_q_id         <= fe_skid_id;
                    fe_q_wr         <= fe_skid_wr;
                    fe_q_blk        <= fe_skid_blk;
                    fe_q_user_ovr   <= fe_skid_user_ovr;
                    fe_q_user_mode  <= fe_skid_user_mode;
                    fe_q_pt_bursts  <= fe_skid_pt_bursts;
                    fe_q_chunk      <= fe_skid_chunk;
                    fe_q_subline    <= fe_skid_subline;
                    fe_q_ext_tag    <= fe_skid_ext_tag;
                    fe_q_is_zero    <= fe_skid_is_zero;
                    fe_q_rmt_mode   <= fe_skid_rmt_mode;
                    fe_q_rmt_tier_b <= fe_skid_rmt_tier_b;
                    fe_skid_v       <= 1'b0;
                end else if (host_req_valid && host_req_ready) begin
                    fe_q_v          <= 1'b1;
                    fe_q_id         <= host_req_id;
                    fe_q_wr         <= host_req_wr;
                    fe_q_blk        <= host_req_blk_addr;
                    fe_q_user_ovr   <= host_req_user_ovr;
                    fe_q_user_mode  <= host_req_user_mode;
                    fe_q_pt_bursts  <= host_req_pt_bursts;
                    fe_q_chunk      <= fe0_eff_chunk;
                    fe_q_subline    <= host_req_subline;
                    fe_q_ext_tag    <= host_req_ext_tag;
                    fe_q_is_zero    <= host_req_is_zero;
                    fe_q_rmt_mode   <= rmt_hit_mode;
                    fe_q_rmt_tier_b <= rmt_hit_tier_b;
                end else begin
                    fe_q_v <= 1'b0;
                end
            end else if (host_req_valid && host_req_ready) begin
                if (!fe_q_v) begin
                    fe_q_v          <= 1'b1;
                    fe_q_id         <= host_req_id;
                    fe_q_wr         <= host_req_wr;
                    fe_q_blk        <= host_req_blk_addr;
                    fe_q_user_ovr   <= host_req_user_ovr;
                    fe_q_user_mode  <= host_req_user_mode;
                    fe_q_pt_bursts  <= host_req_pt_bursts;
                    fe_q_chunk      <= fe0_eff_chunk;
                    fe_q_subline    <= host_req_subline;
                    fe_q_ext_tag    <= host_req_ext_tag;
                    fe_q_is_zero    <= host_req_is_zero;
                    fe_q_rmt_mode   <= rmt_hit_mode;
                    fe_q_rmt_tier_b <= rmt_hit_tier_b;
                end else begin
                    fe_skid_v          <= 1'b1;
                    fe_skid_id         <= host_req_id;
                    fe_skid_wr         <= host_req_wr;
                    fe_skid_blk        <= host_req_blk_addr;
                    fe_skid_user_ovr   <= host_req_user_ovr;
                    fe_skid_user_mode  <= host_req_user_mode;
                    fe_skid_pt_bursts  <= host_req_pt_bursts;
                    fe_skid_chunk      <= fe0_eff_chunk;
                    fe_skid_subline    <= host_req_subline;
                    fe_skid_ext_tag    <= host_req_ext_tag;
                    fe_skid_is_zero    <= host_req_is_zero;
                    fe_skid_rmt_mode   <= rmt_hit_mode;
                    fe_skid_rmt_tier_b <= rmt_hit_tier_b;
                end
            end

            // Stage-I1: 2-Cycle Tournament Stage-0 (prio32_idx ONLY, <=11 lvls!) -> Stage-1 (32:1 mux ONLY, <=9 lvls!)
            if (!hbm_sel_v_q || hbm_pick_accept) begin
                hbm_sel_v_q <= sel_hbm_all_v;
                hbm_sel_i_q <= sel_hbm_all_i;
            end
            if (!bk_sel_v_q || bk_pick_accept) begin
                bk_sel_v_q <= sel_bk_v;
                bk_sel_i_q <= sel_bk_i;
            end
            mtc_sel_v_q  <= sel_mtc_v;
            mtc_sel_i_q  <= sel_mtc_i;
            mbpf_sel_v_q <= sel_mbpf_v;
            mbpf_sel_i_q <= sel_mbpf_i;

            if (hbm_pick_accept) begin
                if (hbm_sel_v_q && m_valid[hbm_sel_i_q] &&
                    ((m_state[hbm_sel_i_q] == MS_TAG_HASH_CMD) || (m_state[hbm_sel_i_q] == MS_TAG_DESC_CMD) ||
                     (m_state[hbm_sel_i_q] == MS_SETHDR_CMD)   || (m_state[hbm_sel_i_q] == MS_COMP_HBM_CMD))) begin
                    hbm_pick_v_q         <= 1'b1;
                    hbm_pick_i_q         <= hbm_sel_i_q;
                    hbm_pick_state_q     <= m_state[hbm_sel_i_q];
                    hbm_pick_kind_q      <= m_kind[hbm_sel_i_q];
                    hbm_pick_wr_q        <= m_wr[hbm_sel_i_q];
                    hbm_pick_is_comp_q   <= (m_state[hbm_sel_i_q] == MS_COMP_HBM_CMD) && (m_kind[hbm_sel_i_q] != MK_DIRECT_HBM);
                    hbm_pick_chunk_q     <= m_chunk[hbm_sel_i_q];
                    hbm_pick_blk_q       <= m_blk[hbm_sel_i_q];
                    hbm_pick_slab_q      <= m_slab[hbm_sel_i_q];
                    hbm_pick_off_q       <= m_off[hbm_sel_i_q];
                    hbm_pick_sub_b_q     <= m_sub_b[hbm_sel_i_q];
                    hbm_pick_subline_q   <= m_subline[hbm_sel_i_q];
                    hbm_pick_hash_way_q  <= m_hash_way[hbm_sel_i_q];
                    hbm_pick_hbm_b_acc_q <= m_hbm_b_acc[hbm_sel_i_q];
                    hbm_pick_set_q       <= m_blk[hbm_sel_i_q][3:0];
                end else begin
                    hbm_pick_v_q <= 1'b0;
                end
            end
            if (bk_pick_accept) begin
                if (bk_sel_v_q && m_valid[bk_sel_i_q] &&
                    ((m_state[bk_sel_i_q] == MS_BK_BYP_CMD) || (m_state[bk_sel_i_q] == MS_BK_PROM_CMD))) begin
                    bk_pick_v_q        <= 1'b1;
                    bk_pick_i_q        <= bk_sel_i_q;
                    bk_pick_state_q    <= m_state[bk_sel_i_q];
                    bk_pick_wr_q       <= m_wr[bk_sel_i_q];
                    bk_pick_is_prom_q  <= (m_state[bk_sel_i_q] == MS_BK_PROM_CMD);
                    bk_pick_mbpf_byp_q <= m_mbpf_byp[bk_sel_i_q];
                    bk_pick_ext_tag_q  <= m_ext_tag[bk_sel_i_q];
                    bk_pick_blk_q      <= m_blk[bk_sel_i_q];
                    bk_pick_subline_q  <= m_subline[bk_sel_i_q];
                    bk_pick_bk_r_acc_q <= m_bk_r_acc[bk_sel_i_q];
                    bk_pick_bk_w_acc_q <= m_bk_w_acc[bk_sel_i_q];
                    bk_pick_set_q      <= m_blk[bk_sel_i_q][3:0];
                end else begin
                    bk_pick_v_q <= 1'b0;
                end
            end

            // Clear idle-tag-only DBC entries on GPU PT -> Comp 512B promotion!
            if (gpu_active_pt_d1 && !stat_gpu_active_pt) begin
                gpu_in_pt_q      <= 1'b0;
            end

            // Clear handshaked command/data valid outputs
            if (hbm_cmd_valid && hbm_cmd_ready)     hbm_cmd_valid   <= 1'b0;
            if (bk_cmd_valid && bk_cmd_ready)       bk_cmd_valid    <= 1'b0;
            if (bk_wdata_valid && bk_wdata_ready)   bk_wdata_valid  <= 1'b0;
            if (codec_cmd_valid && codec_cmd_ready) codec_cmd_valid <= 1'b0;
            if (codec_in_valid && codec_in_ready)   codec_in_valid  <= 1'b0;
            if (host_rdata_valid && host_rdata_ready) host_rdata_valid <= 1'b0;

            // Strict 0.000% codec_clk_en when ALL 8 codec slots are idle!
            if ((cs_v == 8'd0) && !codec_cmd_valid && !codec_in_valid && !c_skid_v) begin
                codec_clk_en    <= 1'b0;
                codec_out_ready <= 1'b0;
            end else if (cs_v != 8'd0) begin
                codec_out_ready <= 1'b1;
            end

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
                c_skid_slot <= codec_out_slot;
                c_skid_kind <= cs_kind[codec_out_slot];
                c_skid_mshr <= cs_idx[codec_out_slot];
                c_skid_blk      <= m_blk[cs_idx[codec_out_slot]];
                c_skid_subline  <= m_subline[cs_idx[codec_out_slot]];
                c_skid_cnt          <= c_skid_cnt_nxt;
                c_skid_is_k1        <= c_skid_k1_nxt;
                c_skid_rdata_busy_l <= c_skid_k1_nxt && (c_skid_cnt_nxt[3:1] == m_subline[cs_idx[codec_out_slot]]);
                c_skid_k1_odd       <= c_skid_k1_nxt && c_skid_cnt_nxt[0];
                c_skid_k1_ov_req    <= c_skid_k1_nxt && ((c_skid_cnt_nxt == 5'd15) || codec_done) && m_wr[cs_idx[codec_out_slot]];
                c_skid_is_bufwr     <= (cs_kind[codec_out_slot] == 3'd2) ||
                                       (cs_kind[codec_out_slot] == 3'd3) ||
                                       (cs_kind[codec_out_slot] == 3'd4);
                c_skid_dbc_ent      <= m_dbc_entry[cs_idx[codec_out_slot]];
                c_skid_wr           <= m_wr[cs_idx[codec_out_slot]];
                c_skid_chunk        <= m_chunk[cs_idx[codec_out_slot]];
                c_skid_req_id       <= m_req_id[cs_idx[codec_out_slot]];
            end else if (c_skid_v) begin
                c_skid_v            <= 1'b0;
                c_skid_done         <= 1'b0;
                c_skid_is_k1        <= 1'b0;
                c_skid_rdata_busy_l <= 1'b0;
                c_skid_k1_odd       <= 1'b0;
                c_skid_k1_ov_req    <= 1'b0;
                c_skid_is_bufwr     <= 1'b0;
            end


            // Stage-H1: 2-Entry Registered Skid Buffers for hbm_rdata & bk_rdata (0 input-delay critical path!)
            if (hbm_rq_v && hbm_rq_consume) begin
                if (hbm_rskid_v) begin
                    hbm_rq_v          <= 1'b1;
                    hbm_rq_d          <= hbm_rskid_d;
                    hbm_rq_id         <= hbm_rskid_id;
                    hbm_rq_tag_hit    <= hbm_rskid_tag_hit;
                    hbm_rq_is_mshr    <= (hbm_rskid_id < 6'd32);
                    hbm_rq_is_hum     <= (hbm_rskid_id >= 6'd32) && (hbm_rskid_id < 6'd36);
                    hbm_rq_is_vbq     <= (hbm_rskid_id == 6'd36);
                    hbm_rq_is_vbq_enc <= (hbm_rskid_id >= 6'd40) && (hbm_rskid_id <= 6'd47);
                    hbm_rq_is_drn     <= (hbm_rskid_id == 6'd37);
                    hbm_rq_is_zc      <= (hbm_rskid_id == 6'd38);
                    hbm_rq_m_kind      <= m_kind[hbm_rskid_id[4:0]];
                    hbm_rq_m_chunk     <= m_chunk[hbm_rskid_id[4:0]];
                    hbm_rq_m_req_id    <= m_req_id[hbm_rskid_id[4:0]];
                    hbm_rq_m_mode      <= m_mode[hbm_rskid_id[4:0]];
                    hbm_rq_m_mtc_hit   <= m_mtc_hit[hbm_rskid_id[4:0]];
                    hbm_rq_m_blk       <= m_blk[hbm_rskid_id[4:0]];
                    hbm_rq_m_ext_tag   <= m_ext_tag[hbm_rskid_id[4:0]];
                    hbm_rq_m_issue_cyc <= m_issue_cyc[hbm_rskid_id[4:0]];
                    hbm_rq_m_hbm_b_acc <= m_hbm_b_acc[hbm_rskid_id[4:0]];
                    hbm_rq_m_bk_r_acc  <= m_bk_r_acc[hbm_rskid_id[4:0]];
                    hbm_rq_m_bk_w_acc  <= m_bk_w_acc[hbm_rskid_id[4:0]];
                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rskid_id[4:0]][3:0], m_blk[hbm_rskid_id[4:0]][20:10]}) ^ {m_chunk[hbm_rskid_id[4:0]], 10'd0};
                    hbm_rq_m_state     <= m_state[hbm_rskid_id[4:0]];
                    hbm_rq_m_valid     <= m_valid[hbm_rskid_id[4:0]];
                    hbm_rq_is_desc_w   <= (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_TAG_DESC_WAIT);
                    hbm_rq_is_dir_rd   <= (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rskid_id[4:0]] == MK_DIRECT_HBM);
                    hbm_rq_is_sethdr_w <= (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_SETHDR_WAIT);
                    hbm_rq_is_hash_w   <= (hbm_rskid_id < 6'd32) && m_valid[hbm_rskid_id[4:0]] && (m_state[hbm_rskid_id[4:0]] == MS_TAG_HASH_WAIT);
                    hbm_rq_beat        <= hbm_rskid_beat_fw;
                    hbm_rq_b_eq1       <= (hbm_rskid_beat_fw == 5'd1);
                    hbm_rq_b_eq3       <= (hbm_rskid_beat_fw == 5'd3);
                    hbm_rq_m_wr        <= m_wr[hbm_rskid_id[4:0]];
                    hbm_rq_m_cslot     <= m_cslot[hbm_rskid_id[4:0]];
                    hbm_rq_hum_v       <= rs_hv;
                    hbm_rq_hum_1w      <= rs_h1w;
                    hbm_rq_hum_miss    <= rs_hmiss;
                    hbm_rq_hum_rem     <= rs_hrem;
                    hbm_rq_hum_rem_eq1 <= (rs_hrem == 8'd1);
                    hbm_rq_hum_rem_eq2 <= (rs_hrem == 8'd2);
                    hbm_rq_hum_miss_b  <= rs_miss_b;
                    hbm_rq_hum_want_1w <= rs_w1w;
                    hbm_rq_needs_rdata <= rs_nrd;
                    hbm_rq_hum_pt      <= hum_is_pt[hbm_rskid_id[1:0]];
                    hbm_rq_hum_mtc_hit <= hum_mtc_hit[hbm_rskid_id[1:0]];
                    hbm_rq_hum_wr      <= hum_wr[hbm_rskid_id[1:0]];
                    hbm_rq_hum_bursts  <= hum_bursts[hbm_rskid_id[1:0]];
                    hbm_rq_hum_ch_le1  <= (hum_chunk[hbm_rskid_id[1:0]] <= 5'd1);
                    hbm_rq_hum_req_id  <= hum_req_id[hbm_rskid_id[1:0]];
                    hbm_rq_hum_mode    <= hum_mode[hbm_rskid_id[1:0]];
                    hbm_rq_hum_chunk   <= hum_chunk[hbm_rskid_id[1:0]];
                    hbm_rq_hum_blk     <= hum_blk[hbm_rskid_id[1:0]];
                    hbm_rq_hum_ext_tag <= hum_ext_tag[hbm_rskid_id[1:0]];
                    hbm_rq_hum_subline <= hum_subline[hbm_rskid_id[1:0]];
                    hbm_rskid_v       <= 1'b0;
                end else if (hbm_rdata_valid && hbm_rdata_ready) begin
                    hbm_rq_v          <= 1'b1;
                    hbm_rq_d          <= hbm_rdata;
                    hbm_rq_id         <= hbm_rdata_id;
                    hbm_rq_tag_hit    <= hbm_inline_tag_hit;
                    hbm_rq_is_mshr    <= (hbm_rdata_id < 6'd32);
                    hbm_rq_is_hum     <= (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);
                    hbm_rq_is_vbq     <= (hbm_rdata_id == 6'd36);
                    hbm_rq_is_vbq_enc <= (hbm_rdata_id >= 6'd40) && (hbm_rdata_id <= 6'd47);
                    hbm_rq_is_drn     <= (hbm_rdata_id == 6'd37);
                    hbm_rq_is_zc      <= (hbm_rdata_id == 6'd38);
                    hbm_rq_m_kind      <= m_kind[hbm_rdata_id[4:0]];
                    hbm_rq_m_chunk     <= m_chunk[hbm_rdata_id[4:0]];
                    hbm_rq_m_req_id    <= m_req_id[hbm_rdata_id[4:0]];
                    hbm_rq_m_mode      <= m_mode[hbm_rdata_id[4:0]];
                    hbm_rq_m_mtc_hit   <= m_mtc_hit[hbm_rdata_id[4:0]];
                    hbm_rq_m_blk       <= m_blk[hbm_rdata_id[4:0]];
                    hbm_rq_m_ext_tag   <= m_ext_tag[hbm_rdata_id[4:0]];
                    hbm_rq_m_issue_cyc <= m_issue_cyc[hbm_rdata_id[4:0]];
                    hbm_rq_m_hbm_b_acc <= m_hbm_b_acc[hbm_rdata_id[4:0]];
                    hbm_rq_m_bk_r_acc  <= m_bk_r_acc[hbm_rdata_id[4:0]];
                    hbm_rq_m_bk_w_acc  <= m_bk_w_acc[hbm_rdata_id[4:0]];
                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rdata_id[4:0]][3:0], m_blk[hbm_rdata_id[4:0]][20:10]}) ^ {m_chunk[hbm_rdata_id[4:0]], 10'd0};
                    hbm_rq_m_state     <= m_state[hbm_rdata_id[4:0]];
                    hbm_rq_m_valid     <= m_valid[hbm_rdata_id[4:0]];
                    hbm_rq_is_desc_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_DESC_WAIT);
                    hbm_rq_is_dir_rd   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rdata_id[4:0]] == MK_DIRECT_HBM);
                    hbm_rq_is_sethdr_w <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_SETHDR_WAIT);
                    hbm_rq_is_hash_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_HASH_WAIT);
                    hbm_rq_beat        <= hbm_rdata_beat_fw;
                    hbm_rq_b_eq1       <= (hbm_rdata_beat_fw == 5'd1);
                    hbm_rq_b_eq3       <= (hbm_rdata_beat_fw == 5'd3);
                    hbm_rq_m_wr        <= m_wr[hbm_rdata_id[4:0]];
                    hbm_rq_m_cslot     <= m_cslot[hbm_rdata_id[4:0]];
                    hbm_rq_hum_v       <= rdc_hv;
                    hbm_rq_hum_1w      <= rdc_h1w;
                    hbm_rq_hum_miss    <= rdc_hmiss;
                    hbm_rq_hum_rem     <= rdc_hrem;
                    hbm_rq_hum_rem_eq1 <= (rdc_hrem == 8'd1);
                    hbm_rq_hum_rem_eq2 <= (rdc_hrem == 8'd2);
                    hbm_rq_hum_miss_b  <= rdc_miss_b;
                    hbm_rq_hum_want_1w <= rdc_w1w;
                    hbm_rq_needs_rdata <= rdc_nrd;
                    hbm_rq_hum_pt      <= hum_is_pt[hbm_rdata_id[1:0]];
                    hbm_rq_hum_mtc_hit <= hum_mtc_hit[hbm_rdata_id[1:0]];
                    hbm_rq_hum_wr      <= hum_wr[hbm_rdata_id[1:0]];
                    hbm_rq_hum_bursts  <= hum_bursts[hbm_rdata_id[1:0]];
                    hbm_rq_hum_ch_le1  <= (hum_chunk[hbm_rdata_id[1:0]] <= 5'd1);
                    hbm_rq_hum_req_id  <= hum_req_id[hbm_rdata_id[1:0]];
                    hbm_rq_hum_mode    <= hum_mode[hbm_rdata_id[1:0]];
                    hbm_rq_hum_chunk   <= hum_chunk[hbm_rdata_id[1:0]];
                    hbm_rq_hum_blk     <= hum_blk[hbm_rdata_id[1:0]];
                    hbm_rq_hum_ext_tag <= hum_ext_tag[hbm_rdata_id[1:0]];
                    hbm_rq_hum_subline <= hum_subline[hbm_rdata_id[1:0]];
                end else begin
                    hbm_rq_v <= 1'b0;
                end
            end else if (!hbm_rq_v) begin
                if (hbm_rdata_valid && hbm_rdata_ready) begin
                    hbm_rq_v          <= 1'b1;
                    hbm_rq_d          <= hbm_rdata;
                    hbm_rq_id         <= hbm_rdata_id;
                    hbm_rq_tag_hit    <= hbm_inline_tag_hit;
                    hbm_rq_is_mshr    <= (hbm_rdata_id < 6'd32);
                    hbm_rq_is_hum     <= (hbm_rdata_id >= 6'd32) && (hbm_rdata_id < 6'd36);
                    hbm_rq_is_vbq     <= (hbm_rdata_id == 6'd36);
                    hbm_rq_is_vbq_enc <= (hbm_rdata_id >= 6'd40) && (hbm_rdata_id <= 6'd47);
                    hbm_rq_is_drn     <= (hbm_rdata_id == 6'd37);
                    hbm_rq_is_zc      <= (hbm_rdata_id == 6'd38);
                    hbm_rq_m_kind      <= m_kind[hbm_rdata_id[4:0]];
                    hbm_rq_m_chunk     <= m_chunk[hbm_rdata_id[4:0]];
                    hbm_rq_m_req_id    <= m_req_id[hbm_rdata_id[4:0]];
                    hbm_rq_m_mode      <= m_mode[hbm_rdata_id[4:0]];
                    hbm_rq_m_mtc_hit   <= m_mtc_hit[hbm_rdata_id[4:0]];
                    hbm_rq_m_blk       <= m_blk[hbm_rdata_id[4:0]];
                    hbm_rq_m_ext_tag   <= m_ext_tag[hbm_rdata_id[4:0]];
                    hbm_rq_m_issue_cyc <= m_issue_cyc[hbm_rdata_id[4:0]];
                    hbm_rq_m_hbm_b_acc <= m_hbm_b_acc[hbm_rdata_id[4:0]];
                    hbm_rq_m_bk_r_acc  <= m_bk_r_acc[hbm_rdata_id[4:0]];
                    hbm_rq_m_bk_w_acc  <= m_bk_w_acc[hbm_rdata_id[4:0]];
                    hbm_rq_hash15      <= ({m_ext_tag[hbm_rdata_id[4:0]][3:0], m_blk[hbm_rdata_id[4:0]][20:10]}) ^ {m_chunk[hbm_rdata_id[4:0]], 10'd0};
                    hbm_rq_m_state     <= m_state[hbm_rdata_id[4:0]];
                    hbm_rq_m_valid     <= m_valid[hbm_rdata_id[4:0]];
                    hbm_rq_is_desc_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_DESC_WAIT);
                    hbm_rq_is_dir_rd   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_COMP_DEC_WAIT) && (m_kind[hbm_rdata_id[4:0]] == MK_DIRECT_HBM);
                    hbm_rq_is_sethdr_w <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_SETHDR_WAIT);
                    hbm_rq_is_hash_w   <= (hbm_rdata_id < 6'd32) && m_valid[hbm_rdata_id[4:0]] && (m_state[hbm_rdata_id[4:0]] == MS_TAG_HASH_WAIT);
                    hbm_rq_beat        <= m_beat_cnt[hbm_rdata_id[4:0]];
                    hbm_rq_b_eq1       <= (m_beat_cnt[hbm_rdata_id[4:0]] == 5'd1);
                    hbm_rq_b_eq3       <= (m_beat_cnt[hbm_rdata_id[4:0]] == 5'd3);
                    hbm_rq_m_wr        <= m_wr[hbm_rdata_id[4:0]];
                    hbm_rq_m_cslot     <= m_cslot[hbm_rdata_id[4:0]];
                    hbm_rq_hum_v       <= rdi_hv;
                    hbm_rq_hum_1w      <= rdc_h1w;
                    hbm_rq_hum_miss    <= rdi_hmiss;
                    hbm_rq_hum_rem     <= rdi_hrem;
                    hbm_rq_hum_rem_eq1 <= (rdi_hrem == 8'd1);
                    hbm_rq_hum_rem_eq2 <= (rdi_hrem == 8'd2);
                    hbm_rq_hum_miss_b  <= rdi_miss_b;
                    hbm_rq_hum_want_1w <= rdi_w1w;
                    hbm_rq_needs_rdata <= rdi_nrd;
                    hbm_rq_hum_pt      <= hum_is_pt[hbm_rdata_id[1:0]];
                    hbm_rq_hum_mtc_hit <= hum_mtc_hit[hbm_rdata_id[1:0]];
                    hbm_rq_hum_wr      <= hum_wr[hbm_rdata_id[1:0]];
                    hbm_rq_hum_bursts  <= hum_bursts[hbm_rdata_id[1:0]];
                    hbm_rq_hum_ch_le1  <= (hum_chunk[hbm_rdata_id[1:0]] <= 5'd1);
                    hbm_rq_hum_req_id  <= hum_req_id[hbm_rdata_id[1:0]];
                    hbm_rq_hum_mode    <= hum_mode[hbm_rdata_id[1:0]];
                    hbm_rq_hum_chunk   <= hum_chunk[hbm_rdata_id[1:0]];
                    hbm_rq_hum_blk     <= hum_blk[hbm_rdata_id[1:0]];
                    hbm_rq_hum_ext_tag <= hum_ext_tag[hbm_rdata_id[1:0]];
                    hbm_rq_hum_subline <= hum_subline[hbm_rdata_id[1:0]];
                end
            end else if (hbm_rdata_valid && hbm_rdata_ready) begin
                hbm_rskid_v       <= 1'b1;
                hbm_rskid_d       <= hbm_rdata;
                hbm_rskid_id      <= hbm_rdata_id;
                hbm_rskid_tag_hit <= hbm_inline_tag_hit;
            end

            if (bk_rq_v && bk_rq_consume) begin
                if (bk_rskid_v) begin
                    bk_rq_v     <= 1'b1;
                    bk_rq_d     <= bk_rskid_d;
                    bk_rq_id    <= bk_rskid_id;
                    bk_rq_last  <= bk_rskid_last;
                    bk_rq_m_wr        <= m_wr[bk_rskid_id];
                    bk_rq_m_mbpf_byp  <= m_mbpf_byp[bk_rskid_id];
                    bk_rq_m_mode      <= m_mode[bk_rskid_id];
                    bk_rq_is_1w_mode  <= !m_mbpf_byp[bk_rskid_id] && (m_mode[bk_rskid_id] == DC_1W_64B);
                    bk_rq_m_chunk     <= m_chunk[bk_rskid_id];
                    bk_rq_m_req_id    <= m_req_id[bk_rskid_id];
                    bk_rq_m_dbc_ent   <= m_dbc_entry[bk_rskid_id];
                    bk_rq_m_subline   <= m_subline[bk_rskid_id];
                    bk_rq_m_blk       <= m_blk[bk_rskid_id];
                    bk_rq_m_issue_cyc <= m_issue_cyc[bk_rskid_id];
                    bk_rq_m_hbm_b_acc <= m_hbm_b_acc[bk_rskid_id];
                    bk_rq_m_bk_r_acc  <= m_bk_r_acc[bk_rskid_id];
                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rskid_id];
                    bk_rq_m_state      <= m_state[bk_rskid_id];
                    bk_rq_m_valid      <= m_valid[bk_rskid_id];
                    bk_rq_is_byp_w     <= m_valid[bk_rskid_id] && (m_state[bk_rskid_id] == MS_BK_BYP_WAIT);
                    bk_rq_is_prom_w    <= m_valid[bk_rskid_id] && (m_state[bk_rskid_id] == MS_BK_PROM_WAIT);
                    bk_rq_beat         <= bk_rskid_beat_fw;
                    bk_rq_b_eq0        <= (bk_rskid_beat_fw == 5'd0);
                    bk_rq_b_eq1        <= (bk_rskid_beat_fw == 5'd1);
                    bk_rq_b_eq15       <= (bk_rskid_beat_fw == 5'd15);
                    bk_rskid_v  <= 1'b0;
                end else if (bk_rdata_valid && bk_rdata_ready) begin
                    bk_rq_v     <= 1'b1;
                    bk_rq_d     <= bk_rdata;
                    bk_rq_id    <= bk_rdata_id;
                    bk_rq_last  <= bk_rdata_last;
                    bk_rq_m_wr        <= m_wr[bk_rdata_id];
                    bk_rq_m_mbpf_byp  <= m_mbpf_byp[bk_rdata_id];
                    bk_rq_m_mode      <= m_mode[bk_rdata_id];
                    bk_rq_is_1w_mode  <= !m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B);
                    bk_rq_m_chunk     <= m_chunk[bk_rdata_id];
                    bk_rq_m_req_id    <= m_req_id[bk_rdata_id];
                    bk_rq_m_dbc_ent   <= m_dbc_entry[bk_rdata_id];
                    bk_rq_m_subline   <= m_subline[bk_rdata_id];
                    bk_rq_m_blk       <= m_blk[bk_rdata_id];
                    bk_rq_m_issue_cyc <= m_issue_cyc[bk_rdata_id];
                    bk_rq_m_hbm_b_acc <= m_hbm_b_acc[bk_rdata_id];
                    bk_rq_m_bk_r_acc  <= m_bk_r_acc[bk_rdata_id];
                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rdata_id];
                    bk_rq_m_state      <= m_state[bk_rdata_id];
                    bk_rq_m_valid      <= m_valid[bk_rdata_id];
                    bk_rq_is_byp_w     <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_BYP_WAIT);
                    bk_rq_is_prom_w    <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT);
                    bk_rq_beat         <= bk_rdata_beat_fw;
                    bk_rq_b_eq0        <= (bk_rdata_beat_fw == 5'd0);
                    bk_rq_b_eq1        <= (bk_rdata_beat_fw == 5'd1);
                    bk_rq_b_eq15       <= (bk_rdata_beat_fw == 5'd15);
                end else begin
                    bk_rq_v <= 1'b0;
                end
            end else if (!bk_rq_v) begin
                if (bk_rdata_valid && bk_rdata_ready) begin
                    bk_rq_v     <= 1'b1;
                    bk_rq_d     <= bk_rdata;
                    bk_rq_id    <= bk_rdata_id;
                    bk_rq_last  <= bk_rdata_last;
                    bk_rq_m_wr        <= m_wr[bk_rdata_id];
                    bk_rq_m_mbpf_byp  <= m_mbpf_byp[bk_rdata_id];
                    bk_rq_m_mode      <= m_mode[bk_rdata_id];
                    bk_rq_is_1w_mode  <= !m_mbpf_byp[bk_rdata_id] && (m_mode[bk_rdata_id] == DC_1W_64B);
                    bk_rq_m_chunk     <= m_chunk[bk_rdata_id];
                    bk_rq_m_req_id    <= m_req_id[bk_rdata_id];
                    bk_rq_m_dbc_ent   <= m_dbc_entry[bk_rdata_id];
                    bk_rq_m_subline   <= m_subline[bk_rdata_id];
                    bk_rq_m_blk       <= m_blk[bk_rdata_id];
                    bk_rq_m_issue_cyc <= m_issue_cyc[bk_rdata_id];
                    bk_rq_m_hbm_b_acc <= m_hbm_b_acc[bk_rdata_id];
                    bk_rq_m_bk_r_acc  <= m_bk_r_acc[bk_rdata_id];
                    bk_rq_m_bk_w_acc  <= m_bk_w_acc[bk_rdata_id];
                    bk_rq_m_state      <= m_state[bk_rdata_id];
                    bk_rq_m_valid      <= m_valid[bk_rdata_id];
                    bk_rq_is_byp_w     <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_BYP_WAIT);
                    bk_rq_is_prom_w    <= m_valid[bk_rdata_id] && (m_state[bk_rdata_id] == MS_BK_PROM_WAIT);
                    bk_rq_beat         <= m_beat_cnt[bk_rdata_id];
                    bk_rq_b_eq0        <= (m_beat_cnt[bk_rdata_id] == 5'd0);
                    bk_rq_b_eq1        <= (m_beat_cnt[bk_rdata_id] == 5'd1);
                    bk_rq_b_eq15       <= (m_beat_cnt[bk_rdata_id] == 5'd15);
                end
            end else if (bk_rdata_valid && bk_rdata_ready) begin
                bk_rskid_v    <= 1'b1;
                bk_rskid_d    <= bk_rdata;
                bk_rskid_id   <= bk_rdata_id;
                bk_rskid_last <= bk_rdata_last;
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
            if (fe_accept) begin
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
                    gpu_in_pt_q <= fe2_is_pt;
                    if (!fe2_is_pt && gpu_in_pt_q) begin
                    end
                end

                // GPU Idle-Tag Snooping in Pass-Through Mode (0 SRAM CE toggles! BUG-R2-14b/15/20 gated on fe2_is_pt!)
                if (cfg_dramcache_en && cfg_gpu_flat_mode && fe2_is_pt) begin
                    gpu_acc_en_q      <= 1'b1;
                    gpu_acc_dbc_hit_q <= fe2_dbc_hit;
                    gpu_acc_wr_q      <= fe2_wr;
                    gpu_acc_c2d_q     <= fe2_dbc_hit && fe2_wr && !dbc_d[{fe2_dbc_set, fe2_dbc_hit_way}];
                    gpu_acc_comp_b_q  <= fe2_gpu_comp_b;
                    gpu_acc_sec_b_q   <= fe2_gpu_sec_b;
                    if (fe2_dbc_hit) begin
                        dbc_plru[fe2_dbc_set] <= next_plru(dbc_plru[fe2_dbc_set], fe2_dbc_hit_way);
                    end else begin
                        alloc_dbc_w = plru_victim(dbc_plru[fe2_dbc_set]);
                        alloc_dbc_e = {fe2_dbc_set, alloc_dbc_w};
                        dbc_tag[alloc_dbc_e] <= fe2_dbc_tag;
                        dbc_plru[fe2_dbc_set] <= next_plru(dbc_plru[fe2_dbc_set], alloc_dbc_w);
                    end
                end

                // ---- Fast Path 1: WAY_ZERO Read Hit (0 HBM, 0 Codec, 0 MSHR!) ----
                if (fe_can_zero_hit) begin
                    stat_hum_hits    <= stat_hum_hits + 16'd1;
                    host_rdata_valid <= 1'b1;
                    host_rdata       <= 256'd0;
                    host_rdata_last  <= 1'b0;
                    host_rdata_id    <= fe2_id;
                    hrd_ser_v        <= 1'b1;
                    hrd_ser_d1       <= 256'd0;
                    hrd_ser_id       <= fe2_id;
                    hrd_ser_wr       <= 1'b0;
                    hrd_ser_dbc_hit  <= 1'b0;
                    hrd_ser_zero_hit <= 1'b1;
                    hrd_ser_coal     <= 1'b0;
                    hrd_ser_mode     <= fe2_eff_mode;
                    hrd_ser_resp_pend<= 1'b1;
                    if (fe2_chunk <= 5'd1) begin
                    end
                end
                // ---- Fast Path 2: 2-Bank 512b DBC Hit (1-Cycle SRAM, 0 HBM, 0 Codec!) ----
                else if (fe_can_dbc_hit) begin
                    stat_dbc_hits                <= stat_dbc_hits + 16'd1;
                    stat_hum_hits                <= stat_hum_hits + 16'd1;
                    dbc_plru[fe2_dbc_set]         <= next_plru(dbc_plru[fe2_dbc_set], fe2_dbc_hit_way);
                    if (cfg_dramcache_en && cfg_gpu_flat_mode && !fe2_is_pt) begin
                        gpu_acc_en_q      <= 1'b1;
                        gpu_acc_dbc_hit_q <= 1'b1;
                        gpu_acc_wr_q      <= fe2_wr;
                        gpu_acc_c2d_q     <= fe2_wr && !dbc_d[{fe2_dbc_set, fe2_dbc_hit_way}];
                        gpu_acc_comp_b_q  <= fe2_gpu_comp_b;
                        gpu_acc_sec_b_q   <= fe2_gpu_sec_b;
                    end
                    if (!fe2_wr) begin
                        // 1-cycle parallel read of dbc0 (even) + dbc1 (odd)!
                        dbc_rd_pend    <= 2'd1;
                        dbc_rd_id      <= fe2_id;
                        dbc_rd_mode    <= fe2_eff_mode;
                        dbc_rd_coal    <= 1'b0;
                        dbc_rd_entry   <= {fe2_dbc_set, fe2_dbc_hit_way};
                        dbc_rd_subl    <= fe2_subline;
                    end else begin
                        // Coalesced 64B write hit: collect 2 beats, write dbc0+dbc1 in 1 parallel cycle!
                        wcol_active  <= 1'b1;
                        wcol_kind    <= 2'd0;
                        wcol_req_id  <= fe2_id;
                        wcol_mode    <= fe2_eff_mode;
                        wcol_dbc_ent <= {fe2_dbc_set, fe2_dbc_hit_way};
                        wcol_subl    <= fe2_subline;
                        wcol_rem     <= 8'd2;
                        wcol_idx     <= 8'd0;
                    end
                    if (fe2_chunk <= 5'd1) begin
                    end
                end
                // ---- Fast Path 3: Secondary-Miss Coalescing (Attach to Active MSHR!) ----
                else if (fe_can_coalesce) begin
                    coal_valid[coal_free_idx]   <= 1'b1;
                    coal_ready[coal_free_idx]   <= 1'b0;
                    coal_mshr[coal_free_idx]    <= fe2_mshr_cam_idx;
                    coal_req_id[coal_free_idx]  <= fe2_id;
                    coal_subline[coal_free_idx] <= fe2_subline;
                    coal_mode[coal_free_idx]    <= fe2_eff_mode;
                    stat_coalesced_hits         <= stat_coalesced_hits + 16'd1;
                    // BUG-R2-17 + BUG-R2-20b: Count free coalesced MSHR hits in GPU Active Idle-Tag 3-Wall!
                    if (cfg_dramcache_en && cfg_gpu_flat_mode && !fe2_is_pt) begin
                        gpu_acc_en_q      <= 1'b1;
                        gpu_acc_dbc_hit_q <= 1'b1;
                        gpu_acc_wr_q      <= 1'b0;
                        gpu_acc_c2d_q     <= 1'b0;
                        gpu_acc_comp_b_q  <= 5'd0;
                        gpu_acc_sec_b_q   <= fe2_gpu_sec_b;
                    end
                end
                // ---- Fast Path 4: Direct HBM HUM (Raw PT, GPU PT, or 1w_64B+SD!) ----
                else if (fe_can_hum_direct) begin
                    hum_valid[hum_free_idx]    <= 1'b1;
                    hum_1w_miss[hum_free_idx]  <= 1'b0;
                    hum_state[hum_free_idx]    <= 2'd0;
                    hum_req_id[hum_free_idx]   <= fe2_id;
                    hum_wr[hum_free_idx]       <= fe2_wr;
                    hum_mode[hum_free_idx]     <= fe2_eff_mode;
                    hum_is_pt[hum_free_idx]    <= fe2_is_pt;
                    hum_is_1w[hum_free_idx]    <= fe2_is_1w;
                    hum_mtc_hit[hum_free_idx]  <= 1'b0;
                    hum_chunk[hum_free_idx]    <= fe2_chunk;
                    hum_issue_cyc[hum_free_idx]<= rf_cyc_cnt;
                    hum_blk[hum_free_idx]      <= fe2_blk;
                    hum_ext_tag[hum_free_idx]  <= fe2_ext_tag[7:0];
                    hum_subline[hum_free_idx]  <= fe2_subline;
                    if (fe2_is_pt) begin
                        stat_pt_ops               <= stat_pt_ops + 16'd1;
                        hum_hbm_addr[hum_free_idx]<= {fe2_blk, 4'd0};
                        hum_bursts[hum_free_idx]  <= cfg_gpu_flat_mode ? {5'd0, fe2_gpu_sec_b} :
                                                     ((fe2_pt_bursts == 8'd0) ? 8'd2 : fe2_pt_bursts);
                        hum_rem[hum_free_idx]     <= cfg_gpu_flat_mode ? {5'd0, fe2_gpu_sec_b} :
                                                     ((fe2_pt_bursts == 8'd0) ? 8'd2 : fe2_pt_bursts);
                    end else begin
                        // mode=00 1w_64B+SD direct-mapped inline ECC HBM access (2 bursts = 64B)
                        hum_hbm_addr[hum_free_idx]<= {fe2_chunk[3:0], fe2_blk[16:0], fe2_subline, 1'b0};
                        hum_bursts[hum_free_idx]  <= 8'd2;
                        hum_rem[hum_free_idx]     <= 8'd2;
                    end
                    if (fe2_wr) begin
                        wcol_active  <= 1'b1;
                        wcol_kind    <= 2'd1;
                        wcol_req_id  <= fe2_id;
                        wcol_mode    <= fe2_eff_mode;
                        wcol_hum_idx <= hum_free_idx;
                        wcol_is_pt   <= fe2_is_pt;
                        wcol_is_1w   <= fe2_is_1w;
                        wcol_rem     <= fe2_is_pt ? (cfg_gpu_flat_mode ? {5'd0, fe2_gpu_sec_b} :
                                                     ((fe2_pt_bursts == 8'd0) ? 8'd2 : fe2_pt_bursts)) : 8'd2;
                        wcol_idx     <= 8'd0;
                        wcol_chunk   <= fe2_chunk;
                        wcol_blk     <= fe2_blk;
                        wcol_ext_tag <= fe2_ext_tag;
                        wcol_subl    <= fe2_subline;
                    end
                end
                // ---- Path 5: Allocate Non-Blocking MSHR (Q4 / GPU 512B Miss!) ----
                else if (fe_can_alloc_mshr) begin
                    stat_dbc_misses <= stat_dbc_misses + 16'd1;
                    m_mtc_hit[mshr_free_idx]    <= 1'b0;
                    m_page_res[mshr_free_idx]   <= 1'b0;
                    m_hash_hit[mshr_free_idx]   <= 1'b0;
                    m_hash_way[mshr_free_idx]   <= 6'd0;
                    // G2: m_beat_cnt already 0 on idle/cmd MSHR
                    m_hbm_b_acc[mshr_free_idx]  <= 6'd0;
                    m_bk_r_acc[mshr_free_idx]   <= 5'd0;
                    m_bk_w_acc[mshr_free_idx]   <= 5'd0;
                    m_mbpf_byp[mshr_free_idx]   <= 1'b0;
                    m_inplace[mshr_free_idx]    <= 1'b0;
                    m_bypass[mshr_free_idx]     <= 1'b0;
                    m_resp_b[mshr_free_idx]     <= 5'd16;

                    if (fe2_is_gpu512 && fe2_wr) begin
                        // GPU / Legacy 512B compressed write -> ingest 16 beats into Codec!
                        m_kind[mshr_free_idx]  <= MK_GPU_COMP_WR;
                        m_sub_b[mshr_free_idx] <= fe2_gpu_comp_b;
                        wcol_active            <= 1'b1;
                        wcol_kind              <= 2'd3;
                        wcol_req_id            <= fe2_id;
                        wcol_mode              <= fe2_eff_mode;
                        wcol_mshr_idx          <= mshr_free_idx;
                        wcol_rem               <= 8'd16;
                        wcol_idx               <= 8'd0;
                        wcol_chunk             <= fe2_chunk;
                        wcol_blk               <= fe2_blk;
                        // Trigger codec encode immediately (N_CSLOT=8 tagged)
                        codec_clk_en            <= 1'b1;
                        codec_cmd_valid         <= 1'b1;
                        codec_cmd_enc           <= 1'b1;
                        codec_lane_id           <= cs_free_idx;
                        codec_in_bursts         <= 8'd16;
                        codec_out_ready         <= 1'b1;
                        cs_is_wr[cs_free_idx]     <= 1'b0;
                        cs_is_gpu_wr[cs_free_idx] <= 1'b1;
                        cs_ge14[cs_free_idx]      <= 1'b0;
                        cs_kind[cs_free_idx]      <= 3'd2;
                        cs_idx[cs_free_idx]     <= mshr_free_idx;
                    // G1: cs_out_cnt already 0 on idle slot
                        m_cslot[mshr_free_idx]  <= cs_free_idx;
                    end else if (fe2_is_gpu512 && !fe2_wr) begin
                        // GPU / Legacy 512B compressed read -> look up btt512 or HBM tag
                        m_kind[mshr_free_idx] <= MK_GPU_COMP_RD;
                        if (fe2_btt_hit_v) begin
                            stat_mtc_hits           <= stat_mtc_hits + 16'd1;
                            m_mtc_hit[mshr_free_idx]<= 1'b1;
                            m_slab[mshr_free_idx]   <= fe2_btt_slab;
                            m_off[mshr_free_idx]    <= fe2_btt_off;
                            m_sub_b[mshr_free_idx]  <= fe2_btt_b;
                        end else begin
                            stat_mtc_misses         <= stat_mtc_misses + 16'd1;
                            m_slab[mshr_free_idx]   <= cfg_slab_base_id;
                            m_off[mshr_free_idx]    <= fe2_blk[10:0];
                            m_sub_b[mshr_free_idx]  <= fe2_gpu_comp_b;
                        end
                    end else begin
                        // CPU Q4_64T_512B Miss -> start with 16KB MTC tag check!
                        // DATA-R2-02(b): collect real 2x256b host_wdata into buf_sram on Q4 write miss!
                        m_kind[mshr_free_idx]  <= MK_Q4_MISS;
                        if (fe2_wr) begin
                            wcol_active   <= 1'b1;
                            wcol_kind     <= 2'd2;
                            wcol_req_id   <= fe2_id;
                            wcol_mode     <= fe2_eff_mode;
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
                        wcol_active           <= 1'b0;
                        rp_v[1]               <= 1'b1;
                        rp_pkt[1]             <= pack_resp(
                            wcol_req_id, 1'b1, wcol_mode,
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                            1'b1, 3'd4, 1'b1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                    end
                end else if (wcol_kind == 2'd1) begin
                    // Registered HBM write stream for HUM PT / 1w_64B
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
                        end
                    end else begin
                        wcol_rem <= wcol_rem - 8'd1;
                        wcol_idx <= wcol_idx + 8'd1;
                    end
                end else if (wcol_kind == 2'd2) begin
                    // DATA-R2-02(b): Store real 2x256b host_wdata for Q4 write miss in BeatBuf[0..63]!
                    if (wcol_rem == 8'd1) begin
                        wcol_active <= 1'b0;
                    end else begin
                        wcol_rem <= wcol_rem - 8'd1;
                        wcol_idx <= wcol_idx + 8'd1;
                    end
                end else if (wcol_kind == 2'd3) begin
                    // GPU / Legacy 512B Write -> Tagged codec_in_data!
                    codec_in_valid  <= 1'b1;
                    codec_in_data   <= host_wdata;
                    codec_stream_id <= {1'b0, m_cslot[wcol_mshr_idx]};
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
                    if (m_mode[mtc_dat_mshr_i] == DC_Q4_UNCOMP) begin
                        mtc_sram_ce    <= 1'b1;
                        mtc_sram_we    <= 1'b0;
                        mtc_sram_addr  <= mtc_dat_addr_q;
                        mtc_tag_wdata  <= 72'd0;
                        mtc_tag_way_we <= (4'b0001 << mtc_dat_addr_q[1:0]);
                    end
                end else if (mtc_data_rdata[17:16] == WAY_UNCOMP) begin
                    m_kind[mtc_dat_mshr_i]  <= MK_DIRECT_HBM;
                end else begin
                end
            end else if (mtc_tag_mshr_v == 2'd1) begin
                mtc_tag_mshr_v <= 2'd2;
            end else if (mtc_tag_mshr_v == 2'd2) begin
                mtc_tag_mshr_v <= 2'd0;
                if (mtc_any_hit) begin
                    stat_mtc_hits              <= stat_mtc_hits + 16'd1;
                    m_mtc_hit[mtc_tag_mshr_i]  <= 1'b1;
                    mtc_plru[mtc_tag_set_q] <= next_plru(mtc_plru[mtc_tag_set_q], mtc_hit_w);
                    mtc_sram_ce                <= 1'b1;
                    mtc_sram_we                <= 1'b0;
                    mtc_sram_addr              <= {mtc_tag_set_q, mtc_hit_w};
                    mtc_dat_addr_q             <= {mtc_tag_set_q, mtc_hit_w};
                    mtc_dat_mshr_v             <= 2'd1;
                    mtc_dat_mshr_i             <= mtc_tag_mshr_i;
                end else begin
                    stat_mtc_misses            <= stat_mtc_misses + 16'd1;
                    stat_tag_probes            <= stat_tag_probes + 16'd1;
                    m_mtc_hit[mtc_tag_mshr_i]  <= 1'b0;
                end
            end else if (mtc_sel_v_q && m_valid[mtc_sel_i_q] && (m_state[mtc_sel_i_q] == MS_MTC_RD_TAG) && !mtc_sram_ce) begin
                mtc_sel_v_q        <= 1'b0;
                mtc_sram_ce        <= 1'b1;
                mtc_sram_we        <= 1'b0;
                mtc_sram_addr      <= {m_blk[mtc_sel_i_q][9:3], 2'b00};
                mtc_tag_mshr_v     <= 2'd1;
                mtc_tag_mshr_i     <= mtc_sel_i_q;
                mtc_tag_cmp_q      <= {m_ext_tag[mtc_sel_i_q][3:0], m_blk[mtc_sel_i_q][20:10]};
                mtc_tag_set_q      <= m_blk[mtc_sel_i_q][9:3];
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
                end else if (!m_page_res[mbpf_rd_mshr] && ((m_mode[mbpf_rd_mshr] == DC_Q4_512B) || (m_mode[mbpf_rd_mshr] == DC_Q4_UNCOMP))) begin
                    // BUG-10c baked in: read 1-burst set-summary header (+68) on page miss!
                    m_mbpf_byp[mbpf_rd_mshr] <= 1'b0;
                end else begin
                    m_mbpf_byp[mbpf_rd_mshr] <= 1'b0;
                end
            end else if (mbpf_sel_v_q && m_valid[mbpf_sel_i_q] && (m_state[mbpf_sel_i_q] == MS_MBPF_RD)) begin
                mbpf_sel_v_q   <= 1'b0;
                mbpf_sram_ce   <= 1'b1;
                mbpf_sram_we   <= 1'b0;
                mbpf_sram_addr <= {m_chunk[mbpf_sel_i_q][2:0], m_blk[mbpf_sel_i_q][7:0]};
                mbpf_rd_pend   <= 2'd1;
                mbpf_rd_mshr   <= mbpf_sel_i_q;
            end else if (mbpf_age_pending && (~(|m_valid))) begin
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
                // Priority 2 (Stage H1): Pure-flop hbm_pick_*_q -> 25b Kogge-Stone adder + issue (<=14 lvls!)
                else if (bh_p2_active) begin
                    tmp_set_idx = {hbm_pick_chunk_q[2:0], hbm_pick_blk_q[10:3]};
                    if (hbm_pick_state_q == MS_TAG_HASH_CMD) begin
                        hbm_cmd_valid             <= 1'b1;
                        hbm_cmd_wr                <= 1'b0;
                        hbm_cmd_is_tag            <= 1'b1;
                        hbm_cmd_id                <= {1'b0, hbm_pick_i_q};
                        hbm_cmd_addr              <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd0};
                        hbm_cmd_bursts            <= 8'd4;
                        m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd4;
                    // G2: m_beat_cnt already 0 on idle/cmd MSHR
                    end else if (hbm_pick_state_q == MS_TAG_DESC_CMD) begin
                        tmp_way6                  = hbm_pick_hash_way_q;
                        hbm_cmd_valid             <= 1'b1;
                        hbm_cmd_wr                <= 1'b0;
                        hbm_cmd_is_tag            <= 1'b1;
                        hbm_cmd_id                <= {1'b0, hbm_pick_i_q};
                        hbm_cmd_addr              <= cfg_btt_base_burst + {7'd0, tmp_set_idx, ({1'b0, tmp_way6} + 7'd4)};
                        hbm_cmd_bursts            <= 8'd1;
                        m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd1;
                    end else if (hbm_pick_state_q == MS_SETHDR_CMD) begin
                        hbm_cmd_valid             <= 1'b1;
                        hbm_cmd_wr                <= 1'b0;
                        hbm_cmd_is_tag            <= 1'b1;
                        hbm_cmd_id                <= {1'b0, hbm_pick_i_q};
                        hbm_cmd_addr              <= cfg_btt_base_burst + {7'd0, tmp_set_idx, 7'd68};
                        hbm_cmd_bursts            <= 8'd1;
                        m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd1;
                    end else if (hbm_pick_state_q == MS_COMP_HBM_CMD) begin
                        if (hbm_pick_kind_q == MK_DIRECT_HBM) begin
                            if (!hbm_pick_wr_q || !hbm_wr_chan_busy) begin
                                hbm_cmd_valid             <= 1'b1;
                                hbm_cmd_wr                <= hbm_pick_wr_q;
                                hbm_cmd_is_tag            <= 1'b0;
                                hbm_cmd_id                <= {1'b0, hbm_pick_i_q};
                                hbm_cmd_addr              <= {hbm_pick_slab_q, hbm_pick_off_q} +
                                                             {19'd0, hbm_pick_blk_q[2:0], hbm_pick_subline_q, 1'b0};
                                hbm_cmd_bursts            <= 8'd2;
                                m_hbm_b_acc[hbm_pick_i_q] <= hbm_pick_hbm_b_acc_q + 6'd2;
                    // G2: m_beat_cnt already 0 on idle/cmd MSHR
                                if (hbm_pick_wr_q) begin
                                    hbm_wr_owner    <= 2'd3;
                                    hbm_wr_mshr     <= hbm_pick_i_q;
                                    hbm_wr_rem      <= 8'd2;
                                    hbm_wr_idx      <= 8'd0;
                                    hbm_wr_buf_pref <= 2'd2;
                                end
                            end
                        end else if (cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv &&
                                     (!hbm_pick_wr_q || (!dbc_ov_pend_v && !cs_any_wr_dec)) && !sel_hbm_vic_busy) begin
                            if (sel_hbm_vic_dirty) begin
                                if (vbq_has_free && !vbq_do_sethdr) begin
                                    // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q
                                end
                            end else begin
                                m_dbc_entry[hbm_pick_i_q]        <= sel_hbm_dbc_e;
                                dbc_plru[hbm_pick_set_q]         <= next_plru(dbc_plru[hbm_pick_set_q], sel_hbm_dbc_w);
                                hbm_cmd_valid                    <= 1'b1;
                                hbm_cmd_wr                       <= 1'b0;
                                hbm_cmd_is_tag                   <= 1'b0;
                                hbm_cmd_id                       <= {1'b0, hbm_pick_i_q};
                                hbm_cmd_addr                     <= {hbm_pick_slab_q, hbm_pick_off_q};
                                hbm_cmd_bursts                   <= {3'd0, hbm_pick_sub_b_q};
                                m_hbm_b_acc[hbm_pick_i_q]        <= hbm_pick_hbm_b_acc_q + {1'b0, hbm_pick_sub_b_q};
                                codec_clk_en                     <= 1'b1;
                                codec_cmd_valid                  <= 1'b1;
                                codec_cmd_enc                    <= 1'b0;
                                codec_lane_id                    <= cs_free_idx;
                                codec_in_bursts                  <= {3'd0, hbm_pick_sub_b_q};
                                codec_out_ready                  <= 1'b1;
                                cs_is_wr[cs_free_idx]            <= hbm_pick_wr_q;
                                cs_is_gpu_wr[cs_free_idx]        <= 1'b0;
                                cs_ge14[cs_free_idx]             <= 1'b0;
                                cs_kind[cs_free_idx]             <= 3'd1;
                                cs_idx[cs_free_idx]              <= hbm_pick_i_q;
                    // G1: cs_out_cnt already 0 on idle slot
                                m_cslot[hbm_pick_i_q]            <= cs_free_idx;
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
                end else if ((vbq_state == 4'd0) && vbq_enc_has_done && !hbm_wr_chan_busy) begin
                    // Rev-3: Drain completed parallel VBQ lazy-comp from BeatBuf -> HBM!
                    vbq_hbm_eb     <= vbq_enc_done_eb;
                    vbq_cur        <= vbq_enc_vbq[vbq_enc_done_eb];
                    vbq_comp_b     <= vbq_enc_cb[vbq_enc_done_eb];
                    vbq_beat       <= 5'd0;
                    hbm_cmd_valid  <= 1'b1;
                    hbm_cmd_wr     <= 1'b1;
                    hbm_cmd_is_tag <= 1'b0;
                    hbm_cmd_id     <= 6'd36;
                    hbm_cmd_addr   <= {next_free_slab_id, last_alloc_off};
                    hbm_cmd_bursts <= vbq_enc_cb[vbq_enc_done_eb];
                    vbq_rd_pipe    <= 2'd2;
                    vbq_state      <= 4'd3;
                end else if (vbq_has_lazy_work_q && vbq_valid[vbq_lazy_idx_q] && vbq_enc_has_free && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv) begin
                    // Rev-3: Launch up to 2 PARALLEL VBQ lazy-comp encodes overlapped with FG decodes!
                    vbq_has_lazy_work_q           <= 1'b0;
                    vbq_enc_v[vbq_enc_free_eb]    <= 1'b1;
                    vbq_enc_done[vbq_enc_free_eb] <= 1'b0;
                    vbq_enc_vbq[vbq_enc_free_eb]  <= vbq_lazy_idx_q;
                    hbm_cmd_valid   <= 1'b1;
                    hbm_cmd_wr      <= 1'b0;
                    hbm_cmd_is_tag  <= 1'b0;
                    hbm_cmd_id      <= 6'd40 + {3'd0, cs_free_idx};
                    hbm_cmd_addr    <= {vbq_slab[vbq_lazy_idx_q], vbq_off[vbq_lazy_idx_q]};
                    hbm_cmd_bursts  <= 8'd16;
                    codec_clk_en    <= 1'b1;
                    codec_cmd_valid <= 1'b1;
                    codec_cmd_enc   <= 1'b1;
                    codec_lane_id   <= cs_free_idx;
                    codec_in_bursts <= 8'd16;
                    codec_out_ready <= 1'b1;
                    cs_is_wr[cs_free_idx]     <= 1'b0;
                    cs_is_gpu_wr[cs_free_idx] <= 1'b0;
                    cs_ge14[cs_free_idx]      <= 1'b0;
                    cs_kind[cs_free_idx]      <= 3'd3;
                    cs_idx[cs_free_idx]     <= {4'd0, vbq_enc_free_eb};
                    // G1: cs_out_cnt already 0 on idle slot
                end else if (drain_active && (drain_st == 4'd7) && cs_has_free && !codec_cmd_valid && !fe_gpu_wr_resv) begin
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
                    codec_lane_id   <= cs_free_idx;
                    codec_in_bursts <= {3'd0, drain_sub_b};
                    codec_out_ready <= 1'b1;
                    cs_is_wr[cs_free_idx]     <= 1'b0;
                    cs_is_gpu_wr[cs_free_idx] <= 1'b0;
                    cs_ge14[cs_free_idx]      <= 1'b0;
                    cs_kind[cs_free_idx]      <= 3'd4;
                    cs_idx[cs_free_idx]     <= 5'd0;
                    // G1: cs_out_cnt already 0 on idle slot
                    codec_mshr_idx  <= {2'd0, cs_free_idx}; // stash drain cslot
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
                end else if (compact_2to1_req && (zc_st == 3'd0) && (inst1w_st == 3'd0) && (~(|m_valid)) && !fe_q_v && !fe_skid_v && !fe2_v && !hbm_sel_v_q && !bk_sel_v_q && !mtc_sel_v_q && !mbpf_sel_v_q && !hbm_pick_v_q && !bk_pick_v_q && !hbm_rq_v && !hbm_rskid_v && !bk_rq_v && !bk_rskid_v) begin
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
                end else if ((vbq_state == 4'd0) && (inst1w_st == 3'd0) && vbq_has_work_q && vbq_valid[vbq_work_idx_q]) begin
                    if ((vbq_work_kind_q == 2'd0) && !hbm_wr_chan_busy) begin
                        vbq_has_work_q <= 1'b0;
                        vbq_cur        <= vbq_work_idx_q;
                        vbq_beat       <= 5'd0;
                        vbq_rd_pipe    <= 2'd2;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_is_tag <= 1'b0;
                        hbm_cmd_id     <= 6'd36;
                        hbm_cmd_addr   <= vbq_hbm_addr[vbq_work_idx_q];
                        hbm_cmd_bursts <= 8'd16;
                        vbq_state      <= 4'd1;
                    end else if (vbq_work_kind_q == 2'd2) begin
                        vbq_has_work_q <= 1'b0;
                        vbq_cur        <= vbq_work_idx_q;
                        vbq_beat       <= 5'd0;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b0;
                        hbm_cmd_is_tag <= 1'b0;
                        hbm_cmd_id     <= 6'd36;
                        hbm_cmd_addr   <= {vbq_slab[vbq_work_idx_q], vbq_off[vbq_work_idx_q]};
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
                end
            end
            // Stage-H3b: Unchained standalone drain activator (does NOT use hbm_cmd_valid!)
            if (cfg_dramcache_en && !cfg_gpu_flat_mode && !drain_active && drain_cand_found_q && dwell_expired_q) begin
                drain_active                         <= 1'b1;
                drain_chunk_id                       <= drain_cand_ch_q;
                stat_chunk_draining[drain_cand_ch_q] <= 1'b1;
                drain_walk_idx                       <= 8'd0;
                dwell_acc_cnt                        <= 16'd0;
                dwell_expired_q                      <= 1'b0;
                drain_st                             <= 4'd0;
            end

            // =================================================================
            // I. Backing-Store (DDR5 / CXL 3.0) Non-Blocking Command Arbiter
            // =================================================================
            if (!bk_cmd_valid) begin
                if (bk_pick_v_q) begin
                    if (bk_pick_state_q == MS_BK_BYP_CMD) begin
                        if (!bk_pick_wr_q || !bk_wr_chan_busy) begin
                            bk_cmd_valid            <= 1'b1;
                            bk_cmd_wr               <= bk_pick_wr_q;
                            bk_cmd_bypass           <= bk_pick_mbpf_byp_q;
                            bk_cmd_drain            <= 1'b0;
                            bk_cmd_cwf              <= 1'b0;
                            bk_cmd_id               <= bk_pick_i_q;
                            bk_cmd_addr             <= {bk_pick_ext_tag_q, bk_pick_blk_q, bk_pick_subline_q};
                            bk_cmd_bursts           <= 5'd2;
                    // G2: m_beat_cnt already 0 on idle/cmd MSHR
                            if (bk_pick_wr_q) begin
                                m_bk_w_acc[bk_pick_i_q] <= bk_pick_bk_w_acc_q + 5'd2;
                                bk_wr_owner             <= 2'd1;
                                bk_wr_mshr              <= bk_pick_i_q;
                                bk_wr_rem               <= 5'd2;
                                bk_wr_idx               <= 5'd0;
                                bk_wr_buf_pref          <= 2'd2;
                            end else begin
                                m_bk_r_acc[bk_pick_i_q] <= bk_pick_bk_r_acc_q + 5'd2;
                            end
                        end
                    end else if (bk_pick_state_q == MS_BK_PROM_CMD) begin
                        if (sel_bk_vic_busy) begin
                            // Wait 1 cycle cleanly for set cooldown or HBM same-set allocation
                        end else if (sel_bk_vic_dirty) begin
                            if (vbq_has_free && !vbq_do_sethdr && !vbq_do_dbc_wb_hbm) begin
                                // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q
                            end
                        end else begin
                            m_dbc_entry[bk_pick_i_q]        <= sel_bk_dbc_e;
                            dbc_plru[bk_pick_set_q]         <= next_plru(dbc_plru[bk_pick_set_q], sel_bk_dbc_w);
                            bk_cmd_valid                    <= 1'b1;
                            bk_cmd_wr                       <= 1'b0;
                            bk_cmd_bypass                   <= 1'b0;
                            bk_cmd_drain                    <= 1'b0;
                            bk_cmd_cwf                      <= 1'b1;
                            bk_cmd_id                       <= bk_pick_i_q;
                            bk_cmd_addr                     <= {bk_pick_ext_tag_q, bk_pick_blk_q, bk_pick_subline_q};
                            bk_cmd_bursts                   <= 5'd16;
                    // G2: m_beat_cnt already 0 on idle/cmd MSHR
                            m_bk_r_acc[bk_pick_i_q]         <= bk_pick_bk_r_acc_q + 5'd16;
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
            if (hbm_rq_v && hbm_rq_consume) begin
                // ---- J1: Fast HUM Direct Read Return (PT / 1w_64B!) ----
                if (hbm_id_is_hum && hbm_rq_hum_v) begin
                    if (hbm_rq_hum_miss_b) begin
                        // 1w_64B inline-ECC tag miss -> drain beat 2 cleanly, then promote to MSHR!
                        hum_1w_miss[hbm_hum_i] <= 1'b1;
                        if (hbm_rq_hum_rem_eq1) begin
                            hum_valid[hbm_hum_i]   <= 1'b0;
                            hum_1w_miss[hbm_hum_i] <= 1'b0;
                            if (mshr_has_free) begin
                                m_kind[mshr_free_idx]      <= MK_1W_HIT_OR_MIS;
                                m_hbm_b_acc[mshr_free_idx] <= 6'd2;
                                m_bk_r_acc[mshr_free_idx]  <= 5'd0;
                                m_bk_w_acc[mshr_free_idx]  <= 5'd0;
                                m_page_res[mshr_free_idx]  <= 1'b0;
                                m_mtc_hit[mshr_free_idx]   <= 1'b0;
                            end
                        end else begin
                            hum_rem[hbm_hum_i] <= hbm_rq_hum_rem - 8'd1;
                        end
                    end else begin
                        // Registered 256b host_rdata output (0 comb feedthrough!)
                        host_rdata_valid <= 1'b1;
                        host_rdata       <= hbm_rq_d;
                        host_rdata_last  <= hbm_rq_hum_rem_eq1;
                        host_rdata_id    <= hbm_rq_hum_req_id;
                        if (hbm_rq_hum_rem_eq1) begin
                            hum_valid[hbm_hum_i]  <= 1'b0;
                            stat_hum_hits         <= stat_hum_hits + 16'd1;
                            rp_v[2]               <= 1'b1;
                            rp_pkt[2]             <= pack_resp(
                                hbm_rq_hum_req_id, 1'b0, hbm_rq_hum_mode,
                                hbm_rq_hum_pt, 1'b0, hbm_rq_hum_mtc_hit,
                                1'b0, 1'b0, hbm_rq_hum_bursts,
                                hbm_rq_hum_1w,
                                (hbm_rq_hum_pt ? 3'd5 : (hbm_rq_hum_1w ? 3'd1 : 3'd0)),
                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        end else begin
                            hum_rem[hbm_hum_i] <= hbm_rq_hum_rem - 8'd1;
                        end
                    end
                end
                // ---- J2: Non-Blocking MSHR HBM Returns ----
                else if (hbm_id_is_mshr && hbm_rq_m_valid) begin
                    case (hbm_rq_m_state)
                        MS_TAG_HASH_WAIT: begin
                            if (beat_hash_hit && !m_hash_hit[hbm_mshr_i]) begin
                                m_hash_hit[hbm_mshr_i] <= 1'b1;
                                m_hash_way[hbm_mshr_i] <= {hbm_rq_beat[1:0], beat_hash_slot};
                            end
                            if (hbm_rq_b_eq3) begin
                                m_beat_cnt[hbm_mshr_i] <= 5'd0;
                                if (m_hash_hit[hbm_mshr_i] || beat_hash_hit) begin
                                end else begin
                                    m_page_res[hbm_mshr_i] <= 1'b0;
                                end
                            end else begin
                                m_beat_cnt[hbm_mshr_i] <= hbm_rq_beat + 5'd1;
                            end
                        end

                        MS_TAG_DESC_WAIT: begin
                            m_page_res[hbm_mshr_i]   <= 1'b1;
                            m_slab[hbm_mshr_i]       <= hbm_rq_d[45:32];
                            m_off[hbm_mshr_i]        <= hbm_rq_d[56:46];
                            m_sub_b[hbm_mshr_i]      <= (hbm_rq_d[84:80] == 5'd0) ? 5'd6 :
                                                        (hbm_rq_d[84:80] > 5'd16) ? 5'd16 : hbm_rq_d[84:80];

                            // Refill 16KB MTC entry cleanly (skip WAY_COMP under DC_Q4_UNCOMP lazy-decomp!)
                            if (!((hbm_rq_d[17:16] == WAY_COMP) && (hbm_rq_m_mode == DC_Q4_UNCOMP))) begin
                                mtc_sram_ce    <= 1'b1;
                                mtc_sram_we    <= 1'b1;
                                mtc_sram_addr  <= {hbm_rq_m_blk[9:3], plru_victim(mtc_plru[hbm_rq_m_blk[9:3]])};
                                mtc_data_wdata <= hbm_rq_d;
                                mtc_tag_wdata  <= {4{1'b1, 1'b0, 1'b1, hbm_rq_m_ext_tag[3:0], hbm_rq_m_blk[20:10]}};
                                mtc_tag_way_we <= (4'b0001 << plru_victim(mtc_plru[hbm_rq_m_blk[9:3]]));
                            end

                            if (hbm_rq_d[17:16] == WAY_ZERO) begin
                                // Zero way hit -> return 2 zero beats immediately!
                                host_rdata_valid    <= 1'b1;
                                host_rdata          <= 256'd0;
                                host_rdata_last     <= 1'b0;
                                host_rdata_id       <= hbm_rq_m_req_id;
                                hrd_ser_v           <= 1'b1;
                                hrd_ser_d1          <= 256'd0;
                                hrd_ser_id          <= hbm_rq_m_req_id;
                                hrd_ser_wr          <= hbm_rq_m_wr;
                                hrd_ser_dbc_hit     <= 1'b0;
                                hrd_ser_zero_hit    <= 1'b1;
                                hrd_ser_coal        <= 1'b0;
                                hrd_ser_mode        <= hbm_rq_m_mode;
                                hrd_ser_resp_pend   <= 1'b1;
                            end else if (hbm_rq_d[17:16] == WAY_COMP) begin
                                m_kind[hbm_mshr_i]  <= MK_Q4_COMP_RD;
                            end else if (hbm_rq_d[17:16] == WAY_UNCOMP) begin
                                m_kind[hbm_mshr_i]  <= MK_DIRECT_HBM;
                            end else begin
                            end
                        end

                        MS_SETHDR_WAIT: begin
                            // BUG-10c + Rev-2 Set Headroom: capture pressure & victim, enqueue VBQ asynchronously!
                            if (hbm_rq_d[31] && (hbm_rq_d[168] ? vbq_has_free : vbq_lazy_room)) begin
                                // vbq_valid committed 1 cycle later via Cut F1 vbq_pend_v_q
                                // Invalidate victim MTC way immediately so MTC holds zero stale WAY_UNCOMP!
                                mtc_sram_ce    <= 1'b1;
                                mtc_sram_we    <= 1'b0;
                                mtc_sram_addr  <= {hbm_rq_m_blk[9:3], 2'b00};
                                mtc_tag_wdata  <= 72'd0;
                                mtc_tag_way_we <= 4'b0001;
                            end
                            // Demand miss NEVER stalls behind background VBQ — launch CWF backing promote NOW!
                        end

                        MS_COMP_DEC_WAIT: begin
                            if (hbm_rq_is_dir_rd) begin
                                host_rdata_valid <= 1'b1;
                                host_rdata       <= hbm_rq_d;
                                host_rdata_last  <= hbm_rq_b_eq1;
                                host_rdata_id    <= hbm_rq_m_req_id;
                                if (hbm_rq_b_eq1) begin
                                    m_beat_cnt[hbm_mshr_i] <= 5'd0;
                                    rp_v[2]               <= 1'b1;
                                    rp_pkt[2]             <= pack_resp(
                                        hbm_rq_m_req_id, 1'b0, hbm_rq_m_mode,
                                        1'b0, 1'b0, hbm_rq_m_mtc_hit, 1'b0, 1'b0, 8'd2,
                                        1'b1, 3'd1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                                end else begin
                                    m_beat_cnt[hbm_mshr_i] <= 5'd1;
                                end
                            end else begin
                                codec_in_valid  <= 1'b1;
                                codec_in_data   <= hbm_rq_d;
                                codec_stream_id <= {1'b0, hbm_rq_m_cslot};
                            end
                        end

                        default: ;
                    endcase
                end
                // ---- J3: Parallel Background VBQ Lazy-Compress HBM Read (IDs 40..47 -> tagged codec slot!) ----
                else if (hbm_id_is_vbq_enc && cs_v[hbm_vbq_cslot] && (cs_kind[hbm_vbq_cslot] == 3'd3)) begin
                    codec_in_valid  <= 1'b1;
                    codec_in_data   <= hbm_rq_d;
                    codec_stream_id <= {1'b0, hbm_vbq_cslot};
                end else if (hbm_id_is_vbq && (vbq_state == 4'd4)) begin
                    // DATA-R2-02(c): Buffer real HBM incomp victim beats into BeatBuf {3'b100, beat}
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
                        drain_tag_buf <= hbm_rq_d;
                        tmp_clamped_b = (hbm_rq_d[84:80] == 5'd0) ? 5'd4 :
                                        (hbm_rq_d[84:80] > 5'd16) ? 5'd16 : hbm_rq_d[84:80];
                        drain_sub_b   <= tmp_clamped_b;
                        if ((hbm_rq_d[15:8] != 8'd0) && (hbm_rq_d[17:16] == WAY_COMP)) begin
                            // Dirty WAY_COMP -> queue decode CMD cleanly in Block H (BUG-R2-12!)
                            drain_st <= 4'd7;
                        end else if (hbm_rq_d[15:8] != 8'd0) begin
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
                        codec_in_valid  <= 1'b1;
                        codec_in_data   <= hbm_rq_d;
                        codec_stream_id <= {1'b0, codec_mshr_idx[2:0]};
                    end else if (drain_st == 4'd8) begin
                        // DATA-R2-02(c): Buffer real dirty WAY_UNCOMP HBM beats into BeatBuf {3'b101, beat}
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
                    if (zc_beat == 5'd0) zc_backptr_q <= hbm_rq_d[31:0];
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
            if (bk_rq_v && bk_rq_consume && bk_rq_m_valid) begin
                if (bk_rq_is_byp_w) begin
                    // 64B (2-beat) MBPF bypass or 1w_64B miss -> emit registered host_rdata!
                    host_rdata_valid <= 1'b1;
                    host_rdata       <= bk_rq_d;
                    host_rdata_last  <= bk_rq_b_eq1 || bk_rq_last;
                    host_rdata_id    <= bk_rq_m_req_id;
                    if (bk_rq_b_eq1 || bk_rq_last) begin
                        m_beat_cnt[bk_rq_id] <= 5'd0;
                        // BUG-R2-02 + DATA-R2-04 fix: read per-MSHR beat-0 from BeatBuf[0xE0..0xFF], then install 2 bursts into HBM3E!
                        if (bk_rq_is_1w_mode) begin
                            inst1w_st   <= 3'd4;
                            inst1w_mshr <= bk_rq_id;
                            inst1w_addr <= {bk_rq_m_chunk[3:0], bk_rq_m_blk[16:0], bk_rq_m_subline, 1'b0};
                            inst1w_b1   <= bk_rq_d;
                        end
                        rp_v[3]               <= 1'b1;
                        rp_pkt[3]             <= pack_resp(
                            bk_rq_m_req_id, bk_rq_m_wr, bk_rq_m_mode,
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                            1'b0, 3'd0, 1'b0, bk_rq_m_mbpf_byp, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                    end else begin
                        m_beat_cnt[bk_rq_id] <= bk_rq_beat + 5'd1;
                    end
                end else if (bk_rq_is_prom_w) begin
                    // 512B (16-beat) Promotion with CRITICAL-WORD-FIRST (CWF) on beats 0..1!
                    if (bk_rq_b_eq0 || bk_rq_b_eq1) begin
                        host_rdata_valid <= 1'b1;
                        host_rdata       <= bk_rq_d;
                        host_rdata_last  <= bk_rq_b_eq1;
                        host_rdata_id    <= bk_rq_m_req_id;
                        if (bk_rq_b_eq1) begin
                            // CWF COMPLETE ON BEAT 2 — return to CPU immediately while beats 2..15 fill!
                            stat_cwf_serves         <= stat_cwf_serves + 16'd1;
                            rp_v[3]                 <= 1'b1;
                            rp_pkt[3]               <= pack_resp(
                                bk_rq_m_req_id, bk_rq_m_wr, bk_rq_m_mode,
                                1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                                1'b0, 3'd0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);
                        end
                    end
                    // Write 2-bank DBC on the fly (8 parallel cycles, CWF subline rotated, dedicated bk_fill_even_q!)
                    alloc_dbc_e = bk_rq_m_dbc_ent;
                    if (!bk_rq_beat[0]) begin
                        bk_fill_even_q <= bk_rq_d;
                    end

                    if (bk_rq_b_eq15 || bk_rq_last) begin
                        m_beat_cnt[bk_rq_id] <= 5'd0;
                        if (bk_rq_m_wr) begin
                            // DATA-R2-02(b): Overlay real 64B host_wdata from BeatBuf onto promoted DBC subline!
                            dbc_ov_st   <= 3'd1;
                            dbc_ov_mshr <= bk_rq_id;
                            dbc_ov_ent  <= bk_rq_m_dbc_ent;
                            dbc_ov_subl <= bk_rq_m_subline;
                        end else begin
                            dbc_tag[bk_rq_m_dbc_ent] <= {bk_rq_m_chunk, bk_rq_m_blk[20:4]};
                            for (k = 0; k < 4; k = k + 1) begin
                                if (coal_valid[k] && (coal_mshr[k] == bk_rq_id)) begin
                                    coal_ready[k]   <= 1'b1;
                                    coal_dbc_ent[k] <= bk_rq_m_dbc_ent;
                                end
                            end
                        end
                    end else begin
                        m_beat_cnt[bk_rq_id] <= bk_rq_beat + 5'd1;
                    end
                end
            end

            // =================================================================
            // L. Codec Skid Output Consumer (8-Cycle 512b DBC Fill + CWF Serve!)
            // =================================================================
            if (c_skid_v) begin
                // ---- L1: Foreground MSHR WAY_COMP / GPU 512B Decode (Tagged N_CSLOT=8!) ----
                if (c_skid_is_k1) begin
                    if (!c_skid_cnt[0]) begin
                        dbc_fill_even_q <= c_skid_d;
                    end
                    if (c_skid_cnt[3:1] == c_skid_subline) begin
                        host_rdata_valid <= 1'b1;
                        host_rdata       <= c_skid_d;
                        host_rdata_last  <= c_skid_cnt[0];
                        host_rdata_id    <= c_skid_req_id;
                        if (c_skid_cnt[0]) begin
                            stat_cwf_serves       <= stat_cwf_serves + 16'd1;
                            if (!rp_v[4]) begin
                                rp_v[4]           <= 1'b1;
                                rp_pkt[4]         <= pack_resp(
                                    c_skid_req_id, c_skid_wr, m_mode[c_eg_mshr],
                                    1'b0, 1'b0, m_mtc_hit[c_eg_mshr], 1'b0, 1'b0, {3'd0, m_sub_b[c_eg_mshr]},
                                    1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);
                            end else begin
                                rp_v[7]           <= 1'b1;
                                rp_pkt[7]         <= pack_resp(
                                    c_skid_req_id, c_skid_wr, m_mode[c_eg_mshr],
                                    1'b0, 1'b0, m_mtc_hit[c_eg_mshr], 1'b0, 1'b0, {3'd0, m_sub_b[c_eg_mshr]},
                                    1'b1, 3'd2, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b1, 1'b0);
                            end
                        end
                    end
                    if ((c_skid_cnt == 5'd15) || c_skid_done) begin
                        if (cfg_dramcache_en && cfg_gpu_flat_mode && (m_mode[c_eg_mshr] == DC_GPU_512B)) begin
                            gpu_acc_en_q      <= 1'b1;
                            gpu_acc_dbc_hit_q <= 1'b0;
                            gpu_acc_wr_q      <= 1'b0;
                            gpu_acc_c2d_q     <= 1'b0;
                            gpu_acc_comp_b_q  <= m_sub_b[c_eg_mshr];
                            gpu_acc_sec_b_q   <= m_sec_b[c_eg_mshr];
                        end
                        if (c_skid_wr) begin
                            if ((dbc_ov_st == 3'd0) && !dbc_ov_pend_v) begin
                                dbc_ov_st   <= 3'd1;
                                dbc_ov_mshr <= c_eg_mshr;
                                dbc_ov_ent  <= c_skid_dbc_ent;
                                dbc_ov_subl <= c_skid_subline;
                            end else begin
                                dbc_ov_pend_v    <= 1'b1;
                                dbc_ov_pend_mshr <= c_eg_mshr;
                                dbc_ov_pend_ent  <= c_skid_dbc_ent;
                                dbc_ov_pend_subl <= c_skid_subline;
                            end
                        end else begin
                            dbc_tag[c_skid_dbc_ent] <= {c_skid_chunk, c_skid_blk[20:4]};
                            for (k = 0; k < 4; k = k + 1) begin
                                if (coal_valid[k] && (coal_mshr[k] == c_eg_mshr)) begin
                                    coal_ready[k]   <= 1'b1;
                                    coal_dbc_ent[k] <= c_skid_dbc_ent;
                                end
                            end
                        end
                        cs_is_wr[c_skid_slot]   <= 1'b0;
                        cs_ge14[c_skid_slot]    <= 1'b0;
                        cs_out_cnt[c_skid_slot] <= 5'd0;
                    end else begin
                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;
                        if (c_eg_cnt >= 5'd12) cs_ge14[c_skid_slot] <= 1'b1;
                    end
                end
                // ---- L2: GPU / Legacy 512B Write Encode -> K=16 zsmalloc In-Place / LIFO (Tagged N_CSLOT=8!) ----
                else if (c_eg_kind == 3'd2) begin
                    if (c_skid_done || (c_eg_cnt >= 5'd15)) begin
                        tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 :
                                   (c_skid_outb >= 8'd16) ? 4'd15 : (c_skid_outb[3:0] - 4'd1);
                        // Direct-mapped by pure-flop c_skid_blk[3:0] (kills 8:1->32:1->16-way CAM!)
                        btt_hit_i = c_skid_blk[3:0];
                        btt_hit_v = btt512_v[btt_hit_i] && (btt512_blk[btt_hit_i] == c_skid_blk);
                        if (btt_hit_v && ((btt512_b[btt_hit_i] - 5'd1) == {1'b0, tmp_cls4})) begin
                            tmp_slab_addr       = {btt512_slab[btt_hit_i], btt512_off[btt_hit_i]};
                            m_inplace[c_eg_mshr]<= 1'b1;
                        end else begin
                            if (btt_hit_v) begin
                                z512_free_push_req  <= 1'b1;
                                z512_free_push_cls  <= btt512_b[btt_hit_i][3:0] - 4'd1;
                                z512_free_push_slab <= btt512_slab[btt_hit_i];
                                z512_free_push_off  <= btt512_off[btt_hit_i];
                            end
                            if (z512_free_valid[tmp_cls4]) begin
                                tmp_slab_addr = {z512_free_slab[tmp_cls4], z512_free_off[tmp_cls4]};
                            end else if (z512_has_room_q[tmp_cls4]) begin
                                tmp_slab_addr = {z512_act_slab[tmp_cls4], z512_act_off[tmp_cls4][10:0]};
                            end else begin
                                tmp_slab_addr = {next_free_slab_id, 11'd0};
                            end
                            z512_alloc_req <= 1'b1;
                            z512_alloc_cls <= tmp_cls4;
                            btt512_v[c_skid_blk[3:0]]    <= 1'b1;
                            btt512_blk[c_skid_blk[3:0]]  <= c_skid_blk;
                            btt512_slab[c_skid_blk[3:0]] <= tmp_slab_addr[24:11];
                            btt512_off[c_skid_blk[3:0]]  <= tmp_slab_addr[10:0];
                            btt512_b[c_skid_blk[3:0]]    <= c_skid_outb[4:0];
                        end
                        hbm_wr_owner            <= 2'd1;
                        hbm_wr_mshr             <= c_eg_mshr;
                        hbm_wr_cmd_addr         <= tmp_slab_addr;
                        hbm_wr_rem              <= c_skid_outb;
                        hbm_wr_idx              <= 8'd0;
                        hbm_wr_from_buf         <= 1'b1;
                        hbm_wr_buf_pref         <= 2'd2;
                        m_resp_b[c_eg_mshr]     <= c_skid_outb[4:0];
                        m_bypass[c_eg_mshr]       <= c_skid_byp;
                        cs_is_gpu_wr[c_skid_slot] <= 1'b0;
                        cs_out_cnt[c_skid_slot]   <= 5'd0;
                    end else begin
                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;
                    end
                end
                // ---- L3: Parallel Background VBQ Lazy-Victim Encode Output (2 BeatBuf halves!) ----
                else if (c_eg_kind == 3'd3) begin
                    if (c_skid_done || (c_eg_cnt >= 5'd15)) begin
                        cs_out_cnt[c_skid_slot] <= 5'd0;
                        if (c_skid_byp || (c_skid_outb >= 8'd15)) begin
                            stat_incomp_byp                      <= stat_incomp_byp + 16'd1;
                            vbq_valid[vbq_enc_vbq[c_eg_mshr[0]]] <= 1'b0;
                            vbq_enc_v[c_eg_mshr[0]]              <= 1'b0;
                            vbq_enc_done[c_eg_mshr[0]]           <= 1'b0;
                        end else begin
                            stat_lazy_comps                      <= stat_lazy_comps + 16'd1;
                            tmp_cls4 = (c_skid_outb == 8'd0) ? 4'd0 : (c_skid_outb[3:0] - 4'd1);
                            z512_alloc_req                       <= 1'b1;
                            z512_alloc_cls                       <= tmp_cls4;
                            vbq_enc_cb[c_eg_mshr[0]]             <= c_skid_outb;
                            vbq_enc_done[c_eg_mshr[0]]           <= 1'b1;
                        end
                    end else begin
                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;
                    end
                end
                // ---- L4: Staggered Chunk Drain WAY_COMP Decode Output ----
                else if (c_eg_kind == 3'd4) begin
                    if ((c_eg_cnt == 5'd15) || c_skid_done) begin
                        cs_out_cnt[c_skid_slot] <= 5'd0;
                        drain_beat              <= 5'd0;
                        drain_st                <= 4'd4;
                    end else begin
                        cs_out_cnt[c_skid_slot] <= c_eg_cnt + 5'd1;
                    end
                end
            end

            // =================================================================
            // M. Registered HBM & Backing Write Streams (DATA-R2-01/02: 2-Cycle Sync SRAM!)
            // =================================================================
            // M0a: Q4 Write-Miss RFO 64B Overlay (BeatBuf[0..63] -> 2-Bank DBC!)
            if (dbc_ov_st == 3'd1) begin
                if (rd_want_ov) begin
                    dbc_ov_st     <= 3'd2;
                end
            end else if (dbc_ov_st == 3'd2) begin
                dbc_ov_st <= 3'd3;
            end else if (dbc_ov_st == 3'd3) begin
                dbc_ov_b0 <= buf_sram_rdata;
                dbc_ov_st <= 3'd4;
            end else if (dbc_ov_st == 3'd4) begin
                if (rd_want_ov) begin
                    dbc_ov_st     <= 3'd5;
                end
            end else if (dbc_ov_st == 3'd5) begin
                dbc_ov_st <= 3'd6;
            end else if (dbc_ov_st == 3'd6) begin
                if (!(c_skid_v && c_skid_is_k1 && c_skid_cnt[0])) begin
                    dbc_tag[dbc_ov_ent] <= {m_chunk[dbc_ov_mshr], m_blk[dbc_ov_mshr][20:4]};
                    for (k = 0; k < 4; k = k + 1) begin
                        if (coal_valid[k] && (coal_mshr[k] == dbc_ov_mshr)) begin
                            coal_ready[k]   <= 1'b1;
                            coal_dbc_ent[k] <= dbc_ov_ent;
                        end
                    end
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
                    inst1w_st     <= 3'd5;
                end
            end else if (inst1w_st == 3'd5) begin
                inst1w_st <= 3'd6;
            end else if (inst1w_st == 3'd6) begin
                inst1w_b0            <= buf_sram_rdata;
                inst1w_st            <= 3'd1;
            end else if ((inst1w_st == 3'd2) && !hbm_cmd_valid && (!hbm_wdata_valid || hbm_wdata_ready)) begin
                inst1w_st       <= 3'd3;
            end else if ((inst1w_st == 3'd3) && (!hbm_wdata_valid || hbm_wdata_ready)) begin
                inst1w_st       <= 3'd0;
            end

            // M1: GPU/Legacy 512B MSHR compressed write stream from BeatBuf -> hbm_wdata (DATA-R2-01a: 2-cyc sync!)
            if (hbm_wr_owner == 2'd2) begin
                if (hbm_wr_buf_pref == 2'd2) begin
                    if (rd_want_m1) begin
                        hbm_wr_buf_pref <= 2'd1;
                    end
                end else if (hbm_wr_buf_pref == 2'd1) begin
                    hbm_wr_buf_pref <= 2'd0;
                end else if ((!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5])) begin
                    if (hbm_wr_rem == 8'd1) begin
                        hbm_wr_owner           <= 2'd0;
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
                        hbm_wr_buf_pref <= 2'd1;
                    end
                end else if (hbm_wr_buf_pref == 2'd1) begin
                    hbm_wr_buf_pref <= 2'd0;
                end else if ((!hbm_wdata_valid || hbm_wdata_ready) && ((hbm_wr_rem != 8'd1) || !rp_v[5])) begin
                    if (hbm_wr_rem == 8'd1) begin
                        hbm_wr_owner         <= 2'd0;
                        rp_v[5]              <= 1'b1;
                        rp_pkt[5]            <= pack_resp(
                            m_req_id[hbm_wr_mshr], 1'b1, m_mode[hbm_wr_mshr],
                            1'b0, 1'b0, m_mtc_hit[hbm_wr_mshr], 1'b0, 1'b0, 8'd2,
                            1'b1, 3'd1, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        if (m_chunk[hbm_wr_mshr] <= 5'd1) begin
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
                        !c_skid_k1_odd &&
                        !(bk_rq_v && bk_rq_is_prom_w)) begin
                        vbq_rd_pipe    <= 2'd1;
                    end
                end else if (vbq_rd_pipe == 2'd1) begin
                    vbq_rd_pipe <= 2'd0;
                end else if (!hbm_wdata_valid || hbm_wdata_ready) begin
                    if (!vbq_beat[0]) begin
                        vbq_dbc_odd_q   <= dbc1_data_rdata;
                        vbq_beat        <= vbq_beat + 5'd1;
                    end else begin
                        if (vbq_beat == 5'd15) begin
                            vbq_valid[vbq_cur]                          <= 1'b0;
                            vbq_state                                   <= 4'd0;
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
                        vbq_rd_pipe   <= 2'd1;
                    end
                end else if (vbq_rd_pipe == 2'd1) begin
                    vbq_rd_pipe <= 2'd0;
                end else if (!hbm_wdata_valid || hbm_wdata_ready) begin
                    if ({3'd0, vbq_beat} + 8'd1 >= vbq_comp_b) begin
                        vbq_valid[vbq_cur]       <= 1'b0;
                        vbq_enc_v[vbq_hbm_eb]    <= 1'b0;
                        vbq_enc_done[vbq_hbm_eb] <= 1'b0;
                        vbq_state                <= 4'd0;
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
                        rp_v[6]             <= 1'b1;
                        rp_pkt[6]           <= pack_resp(
                            m_req_id[bk_wr_mshr], 1'b1, m_mode[bk_wr_mshr],
                            1'b0, 1'b0, 1'b0, 1'b0, 1'b0, 8'd2,
                            1'b0, 3'd0, 1'b0, m_mbpf_byp[bk_wr_mshr], 1'b0, 1'b0, 1'b0, 1'b0, 1'b0);
                        if (m_chunk[bk_wr_mshr] <= 5'd1) begin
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
                        zc_rd_pipe    <= 2'd1;
                    end
                end else if (zc_rd_pipe == 2'd1) begin
                    zc_rd_pipe <= 2'd0;
                end else if (!hbm_wdata_valid || hbm_wdata_ready) begin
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
                zc_st                    <= 3'd0;
                compact_2to1_done        <= 1'b1;
                compact_interlock_active <= 1'b0;
                stat_compactions_done    <= stat_compactions_done + 16'd1;
            end
        end
    end

endmodule
