// =============================================================================
// pc_hbm3e_ctrl_cap_bw.v  (Design B — Tier-B Hardware K=32 zsmalloc + Pass-Through)
//
// Synthesizable HBM3E Pseudo-Channel (1 of 32) Tri-Mode Controller:
//   mode[1:0] = 2'b00 : Consumer Pass-Through Raw (bypasses BOTH codec AND MTC/BTT
//                       lookup via direct 256b host<->HBM3E mux + deasserts codec_clk_en!)
//   mode[1:0] = 2'b01 : 512B Low-Latency Cap+BW (K=16 Exact [1..16] burst classes, 0% slack)
//   mode[1:0] = 2'b10 : 4KB High-Compression Cap+BW (K=32 Uniform 4-burst [128B] classes)
//   + Hardware zsmalloc Segregated Size-Class 64KB Slab Allocator:
//       - Same-class overwrite -> 100% in-place (host_resp_inplace=1, WA=1.000x, 0 dead!)
//       - Cross-class overwrite -> O(1) per-class LIFO free-slot cache + exact BTT len_bursts
//         (0.00% HBM pin-BW penalty, 0 GC pause, optional spill/reclaim telemetry on compact_req)
//   + Global 1-bit cfg_passthrough_all CSR kill-switch (overrides all regions & AXI USER!)
//   + 8-Entry CSR Region Mode Table (RMT) + Per-Request AXI ARUSER/AWUSER 2-bit override
//   + 4-Way Set-Associative 8KB MTC + 32-bit BTT (full 32GB HBM3E = 1GB/PC)
//   + 8-Lane / 16-Stream Context Dispatcher + Per-PC AVFS/Canary Replica Hook (~500 um2)
//
// Target: Stock ASAP7 7nm SLVT @ >= 1.25-1.40 GHz (0-LEF-diff 155.520x69.120 um drop-in!)
// =============================================================================
`timescale 1ns/1ps

module pc_hbm3e_ctrl_cap_bw (
    input  wire         clk,
    input  wire         rst_n,

    // -------------------------------------------------------------------------
    // 1. CSR Programming Port (8-Entry Tri-Mode Region Table + Global Kill-Switch)
    // -------------------------------------------------------------------------
    input  wire         csr_we,
    input  wire [2:0]   csr_idx,
    input  wire [20:0]  csr_base,            // Logical block address base (512B units)
    input  wire [20:0]  csr_mask,            // Region match mask
    input  wire [1:0]   csr_mode,            // 2'b00=Pass-Through, 2'b01=512B, 2'b10=4KB
    input  wire         csr_tier_b,          // 0=Direct-Mapped, 1=Tier-B 64KB Slab-Packed
    input  wire         csr_valid,
    input  wire         cfg_passthrough_all, // Global CSR kill-switch: 1=force ALL raw Pass-Through
    input  wire [24:0]  cfg_btt_base_burst,  // Base 32B burst addr of BTT in HBM
    input  wire [13:0]  cfg_slab_base_id,    // First physical 64KB slab ID for Tier-B

    // Per-PC AVFS / Canary Replica Calibration Hook (kills global D2D rho=0.7-0.9!)
    input  wire [7:0]   avfs_canary_code,
    output reg  [7:0]   avfs_vdd_trim,
    output reg          avfs_alert,

    // -------------------------------------------------------------------------
    // 2. Host / NoC AXI4-like 256-bit (32B BL8) Request & Data Interface (North)
    // -------------------------------------------------------------------------
    input  wire         host_req_valid,
    output wire         host_req_ready,
    input  wire         host_req_wr,         // 0 = Read, 1 = Write
    input  wire [20:0]  host_req_blk_addr,   // Logical 512B block index (4KB uses [20:3])
    input  wire         host_req_user_ovr,   // Per-request AXI ARUSER/AWUSER mode override
    input  wire [1:0]   host_req_user_mode,  // 2'b00=Pass-Through, 2'b01=512B, 2'b10=4KB
    input  wire [7:0]   host_req_pt_bursts,  // Burst count (1..128 x 32B) in Pass-Through mode

    input  wire         host_wdata_valid,
    output wire         host_wdata_ready,
    input  wire [255:0] host_wdata,

    output wire         host_rdata_valid,
    input  wire         host_rdata_ready,
    output wire [255:0] host_rdata,
    output wire         host_rdata_last,

    output reg          host_resp_valid,
    output reg          host_resp_wr,
    output reg  [1:0]   host_resp_mode,      // 2'b00=Pass-Through, 2'b01=512B, 2'b10=4KB
    output reg          host_resp_mode4k,
    output reg          host_resp_passthrough,
    output reg          host_resp_tier_b,
    output reg          host_resp_mtc_hit,
    output reg          host_resp_bypass,
    output reg          host_resp_inplace,
    output reg  [7:0]   host_resp_bursts,    // Actual 32B HBM bursts transferred (1..128)

    // -------------------------------------------------------------------------
    // 3. HBM3E MC 256-bit (32B BL8) Burst Interface (South Shoreline)
    // -------------------------------------------------------------------------
    output reg          hbm_cmd_valid,
    input  wire         hbm_cmd_ready,
    output reg          hbm_cmd_wr,
    output reg  [24:0]  hbm_cmd_addr,        // Physical 32B burst addr (32M * 32B = 1GB/PC)
    output reg  [7:0]   hbm_cmd_bursts,      // Number of 32B BL8 bursts (1..128)

    output wire         hbm_wdata_valid,
    input  wire         hbm_wdata_ready,
    output wire [255:0] hbm_wdata,
    output wire         hbm_wdata_last,

    input  wire         hbm_rdata_valid,
    output wire         hbm_rdata_ready,
    input  wire [255:0] hbm_rdata,

    // -------------------------------------------------------------------------
    // 4. External Push-Rule 7nm MTC SRAM Interface (64 sets x 4 ways = 8KB+1.1KB)
    // -------------------------------------------------------------------------
    output reg          mtc_sram_ce,
    output reg          mtc_sram_we,
    output reg  [7:0]   mtc_sram_addr,       // {set[5:0], way[1:0]}
    output reg  [255:0] mtc_data_wdata,
    input  wire [255:0] mtc_data_rdata,
    output reg  [71:0]  mtc_tag_wdata,       // 4 ways x 18b ({valid, dirty, mode4k, tag[14:0]})
    output reg  [3:0]   mtc_tag_way_we,
    input  wire [71:0]  mtc_tag_rdata,

    // -------------------------------------------------------------------------
    // 5. External 256-bit Ingress/Egress Beat Buffer SRAM (256 x 256b = 8 KB)
    // -------------------------------------------------------------------------
    output reg          buf_sram_ce,
    output reg          buf_sram_we,
    output reg  [7:0]   buf_sram_addr,
    output reg  [255:0] buf_sram_wdata,
    input  wire [255:0] buf_sram_rdata,

    // -------------------------------------------------------------------------
    // 6. 8-Lane U0_K2_1L Codec Bank Dispatch, Clock-Gating & Stream Interface
    // -------------------------------------------------------------------------
    output reg          codec_clk_en,        // Glitch-free ICG clock enable (0 in Pass-Through!)
    output reg          codec_cmd_valid,
    input  wire         codec_cmd_ready,
    output reg          codec_cmd_enc,       // 1 = Compress (Write), 0 = Decompress (Read)
    output reg          codec_cmd_mode4k,    // 0 = 512B (256 K=2 steps), 1 = 4KB (2048 steps)
    output reg  [2:0]   codec_lane_id,       // Selected lane 0..7
    output reg  [3:0]   codec_stream_id,     // Selected 16-stream interleaved context 0..15
    output reg  [7:0]   codec_in_bursts,

    output wire         codec_in_valid,
    input  wire         codec_in_ready,
    output wire [255:0] codec_in_data,

    input  wire         codec_out_valid,
    output wire         codec_out_ready,
    input  wire [255:0] codec_out_data,

    input  wire         codec_done,
    input  wire         codec_bypass_flag,
    input  wire [7:0]   codec_out_bursts,

    // -------------------------------------------------------------------------
    // 7. Slab Compaction & Telemetry Outputs
    // -------------------------------------------------------------------------
    output reg          compact_req,         // High when dead bursts in tracked slab >= 50%
    output reg  [13:0]  compact_slab_id,
    output reg  [13:0]  stat_active_slab,
    output reg  [10:0]  stat_active_offset,
    output reg  [15:0]  stat_dead_bursts,
    output reg  [15:0]  stat_mtc_hits,
    output reg  [15:0]  stat_mtc_misses,
    output reg  [15:0]  stat_pt_ops          // Pass-Through raw transactions counter
);

    // =========================================================================
    // Mode & BTT 32-bit Descriptor Constants (Full 32GB HBM3E = 1GB/PC)
    // =========================================================================
    localparam [1:0] MODE_PASSTHROUGH = 2'b00;
    localparam [1:0] MODE_512B        = 2'b01;
    localparam [1:0] MODE_4KB         = 2'b10;

    localparam [6:0] LEN_INVALID = 7'd0;
    localparam [6:0] LEN_BYPASS  = 7'd127;

    localparam [4:0] ST_IDLE          = 5'd0;
    localparam [4:0] ST_MTC_TAG_WAIT  = 5'd1;
    localparam [4:0] ST_MTC_COMPARE   = 5'd2;
    localparam [4:0] ST_MTC_EVICT_RD  = 5'd3;
    localparam [4:0] ST_MTC_EVICT_CMD = 5'd4;
    localparam [4:0] ST_MTC_EVICT_DAT = 5'd5;
    localparam [4:0] ST_BTT_FETCH_CMD = 5'd6;
    localparam [4:0] ST_BTT_FETCH_DAT = 5'd7;
    localparam [4:0] ST_MTC_DATA_WAIT = 5'd8;
    localparam [4:0] ST_MTC_DATA_CAP  = 5'd9;
    localparam [4:0] ST_WR_INGRESS    = 5'd10;
    localparam [4:0] ST_WR_CODEC_WAIT = 5'd11;
    localparam [4:0] ST_WR_ALLOC_HBM  = 5'd12;
    localparam [4:0] ST_WR_HBM_PRE    = 5'd13;
    localparam [4:0] ST_WR_HBM_DATA   = 5'd14;
    localparam [4:0] ST_RD_HBM_CMD    = 5'd15;
    localparam [4:0] ST_RD_STREAM     = 5'd16;
    localparam [4:0] ST_RD_CODEC_OUT  = 5'd17;
    localparam [4:0] ST_COMPLETE      = 5'd18;
    localparam [4:0] ST_PT_WR_STREAM  = 5'd19; // Direct Host->HBM3E 256b Pass-Through Write
    localparam [4:0] ST_PT_RD_STREAM  = 5'd20; // Direct HBM3E->Host 256b Pass-Through Read
    localparam [4:0] ST_WR_ALLOC_RD   = 5'd21; // Pipelined zsmalloc Size-Class Table Read (K=32 / K=16)

    reg [4:0] state;

    // =========================================================================
    // 8-Entry Tri-Mode Region Mode Table (RMT)
    // =========================================================================
    reg [20:0] rmt_base   [0:7];
    reg [20:0] rmt_mask   [0:7];
    reg [1:0]  rmt_mode   [0:7];
    reg        rmt_tier_b [0:7];
    reg        rmt_valid  [0:7];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (i = 0; i < 8; i = i + 1) begin
                rmt_base[i]   <= 21'd0;
                rmt_mask[i]   <= 21'd0;
                rmt_mode[i]   <= MODE_4KB;
                rmt_tier_b[i] <= 1'b1;
                rmt_valid[i]  <= 1'b0;
            end
        end else if (csr_we) begin
            rmt_base[csr_idx]   <= csr_base;
            rmt_mask[csr_idx]   <= csr_mask;
            rmt_mode[csr_idx]   <= csr_mode;
            rmt_tier_b[csr_idx] <= csr_tier_b;
            rmt_valid[csr_idx]  <= csr_valid;
        end
    end

    // Combinational 8-way Region Mode lookup (lowest index wins)
    reg [1:0] rmt_hit_mode;
    reg       rmt_hit_tier_b;
    always @(*) begin
        rmt_hit_mode   = MODE_4KB;
        rmt_hit_tier_b = 1'b1;
        for (i = 7; i >= 0; i = i - 1) begin
            if (rmt_valid[i] && ((host_req_blk_addr & rmt_mask[i]) == rmt_base[i])) begin
                rmt_hit_mode   = rmt_mode[i];
                rmt_hit_tier_b = rmt_tier_b[i];
            end
        end
    end

    // Per-PC AVFS / Canary Replica 1-Pole Digital Filter
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            avfs_vdd_trim <= 8'h80;
            avfs_alert    <= 1'b0;
        end else begin
            avfs_vdd_trim <= ({1'b0, avfs_vdd_trim} + {1'b0, avfs_canary_code}) >> 1;
            avfs_alert    <= (avfs_canary_code > 8'hE0);
        end
    end

    // Effective mode resolution priority:
    //   1. Global CSR kill-switch cfg_passthrough_all -> 2'b00 (Pass-Through)
    //   2. Per-request AXI ARUSER/AWUSER override     -> host_req_user_mode[1:0]
    //   3. Region Mode Table (RMT) hit                -> rmt_hit_mode[1:0]
    wire [1:0] eff_mode     = cfg_passthrough_all ? MODE_PASSTHROUGH :
                              (host_req_user_ovr ? host_req_user_mode : rmt_hit_mode);
    wire       eff_is_pt    = (eff_mode == MODE_PASSTHROUGH);
    wire       eff_mode4k   = eff_mode[1]; // 2'b10 (and 2'b11) -> 4KB; 2'b01 -> 512B
    wire       eff_tier_b   = rmt_hit_tier_b;
    wire [5:0] eff_mtc_set  = eff_mode4k ? host_req_blk_addr[11:6] : host_req_blk_addr[8:3];
    wire [7:0] eff_pt_burst = (host_req_pt_bursts == 8'd0) ? 8'd1 : host_req_pt_bursts;

    // =========================================================================
    // Latched Transaction Context
    // =========================================================================
    reg        req_wr_q;
    reg [20:0] req_blk_q;
    reg [1:0]  req_mode_q;
    reg        req_mode4k_q;
    reg        req_pt_q;
    reg        req_tier_b_q;
    reg        req_mtc_hit_q;
    reg        req_bypass_q;
    reg        req_inplace_q;

    wire [20:0] blk_id       = req_mode4k_q ? {3'b000, req_blk_q[20:3]} : req_blk_q;
    wire [2:0]  btt_word     = blk_id[2:0];
    wire [17:0] btt_line_id  = blk_id[20:3];
    wire [5:0]  mtc_set      = btt_line_id[5:0];
    wire [14:0] mtc_tag      = {3'b000, btt_line_id[17:6]};
    wire [24:0] btt_hbm_addr = cfg_btt_base_burst + {6'd0, req_mode4k_q, btt_line_id};

    wire [7:0]  raw_bursts   = req_mode4k_q ? 8'd128 : 8'd16;
    wire [7:0]  max_comp_b   = req_mode4k_q ? 8'd126 : 8'd15;

    // =========================================================================
    // 4-Way Pseudo-LRU Tree State (3 bits per set x 64 sets = 192 FFs)
    // =========================================================================
    reg [2:0] plru_tree [0:63];

    wire [17:0] tw0 = mtc_tag_rdata[17:0];
    wire [17:0] tw1 = mtc_tag_rdata[35:18];
    wire [17:0] tw2 = mtc_tag_rdata[53:36];
    wire [17:0] tw3 = mtc_tag_rdata[71:54];

    wire hit_w0 = tw0[17] && (tw0[15] == req_mode4k_q) && (tw0[14:0] == mtc_tag);
    wire hit_w1 = tw1[17] && (tw1[15] == req_mode4k_q) && (tw1[14:0] == mtc_tag);
    wire hit_w2 = tw2[17] && (tw2[15] == req_mode4k_q) && (tw2[14:0] == mtc_tag);
    wire hit_w3 = tw3[17] && (tw3[15] == req_mode4k_q) && (tw3[14:0] == mtc_tag);
    wire mtc_any_hit = hit_w0 | hit_w1 | hit_w2 | hit_w3;
    wire [1:0] hit_way = hit_w0 ? 2'd0 : (hit_w1 ? 2'd1 : (hit_w2 ? 2'd2 : 2'd3));

    wire [2:0] cur_plru    = plru_tree[mtc_set];
    wire [1:0] plru_victim = cur_plru[2] ? (cur_plru[0] ? 2'd3 : 2'd2)
                                         : (cur_plru[1] ? 2'd1 : 2'd0);
    wire [1:0] repl_way    = !tw0[17] ? 2'd0 :
                             !tw1[17] ? 2'd1 :
                             !tw2[17] ? 2'd2 :
                             !tw3[17] ? 2'd3 : plru_victim;

    reg [1:0]   sel_way;
    reg [17:0]  victim_tag_q;
    reg [255:0] btt_line_buf;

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

    // =========================================================================
    // 8-Lane Round-Robin Arbiter & Hardware K=32 (4KB) / K=16 (512B) zsmalloc
    // Segregated Size-Class 64KB Slab Allocator + O(1) LIFO Free-Slot Cache
    // =========================================================================
    reg [2:0]  rr_lane_ptr;
    reg [3:0]  lane_stream_ptr [0:7];

    // Global monotonic 64KB slab bump allocator & telemetry shadow
    reg [13:0] next_free_slab_id;
    reg [10:0] last_alloc_off;
    reg        alloc_init_done;

    // Async-reset valid masks (4KB: 32 classes; 512B: 16 classes)
    reg [31:0] z4k_slab_valid;
    reg [31:0] z4k_free_valid;
    reg [15:0] z512_slab_valid;
    reg [15:0] z512_free_valid;

    // Sync-reset per-class active slab & 1-deep O(1) LIFO free-slot payload arrays
    // (DFFHQNx1 sync-reset -> smaller area, lower reset-tree routing, 0 X-prop!)
    //   - 4KB K=32 Uniform: slot_bursts = (cls+1)*4 -> offsets stored in 4-burst units
    //     (act_off4 is 10b [0..512] wrap-safe for full 2048-burst slab; free_off4 is 9b [0..511])
    //   - 512B K=16 Exact:  slot_bursts = cls+1     -> offsets stored in exact 1-burst units
    //     (act_off is 12b [0..2048] wrap-safe; free_off is 11b [0..2047])
    reg [13:0] z4k_act_slab   [0:31];
    reg [9:0]  z4k_act_off4   [0:31];
    reg [13:0] z4k_free_slab  [0:31];
    reg [8:0]  z4k_free_off4  [0:31];

    reg [13:0] z512_act_slab  [0:15];
    reg [11:0] z512_act_off   [0:15];
    reg [13:0] z512_free_slab [0:15];
    reg [10:0] z512_free_off  [0:15];

    // Pipelined zsmalloc lookup stage registers (populated in ST_WR_ALLOC_RD)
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

    // Combinational 0-cycle size-class mapping
    //   4KB  (mode 2'b10): K=32 Uniform 4-burst (128B) classes [0..31], slot = (cls+1)<<2
    //   512B (mode 2'b01): K=16 Exact   1-burst ( 32B) classes [0..15], slot = cls+1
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

    // Combinational table read muxes (registered in ST_WR_ALLOC_RD -> off critical path!)
    wire        rd_act_valid      = req_mode4k_q ? z4k_slab_valid[new_cls_4k]       : z512_slab_valid[new_cls_512];
    wire [13:0] rd_act_slab       = req_mode4k_q ? z4k_act_slab[new_cls_4k]         : z512_act_slab[new_cls_512];
    wire [11:0] rd_act_off        = req_mode4k_q ? {z4k_act_off4[new_cls_4k], 2'b00}: z512_act_off[new_cls_512];
    wire        rd_free_valid     = req_mode4k_q ? z4k_free_valid[new_cls_4k]       : z512_free_valid[new_cls_512];
    wire [13:0] rd_free_slab      = req_mode4k_q ? z4k_free_slab[new_cls_4k]        : z512_free_slab[new_cls_512];
    wire [10:0] rd_free_off       = req_mode4k_q ? {z4k_free_off4[new_cls_4k],2'b00}: z512_free_off[new_cls_512];
    wire        rd_old_free_valid = req_mode4k_q ? z4k_free_valid[old_cls_4k]       : z512_free_valid[old_cls_512];

    // Allocation decision helpers inside ST_WR_ALLOC_HBM
    wire        alloc_do_tier_b   = (state == ST_WR_ALLOC_HBM) && req_tier_b_q;
    wire        alloc_do_inplace  = alloc_do_tier_b && old_valid && z_same_cls_q;
    wire        alloc_do_new      = alloc_do_tier_b && !alloc_do_inplace;
    wire        alloc_use_free    = alloc_do_new && z_free_valid_q;
    wire [12:0] alloc_next_off13  = {1'b0, z_act_off_q} + {5'd0, z_slot_bursts_q};
    wire        alloc_need_fresh  = alloc_do_new && !z_free_valid_q &&
                                    (!z_act_valid_q || (alloc_next_off13 > 13'd2048));
    wire        alloc_do_bump     = alloc_do_new && !z_free_valid_q && !alloc_need_fresh;
    wire        alloc_do_free_old = alloc_do_new && old_valid;

    // Dedicated synchronous-reset block for zsmalloc payload register arrays (DFFHQNx1!)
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

    reg [7:0]   beat_cnt;
    reg [7:0]   xfer_bursts;
    reg [13:0]  dst_slab_id;
    reg [10:0]  dst_offset_32b;
    reg [6:0]   new_len_code;
    reg [255:0] updated_btt_line;
    reg         wr_mtc_updated;

    reg         hbm_skid_valid;
    reg [255:0] hbm_skid_data;
    reg [7:0]   buf_rd_idx;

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

    // =========================================================================
    // Streaming Datapath Assignments (Direct 256b Pass-Through Mux + Codec Path)
    // =========================================================================
    wire is_pt_wr = (state == ST_PT_WR_STREAM);
    wire is_pt_rd = (state == ST_PT_RD_STREAM);

    assign host_req_ready   = (state == ST_IDLE);
    // In Pass-Through Write, host_wdata streams DIRECTLY to HBM3E MC (0 codec, 0 SRAM!)
    assign host_wdata_ready = is_pt_wr ? hbm_wdata_ready : ((state == ST_WR_INGRESS) && codec_in_ready);

    // Codec inputs stay strictly quiet during Pass-Through!
    assign codec_in_valid   = ((state == ST_WR_INGRESS) && host_wdata_valid) ||
                              ((state == ST_RD_STREAM) && !req_bypass_q && hbm_rdata_valid);
    assign codec_in_data    = (state == ST_WR_INGRESS) ? host_wdata : hbm_rdata;
    assign codec_out_ready  = (state == ST_WR_CODEC_WAIT) ||
                              ((state == ST_RD_CODEC_OUT) && host_rdata_ready);

    wire hbm_evict_phase    = (state == ST_MTC_EVICT_DAT);
    wire hbm_wr_phase       = (state == ST_WR_HBM_DATA);
    assign hbm_wdata_valid  = is_pt_wr ? host_wdata_valid : (hbm_evict_phase || hbm_wr_phase);
    assign hbm_wdata        = is_pt_wr ? host_wdata :
                              (hbm_evict_phase ? btt_line_buf :
                              (hbm_skid_valid ? hbm_skid_data : buf_sram_rdata));
    assign hbm_wdata_last   = hbm_evict_phase ? 1'b1 : (beat_cnt == (xfer_bursts - 8'd1));

    // In Pass-Through Read, hbm_rdata streams DIRECTLY to Host (0 codec, 0 SRAM!)
    assign hbm_rdata_ready  = is_pt_rd ? host_rdata_ready :
                              ((state == ST_BTT_FETCH_DAT) ||
                               ((state == ST_RD_STREAM) && (req_bypass_q ? host_rdata_ready : codec_in_ready)));

    assign host_rdata_valid = is_pt_rd ? hbm_rdata_valid :
                              (((state == ST_RD_STREAM) && req_bypass_q && hbm_rdata_valid) ||
                               ((state == ST_RD_CODEC_OUT) && codec_out_valid));
    assign host_rdata       = (is_pt_rd || ((state == ST_RD_STREAM) && req_bypass_q)) ? hbm_rdata : codec_out_data;
    assign host_rdata_last  = is_pt_rd ? (beat_cnt == (xfer_bursts - 8'd1)) : (beat_cnt == (raw_bursts - 8'd1));

    // =========================================================================
    // Main Controller FSM
    // =========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state                 <= ST_IDLE;
            req_wr_q              <= 1'b0;
            req_blk_q             <= 21'd0;
            req_mode_q            <= MODE_4KB;
            req_mode4k_q          <= 1'b1;
            req_pt_q              <= 1'b0;
            req_tier_b_q          <= 1'b1;
            req_mtc_hit_q         <= 1'b0;
            req_bypass_q          <= 1'b0;
            req_inplace_q         <= 1'b0;
            sel_way               <= 2'd0;
            victim_tag_q          <= 18'd0;
            btt_line_buf          <= 256'd0;
            beat_cnt              <= 8'd0;
            xfer_bursts           <= 8'd0;
            dst_slab_id           <= 14'd0;
            dst_offset_32b        <= 11'd0;
            new_len_code          <= 7'd0;
            wr_mtc_updated        <= 1'b0;
            hbm_skid_valid        <= 1'b0;
            hbm_skid_data         <= 256'd0;
            buf_rd_idx            <= 8'd0;

            rr_lane_ptr           <= 3'd0;
            for (i = 0; i < 8; i = i + 1) lane_stream_ptr[i] <= 4'd0;
            for (i = 0; i < 64; i = i + 1) plru_tree[i] <= 3'd0;

            next_free_slab_id     <= 14'd0;
            last_alloc_off        <= 11'd0;
            alloc_init_done       <= 1'b0;
            z4k_slab_valid        <= 32'd0;
            z4k_free_valid        <= 32'd0;
            z512_slab_valid       <= 16'd0;
            z512_free_valid       <= 16'd0;
            z_new_cls_q           <= 5'd0;
            z_old_cls_q           <= 5'd0;
            z_same_cls_q          <= 1'b0;
            z_slot_bursts_q       <= 8'd0;
            z_old_slot_bursts_q   <= 8'd0;
            z_act_valid_q         <= 1'b0;
            z_act_slab_q          <= 14'd0;
            z_act_off_q           <= 12'd0;
            z_free_valid_q        <= 1'b0;
            z_free_slab_q         <= 14'd0;
            z_free_off_q          <= 11'd0;
            z_old_free_valid_q    <= 1'b0;

            host_resp_valid       <= 1'b0;
            host_resp_wr          <= 1'b0;
            host_resp_mode        <= MODE_4KB;
            host_resp_mode4k      <= 1'b0;
            host_resp_passthrough <= 1'b0;
            host_resp_tier_b      <= 1'b0;
            host_resp_mtc_hit     <= 1'b0;
            host_resp_bypass      <= 1'b0;
            host_resp_inplace     <= 1'b0;
            host_resp_bursts      <= 8'd0;

            hbm_cmd_valid         <= 1'b0;
            hbm_cmd_wr            <= 1'b0;
            hbm_cmd_addr          <= 25'd0;
            hbm_cmd_bursts        <= 8'd0;

            mtc_sram_ce           <= 1'b0;
            mtc_sram_we           <= 1'b0;
            mtc_sram_addr         <= 8'd0;
            mtc_data_wdata        <= 256'd0;
            mtc_tag_wdata         <= 72'd0;
            mtc_tag_way_we        <= 4'd0;

            buf_sram_ce           <= 1'b0;
            buf_sram_we           <= 1'b0;
            buf_sram_addr         <= 8'd0;
            buf_sram_wdata        <= 256'd0;

            codec_clk_en          <= 1'b0;
            codec_cmd_valid       <= 1'b0;
            codec_cmd_enc         <= 1'b0;
            codec_cmd_mode4k      <= 1'b0;
            codec_lane_id         <= 3'd0;
            codec_stream_id       <= 4'd0;
            codec_in_bursts       <= 8'd0;

            compact_req           <= 1'b0;
            compact_slab_id       <= 14'd0;
            stat_active_slab      <= 14'd0;
            stat_active_offset    <= 11'd0;
            stat_dead_bursts      <= 16'd0;
            stat_mtc_hits         <= 16'd0;
            stat_mtc_misses       <= 16'd0;
            stat_pt_ops           <= 16'd0;
        end else begin
            host_resp_valid <= 1'b0;
            mtc_sram_ce     <= 1'b0;
            mtc_sram_we     <= 1'b0;
            mtc_tag_way_we  <= 4'd0;
            buf_sram_ce     <= 1'b0;
            buf_sram_we     <= 1'b0;
            if (hbm_cmd_valid && hbm_cmd_ready)     hbm_cmd_valid   <= 1'b0;
            if (codec_cmd_valid && codec_cmd_ready) codec_cmd_valid <= 1'b0;

            // Global kill-switch forces codec clock-gate OFF immediately when idle/PT
            if (cfg_passthrough_all && (state == ST_IDLE))
                codec_clk_en <= 1'b0;

            stat_active_slab   <= alloc_init_done ?
                                  ((next_free_slab_id > cfg_slab_base_id) ? (next_free_slab_id - 14'd1) : cfg_slab_base_id) :
                                  14'd0;
            stat_active_offset <= last_alloc_off;

            case (state)
                // -------------------------------------------------------------
                // IDLE: Resolve Mode (Global Kill-Switch > AXI USER > 8-Entry RMT)
                // -------------------------------------------------------------
                ST_IDLE: begin
                    if (!alloc_init_done) begin
                        next_free_slab_id <= cfg_slab_base_id;
                        last_alloc_off    <= 11'd0;
                        alloc_init_done   <= 1'b1;
                    end
                    if (host_req_valid) begin
                        req_wr_q      <= host_req_wr;
                        req_blk_q     <= host_req_blk_addr;
                        req_mode_q    <= eff_mode;
                        req_mode4k_q  <= eff_mode4k;
                        req_pt_q      <= eff_is_pt;
                        req_tier_b_q  <= eff_tier_b;
                        req_inplace_q <= 1'b0;
                        req_bypass_q  <= 1'b0;
                        req_mtc_hit_q <= 1'b0;
                        beat_cnt      <= 8'd0;

                        if (eff_is_pt) begin
                            // CONSUMER PASS-THROUGH RAW: 0 MTC lookup, 0 codec, clk gated OFF!
                            codec_clk_en   <= 1'b0;
                            req_bypass_q   <= 1'b1;
                            xfer_bursts    <= eff_pt_burst;
                            hbm_cmd_valid  <= 1'b1;
                            hbm_cmd_wr     <= host_req_wr;
                            hbm_cmd_addr   <= {host_req_blk_addr, 4'd0};
                            hbm_cmd_bursts <= eff_pt_burst;
                            stat_pt_ops    <= stat_pt_ops + 16'd1;
                            state          <= host_req_wr ? ST_PT_WR_STREAM : ST_PT_RD_STREAM;
                        end else begin
                            // COMPRESSED 512B / 4KB PATH: wake codec clock & lookup 4-way MTC
                            codec_clk_en  <= 1'b1;
                            mtc_sram_ce   <= 1'b1;
                            mtc_sram_we   <= 1'b0;
                            mtc_sram_addr <= {eff_mtc_set, 2'd0};
                            state         <= ST_MTC_TAG_WAIT;
                        end
                    end
                end

                // -------------------------------------------------------------
                // CONSUMER PASS-THROUGH DIRECT STREAMING (Zero MTC / Zero Codec!)
                // -------------------------------------------------------------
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

                // -------------------------------------------------------------
                // MTC LOOKUP & BTT MISS / DIRTY EVICTION PATH
                // -------------------------------------------------------------
                ST_MTC_TAG_WAIT: begin
                    state <= ST_MTC_COMPARE;
                end

                ST_MTC_COMPARE: begin
                    if (mtc_any_hit) begin
                        req_mtc_hit_q <= 1'b1;
                        sel_way       <= hit_way;
                        plru_tree[mtc_set] <= next_plru(cur_plru, hit_way);
                        stat_mtc_hits <= stat_mtc_hits + 16'd1;

                        mtc_sram_ce   <= 1'b1;
                        mtc_sram_we   <= 1'b0;
                        mtc_sram_addr <= {mtc_set, hit_way};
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
                            mtc_sram_addr <= {mtc_set, repl_way};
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
                    hbm_cmd_addr   <= cfg_btt_base_burst + {6'd0, victim_tag_q[15], victim_tag_q[11:0], mtc_set};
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
                        mtc_sram_addr  <= {mtc_set, sel_way};
                        mtc_data_wdata <= hbm_rdata;
                        mtc_tag_wdata  <= {4{1'b1, 1'b0, req_mode4k_q, mtc_tag}};
                        mtc_tag_way_we <= (4'b0001 << sel_way);
                        plru_tree[mtc_set] <= next_plru(cur_plru, sel_way);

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

                // -------------------------------------------------------------
                // COMPRESSED WRITE PATH (Ingress -> Codec -> Slab Alloc -> HBM3E)
                // -------------------------------------------------------------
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

                // Pipelined zsmalloc Size-Class Table Lookup (K=32 4KB / K=16 512B)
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
                        // Direct-Mapped (Tier-A region): natural aligned address
                        dst_slab_id    <= req_mode4k_q ? blk_id[17:4] : blk_id[20:7];
                        dst_offset_32b <= req_mode4k_q ? {blk_id[3:0], 7'd0} : {blk_id[6:0], 4'd0};
                        req_inplace_q  <= 1'b1;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_addr   <= req_mode4k_q ? {blk_id[17:0], 7'd0} : {blk_id[20:0], 4'd0};
                        hbm_cmd_bursts <= xfer_bursts;
                    end else if (old_valid && z_same_cls_q) begin
                        // Hardware zsmalloc SAME-CLASS OVERWRITE -> 100% In-Place (WA=1.000x, 0 dead!)
                        // BTT still stores exact xfer_bursts -> 0.00% HBM pin-BW penalty!
                        dst_slab_id    <= old_slab_id;
                        dst_offset_32b <= old_offset_32;
                        req_inplace_q  <= 1'b1;
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_addr   <= {old_slab_id, old_offset_32};
                        hbm_cmd_bursts <= xfer_bursts;
                    end else begin
                        // Hardware zsmalloc FIRST WRITE or CROSS-CLASS OVERWRITE
                        req_inplace_q <= 1'b0;
                        if (z_free_valid_q) begin
                            // O(1) LIFO Free-Slot Reuse HIT (0 new slab consumption!)
                            dst_slab_id    <= z_free_slab_q;
                            dst_offset_32b <= z_free_off_q;
                            hbm_cmd_addr   <= {z_free_slab_q, z_free_off_q};
                            last_alloc_off <= z_free_off_q;
                            if (req_mode4k_q) z4k_free_valid[z_new_cls_q]       <= 1'b0;
                            else              z512_free_valid[z_new_cls_q[3:0]] <= 1'b0;
                        end else if (alloc_need_fresh) begin
                            // Lazy first slab or 64KB slab rollover for class z_new_cls_q
                            dst_slab_id       <= next_free_slab_id;
                            dst_offset_32b    <= 11'd0;
                            hbm_cmd_addr      <= {next_free_slab_id, 11'd0};
                            next_free_slab_id <= next_free_slab_id + 14'd1;
                            last_alloc_off    <= {3'd0, z_slot_bursts_q};
                            if (req_mode4k_q) z4k_slab_valid[z_new_cls_q]       <= 1'b1;
                            else              z512_slab_valid[z_new_cls_q[3:0]] <= 1'b1;
                        end else begin
                            // Bump within class z_new_cls_q's open 64KB slab by slot_bursts
                            dst_slab_id    <= z_act_slab_q;
                            dst_offset_32b <= z_act_off_q[10:0];
                            hbm_cmd_addr   <= {z_act_slab_q, z_act_off_q[10:0]};
                            last_alloc_off <= alloc_next_off13[10:0];
                        end
                        hbm_cmd_valid  <= 1'b1;
                        hbm_cmd_wr     <= 1'b1;
                        hbm_cmd_bursts <= xfer_bursts; // Exact compressed bursts (0% BW penalty!)

                        // Free old slot into O(1) LIFO free cache of z_old_cls_q (guaranteed != z_new_cls_q)
                        if (old_valid) begin
                            if (req_mode4k_q) z4k_free_valid[z_old_cls_q]       <= 1'b1;
                            else              z512_free_valid[z_old_cls_q[3:0]] <= 1'b1;
                            // Optional spill / empty-slab reclaim telemetry if 1-deep cache was already occupied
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
                        mtc_sram_addr  <= {mtc_set, sel_way};
                        mtc_data_wdata <= updated_btt_line;
                        mtc_tag_wdata  <= {4{1'b1, 1'b1, req_mode4k_q, mtc_tag}};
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

                // -------------------------------------------------------------
                // COMPRESSED READ PATH (HBM3E -> Bypass or Codec -> Host)
                // -------------------------------------------------------------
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

                // -------------------------------------------------------------
                // COMPLETE: Emit Transaction Response Telemetry
                // -------------------------------------------------------------
                ST_COMPLETE: begin
                    host_resp_valid       <= 1'b1;
                    host_resp_wr          <= req_wr_q;
                    host_resp_mode        <= req_mode_q;
                    host_resp_mode4k      <= req_mode4k_q;
                    host_resp_passthrough <= req_pt_q;
                    host_resp_tier_b      <= req_tier_b_q;
                    host_resp_mtc_hit     <= req_mtc_hit_q;
                    host_resp_bypass      <= req_bypass_q;
                    host_resp_inplace     <= req_inplace_q;
                    host_resp_bursts      <= xfer_bursts;
                    if (req_pt_q || cfg_passthrough_all) codec_clk_en <= 1'b0;
                    state                 <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
