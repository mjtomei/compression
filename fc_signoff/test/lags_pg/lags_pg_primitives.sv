`timescale 1ps/1ps

// Variable-delay Muller C-element modeling sub-Vt PVT/OCV delay variation
module LAGS_CELEM_VAR (
    input  wire A,
    input  wire B,
    input  wire rst_n,
    input  integer dly_ps,
    output reg  Z
);
    initial Z = 1'b0;
    always @(*) begin
        if (!rst_n)
            Z <= #50 1'b0;
        else if (A === 1'b1 && B === 1'b1)
            Z <= #(dly_ps) 1'b1;
        else if (A === 1'b0 && B === 1'b0)
            Z <= #(dly_ps) 1'b0;
    end
endmodule

// Variable-delay O(1)-RTZ dual-rail CCA bitcell
module CCA_BIT_RTZ_VAR (
    input  wire EVALB,
    input  wire A,
    input  wire B,
    input  wire CI,
    input  wire CIB,
    input  integer dly_ps,
    output reg  CO,
    output reg  COB,
    output reg  DONE
);
    always @(*) begin
        CO   <= #(dly_ps) (~EVALB) & ((A & B) | ((A | B) & CI));
        COB  <= #(dly_ps) (~EVALB) & ((~A & ~B) | ((~A | ~B) & CIB));
    end
    always @(*) DONE = CO | COB;
endmodule

// Strict 4-Phase Bundled-Data Handshake Protocol & Stability Monitor
module lags_4phase_monitor #(
    parameter int DATA_W = 16,
    parameter string NAME = "CH"
) (
    input  wire              rst_n,
    input  wire              req,
    input  wire              ack,
    input  wire [DATA_W-1:0] data,
    output integer           proto_errs,
    output integer           x_errs,
    output integer           tokens_seen
);
    reg [DATA_W-1:0] latched_data;
    reg              in_transfer;
    reg              prev_req, prev_ack;

    initial begin
        proto_errs  = 0;
        x_errs      = 0;
        tokens_seen = 0;
        in_transfer = 0;
        prev_req    = 0;
        prev_ack    = 0;
        latched_data = '0;
    end

    always @(posedge req or negedge req or posedge ack or negedge ack or data) begin
        if (rst_n === 1'b1) begin
            if (req === 1'bx || ack === 1'bx) begin
                x_errs = x_errs + 1;
            end
            // Check 4-phase transition rules
            if (req === 1'b1 && prev_req === 1'b0) begin
                if (ack !== 1'b0) begin
                    $display("[PROTO_ERR %s] req rose while ack=%b at t=%0t", NAME, ack, $time);
                    proto_errs = proto_errs + 1;
                end
                if (^data === 1'bx) begin
                    $display("[X_ERR %s] data contains X on req rise at t=%0t", NAME, $time);
                    x_errs = x_errs + 1;
                end
                latched_data = data;
                in_transfer  = 1'b1;
            end
            if (ack === 1'b1 && prev_ack === 1'b0) begin
                if (req !== 1'b1) begin
                    $display("[PROTO_ERR %s] ack rose while req=%b at t=%0t", NAME, req, $time);
                    proto_errs = proto_errs + 1;
                end
                if (in_transfer && (data !== latched_data)) begin
                    $display("[PROTO_ERR %s] data changed during req=1 before ack rise at t=%0t", NAME, $time);
                    proto_errs = proto_errs + 1;
                end
                tokens_seen = tokens_seen + 1;
                in_transfer = 1'b0;
            end
            if (req === 1'b0 && prev_req === 1'b1) begin
                if (ack !== 1'b1) begin
                    $display("[PROTO_ERR %s] req fell prematurely while ack=%b at t=%0t", NAME, ack, $time);
                    proto_errs = proto_errs + 1;
                end
            end
            if (ack === 1'b0 && prev_ack === 1'b1) begin
                if (req !== 1'b0) begin
                    $display("[PROTO_ERR %s] ack fell prematurely while req=%b at t=%0t", NAME, req, $time);
                    proto_errs = proto_errs + 1;
                end
            end
            if (in_transfer && req === 1'b1 && ack === 1'b0 && (data !== latched_data)) begin
                $display("[PROTO_ERR %s] data unstable while waiting for ack at t=%0t", NAME, $time);
                proto_errs = proto_errs + 1;
            end
            prev_req = req;
            prev_ack = ack;
        end else begin
            in_transfer = 1'b0;
            prev_req    = 1'b0;
            prev_ack    = 1'b0;
        end
    end
endmodule

// 2-Stage Self-Timed LAGS Island with b1_wave_mode & Variable Per-Island Delay Skew
module lags_2stg_island #(
    parameter int W = 16,
    parameter [W-1:0] ADD_K = 16'h0001
) (
    input  wire         rst_n,
    input  wire         b1_wave_mode,
    input  integer      dly_s1_ps,
    input  integer      dly_s2_ps,
    input  wire         req_in,
    output wire         ack_out,
    input  wire [W-1:0] data_in,
    output wire         req_out,
    input  wire         ack_in,
    output reg  [W-1:0] data_out
);
    wire eval_s1 = rst_n & req_in;
    reg  mon_done;
    always @(*) begin
        if (!rst_n)       mon_done <= #10 1'b0;
        else if (eval_s1) mon_done <= #(dly_s1_ps) 1'b1;
        else              mon_done <= #80 1'b0;
    end
    wire done_s1 = eval_s1 & mon_done;
    wire c1_z;
    LAGS_CELEM_VAR u_c1 (.A(done_s1), .B(~req_out), .rst_n(rst_n), .dly_ps(120), .Z(c1_z));
    wire s1_fire = rst_n & c1_z;
    assign ack_out = s1_fire;

    // Stage-1 LAT_H with b1_wave_mode transparent bypass!
    wire lat1_clk = (~s1_fire) | b1_wave_mode;
    reg [W-1:0] s1_lat;
    initial s1_lat = '0;
    always @(*) begin
        if (!rst_n)        s1_lat <= #10 '0;
        else if (lat1_clk) s1_lat <= #40 (data_in ^ ADD_K);
    end

    // Stage-2 CCA-timed evaluation
    wire eval_s2 = s1_fire & (~ack_in);
    reg  done_s2;
    always @(*) begin
        if (!rst_n)       done_s2 <= #10 1'b0;
        else if (eval_s2) done_s2 <= #(dly_s2_ps) 1'b1;
        else              done_s2 <= #80 1'b0;
    end
    wire c2_z;
    LAGS_CELEM_VAR u_c2 (.A(done_s2), .B(~ack_in), .rst_n(rst_n), .dly_ps(120), .Z(c2_z));
    wire s2_fire = rst_n & c2_z;

    // Stage-2 output capture on s2_fire rising edge; req_out delayed by bundled-data margin!
    // (Physical signoff rule: t_buf(req_out) > t_cq(TCFF) so data_out is 100% stable before req_out rises!)
    initial data_out = '0;
    always @(posedge s2_fire or negedge rst_n) begin
        if (!rst_n) data_out <= '0;
        else        data_out <= s1_lat + ADD_K;
    end
    assign #60 req_out = s2_fire;
endmodule

// Power-Aware PG_HDR_16F_CUST Switch + Isolation + Island Controller + Always-On SRAM8T
module pg_hdr_16f_behav (
    input  wire    SLEEP,       // 1 = SLEEP (VVDD collapses), 0 = ACTIVE (VVDD charges)
    input  integer t_wake_ps,
    output reg     VVDD_OK
);
    initial VVDD_OK = 1'b1;
    always @(SLEEP) begin
        if (SLEEP === 1'b1)
            VVDD_OK <= #200 1'b0;
        else if (SLEEP === 1'b0)
            VVDD_OK <= #(t_wake_ps) 1'b1;
    end
endmodule

module pg_protected_lags_island #(
    parameter int W = 16
) (
    input  wire         rst_n,
    input  wire         pg_req_sleep,   // Host/controller requests island sleep
    input  integer      t_wake_ps,
    input  integer      dly_ps,
    output reg          island_asleep,
    output reg          iso_en,
    output wire         vvdd_ok,

    // LAGS data channel
    input  wire         req_in,
    output wire         ack_out,
    input  wire [W-1:0] data_in,
    output wire         req_out,
    input  wire         ack_in,
    output wire [W-1:0] data_out,

    // Always-on SRAM8T side-port (retains 100% state during VVDD=0!)
    input  wire         sram_we,
    input  wire [5:0]   sram_addr,
    input  wire [W-1:0] sram_wdata,
    output wire [W-1:0] sram_rdata
);
    // Always-on RVT 8T SRAM array (powered by VDD, unaffected by VVDD collapse!)
    reg [W-1:0] ao_sram8t [0:63];
    integer si;
    initial for (si = 0; si < 64; si = si + 1) ao_sram8t[si] = '0;
    always @(posedge sram_we) ao_sram8t[sram_addr] <= sram_wdata;
    assign sram_rdata = ao_sram8t[sram_addr];

    // PG_HDR_16F_CUST power switch & sequencing FSM
    reg pg_sleep;
    reg local_rst_n;
    pg_hdr_16f_behav u_hdr (.SLEEP(pg_sleep), .t_wake_ps(t_wake_ps), .VVDD_OK(vvdd_ok));

    // Switched-domain internal LAGS signals (explicitly driven to X when vvdd_ok==0!)
    wire         sw_ack_raw, sw_req_raw;
    wire [W-1:0] sw_data_raw;

    // Power-aware switched-domain 1-stage LAGS controller: VVDD==0 destroys internal state -> X!
    wire sw_eval = vvdd_ok & local_rst_n & (~iso_en) & req_in;
    reg  sw_done;
    always @(*) begin
        if (!vvdd_ok)       sw_done <= #10 1'bx;
        else if (!local_rst_n) sw_done <= #10 1'b0;
        else if (sw_eval)   sw_done <= #(dly_ps) 1'b1;
        else                sw_done <= #80 1'b0;
    end

    reg sw_c1_z;
    always @(*) begin
        if (!vvdd_ok)
            sw_c1_z <= #10 1'bx;
        else if (!local_rst_n)
            sw_c1_z <= #10 1'b0;
        else if (sw_done === 1'b1 && ack_in === 1'b0)
            sw_c1_z <= #80 1'b1;
        else if (sw_done === 1'b0 && ack_in === 1'b1)
            sw_c1_z <= #80 1'b0;
    end

    wire sw_fire = (!vvdd_ok) ? 1'bx : (local_rst_n & sw_c1_z);
    reg [W-1:0] sw_data_r;
    always @(posedge sw_fire or negedge local_rst_n or negedge vvdd_ok) begin
        if (!vvdd_ok)          sw_data_r <= {W{1'bx}};
        else if (!local_rst_n) sw_data_r <= '0;
        else                   sw_data_r <= data_in + 16'h0101;
    end

    wire sw_req_dly;
    assign #60 sw_req_dly = sw_fire;
    assign sw_ack_raw  = (!vvdd_ok) ? 1'bx : sw_req_dly;
    assign sw_req_raw  = (!vvdd_ok) ? 1'bx : sw_req_dly;
    assign sw_data_raw = (!vvdd_ok) ? {W{1'bx}} : sw_data_r;

    // Always-on isolation clamps (ISO_AND: iso_en=1 forces clean 0, blocking ALL X propagation!)
    assign ack_out  = iso_en ? 1'b0 : sw_ack_raw;
    assign req_out  = iso_en ? 1'b0 : sw_req_raw;
    assign data_out = iso_en ? {W{1'b0}} : sw_data_raw;

    // Strict Power-Down / Wake-Up Sequencer (always-on VDD!)
    initial begin
        pg_sleep      = 1'b0;
        iso_en        = 1'b0;
        local_rst_n   = 1'b0;
        island_asleep = 1'b0;
    end

    always @(negedge rst_n) begin
        pg_sleep      <= 1'b0;
        iso_en        <= 1'b0;
        local_rst_n   <= 1'b0;
        island_asleep <= 1'b0;
    end

    always @(posedge rst_n) begin
        local_rst_n <= #100 1'b1;
    end

    always @(posedge pg_req_sleep) begin
        if (rst_n) begin
            // Wait until channel is completely quiescent (no in-flight tokens!)
            wait (req_in === 1'b0 && ack_out === 1'b0 && req_out === 1'b0 && ack_in === 1'b0);
            #100;
            iso_en <= 1'b1;           // 1. Assert isolation BEFORE cutting VVDD
            #150;
            pg_sleep <= 1'b1;         // 2. Cut VVDD via PG_HDR_16F_CUST
            wait (vvdd_ok === 1'b0);
            island_asleep <= 1'b1;    // 3. Confirm asleep (VVDD collapsed!)
        end
    end

    always @(negedge pg_req_sleep) begin
        if (rst_n && island_asleep) begin
            pg_sleep <= 1'b0;         // 1. Re-enable PG_HDR_16F_CUST
            wait (vvdd_ok === 1'b1);  // 2. Wait for wake_ack (VVDD >= 0.95 VDD)
            local_rst_n <= 1'b0;      // 3. Clear X in switched domain while isolated
            #200;
            local_rst_n <= 1'b1;
            #200;
            iso_en <= 1'b0;           // 4. Release isolation clamps
            island_asleep <= 1'b0;    // 5. Ready for next LAGS token!
        end
    end
endmodule
