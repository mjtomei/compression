`timescale 1ns/1ps
module sram8t_512x16_bisr (
  input  wire        clk,
  input  wire        we,
  input  wire [8:0]  addr,
  input  wire [15:0] wdata,
  output wire [15:0] rdata,
  // Fault injection (models stuck-at-0, stuck-at-1, and weak sub-Vt cells in main array!)
  input  wire        inj_f0,  // Row 42 bit 3 stuck-at-0
  input  wire        inj_f1,  // Row 317 bit 11 stuck-at-1
  input  wire        inj_f2,  // Row 488 bit 7 stuck-at-0 (3rd fault -> tests unrepairable detection!)
  // 2-spare-row BISR fuses
  input  wire        sp0_en, input wire [8:0] sp0_addr,
  input  wire        sp1_en, input wire [8:0] sp1_addr
);
  reg [15:0] mem [0:511];
  reg [15:0] sp0, sp1;
  integer k;
  initial begin
    for (k = 0; k < 512; k = k + 1) mem[k] = 16'd0;
    sp0 = 16'd0; sp1 = 16'd0;
  end

  wire hit0 = sp0_en && (addr == sp0_addr);
  wire hit1 = (!hit0) && sp1_en && (addr == sp1_addr);

  always @(posedge clk) begin
    if (we) begin
      if (hit0)      sp0 <= wdata;
      else if (hit1) sp1 <= wdata;
      else           mem[addr] <= wdata;
    end
  end

  reg [15:0] raw_rd;
  always @(*) begin
    raw_rd = mem[addr];
    if (inj_f0 && addr == 9'd42)  raw_rd[3]  = 1'b0;
    if (inj_f1 && addr == 9'd317) raw_rd[11] = 1'b1;
    if (inj_f2 && addr == 9'd488) raw_rd[7]  = 1'b0;
  end
  assign rdata = hit0 ? sp0 : (hit1 ? sp1 : raw_rd);
endmodule

module tb_sram_mbist_bisr;
  reg clk = 0; always #5 clk = ~clk;
  reg we = 0; reg [8:0] addr = 0; reg [15:0] wdata = 0; wire [15:0] rdata;
  reg inj_f0 = 1, inj_f1 = 1, inj_f2 = 0;
  reg sp0_en = 0, sp1_en = 0;
  reg [8:0] sp0_addr = 0, sp1_addr = 0;

  sram8t_512x16_bisr dut (
    .clk(clk), .we(we), .addr(addr), .wdata(wdata), .rdata(rdata),
    .inj_f0(inj_f0), .inj_f1(inj_f1), .inj_f2(inj_f2),
    .sp0_en(sp0_en), .sp0_addr(sp0_addr), .sp1_en(sp1_en), .sp1_addr(sp1_addr)
  );

  // March C- (10N) MBIST with automatic BISR spare-row allocation (clean negedge drive -> posedge capture!)
  task write_word(input [8:0] a, input [15:0] d);
    begin
      @(negedge clk);
      addr = a; wdata = d; we = 1'b1;
      @(posedge clk);
      #1; we = 1'b0;
    end
  endtask

  task read_word(input [8:0] a, output [15:0] d);
    begin
      @(negedge clk);
      we = 1'b0; addr = a;
      #2; d = rdata;
    end
  endtask

  task run_march_c(input reg auto_repair, output integer errs_found, output reg unrepairable);
    integer a;
    reg [15:0] rv;
    begin
      errs_found = 0; unrepairable = 0;
      // M0: up(w0)
      for (a = 0; a < 512; a = a + 1) write_word(a[8:0], 16'h0000);
      // M1: up(r0, w1)
      for (a = 0; a < 512; a = a + 1) begin
        read_word(a[8:0], rv);
        if (rv !== 16'h0000) begin
          errs_found = errs_found + 1;
          if (auto_repair) begin
            if (!sp0_en) begin sp0_en = 1; sp0_addr = a[8:0]; end
            else if (!sp1_en && sp0_addr != a[8:0]) begin sp1_en = 1; sp1_addr = a[8:0]; end
            else if (sp0_addr != a[8:0] && sp1_addr != a[8:0]) unrepairable = 1;
          end
        end
        write_word(a[8:0], 16'hFFFF);
      end
      // M2: up(r1, w0)
      for (a = 0; a < 512; a = a + 1) begin
        read_word(a[8:0], rv);
        if (rv !== 16'hFFFF) begin
          errs_found = errs_found + 1;
          if (auto_repair) begin
            if (!sp0_en) begin sp0_en = 1; sp0_addr = a[8:0]; end
            else if (!sp1_en && sp0_addr != a[8:0]) begin sp1_en = 1; sp1_addr = a[8:0]; end
            else if (sp0_addr != a[8:0] && sp1_addr != a[8:0]) unrepairable = 1;
          end
        end
        write_word(a[8:0], 16'h0000);
      end
      // M3: dn(r0, w1)
      for (a = 511; a >= 0; a = a - 1) begin
        read_word(a[8:0], rv);
        if (rv !== 16'h0000) errs_found = errs_found + 1;
        write_word(a[8:0], 16'hFFFF);
      end
      // M4: dn(r1, w0)
      for (a = 511; a >= 0; a = a - 1) begin
        read_word(a[8:0], rv);
        if (rv !== 16'hFFFF) errs_found = errs_found + 1;
        write_word(a[8:0], 16'h0000);
      end
      // M5: dn(r0)
      for (a = 511; a >= 0; a = a - 1) begin
        read_word(a[8:0], rv);
        if (rv !== 16'h0000) errs_found = errs_found + 1;
      end
    end
  endtask

  integer e_pre, e_post, e_over;
  reg unrep_pre, unrep_post, unrep_over;
  initial begin
    @(posedge clk);
    // 1. Run March C- with 2 injected faults (row 42 SA0, row 317 SA1) + auto-BISR!
    run_march_c(1'b1, e_pre, unrep_pre);
    // 2. Re-run March C- after BISR allocation -> MUST be 0 errors!
    run_march_c(1'b0, e_post, unrep_post);
    // 3. Inject 3rd fault (row 488 SA0) -> MUST flag unrepairable!
    inj_f2 = 1'b1;
    run_march_c(1'b1, e_over, unrep_over);
    $display("SRAM_MBIST e_pre=%0d sp0=%0d(%0d) sp1=%0d(%0d) e_post=%0d unrep_2f=%0d unrep_3f=%0d",
             e_pre, sp0_en, sp0_addr, sp1_en, sp1_addr, e_post, unrep_pre, unrep_over);
    $finish;
  end
endmodule
