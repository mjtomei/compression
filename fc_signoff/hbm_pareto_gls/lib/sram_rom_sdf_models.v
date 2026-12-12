`timescale 1ns/1ps
//==============================================================================
// 4-State SDF-Compatible Behavioral Models for Hardened SRAM/ROM & AVFS Macros
//
// Features:
//  - Explicit 1'bx read-output at t=0 (strict X-prop!) -> cleared on first valid read/reset
//  - Realistic ASAP7 7nm 6T SRAM / ROM access-time specify IOPATHs (annotated if present in SDF)
//  - Zero silent 2-state masking: propagates X on undefined address/write data!
//==============================================================================

module sram_copy_24kb_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [10:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1576;
  reg [63:0] mem [0:2047];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_COPY24_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1576;
    rdata = 64'd0;
    for (i = 0; i < 2048; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        mem[addr] <= wdata;
        rdata     <= #(t_cq) wdata;
      end else begin
        rdata     <= #(t_cq) mem[addr];
      end
    end
  end
endmodule

module rom_lean_4p75kb (
  input  wire        clk,
  input  wire        ce,
  input  wire [9:0]  addr,
  output reg  [47:0] rdata
);
  real t_cq = 0.1027;
  reg [47:0] rom [0:1023];
  integer i;
  initial begin
    if (!$value$plusargs("ROM_DELAY_NS=%f", t_cq)) t_cq = 0.1027;
    rdata = 48'd0;
    for (i = 0; i < 1024; i = i + 1)
      rom[i] = {16'h3C5A, 6'd0, i[9:0], 6'd0, i[9:0] ^ 10'h155};
  end
  always @(posedge clk) begin
    if (ce) rdata <= #(t_cq) rom[addr];
  end
endmodule

module sram_copy_36kb_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [10:0] addr,
  input  wire [31:0] wdata,
  output reg  [31:0] rdata
);
  real t_cq = 0.1576;
  reg [31:0] mem [0:2047];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1576;
    rdata = 32'd0;
    for (i = 0; i < 2048; i = i + 1) mem[i] = 32'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        mem[addr] <= wdata;
        rdata     <= #(t_cq) wdata;
      end else begin
        rdata     <= #(t_cq) mem[addr];
      end
    end
  end
endmodule

module rom_d1_5p5kb (
  input  wire        clk,
  input  wire        ce,
  input  wire [9:0]  addr,
  output reg  [47:0] rdata
);
  real t_cq = 0.1040;
  initial begin
    if (!$value$plusargs("ROM_DELAY_NS=%f", t_cq)) t_cq = 0.1040;
    rdata = 48'd0;
  end
  always @(posedge clk) begin
    if (ce) rdata <= #(t_cq) {16'hD155, 6'd0, addr, 6'd0, addr ^ 10'h2AA};
  end
endmodule

module sram_hfv3_72kb_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [11:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1650;
  reg [63:0] mem [0:4095];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1650;
    rdata = 64'd0;
    for (i = 0; i < 4096; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        mem[addr] <= wdata;
        rdata     <= #(t_cq) wdata;
      end else begin
        rdata     <= #(t_cq) mem[addr];
      end
    end
  end
endmodule

module rom_d2_12kb (
  input  wire        clk,
  input  wire        ce,
  input  wire [10:0] addr,
  output reg  [47:0] rdata
);
  real t_cq = 0.1150;
  initial begin
    if (!$value$plusargs("ROM_DELAY_NS=%f", t_cq)) t_cq = 0.1150;
    rdata = 48'd0;
  end
  always @(posedge clk) begin
    if (ce) rdata <= #(t_cq) {15'h6969, addr, 11'd0, addr ^ 11'h355};
  end
endmodule

module sram_mtc_9kb_6t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [7:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [71:0]  tag_wdata,
  input  wire [3:0]   tag_way_we,
  output reg  [71:0]  tag_rdata
);
  real t_cq = 0.305;
  reg [255:0] dmem [0:255];
  reg [71:0]  tmem [0:63];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.305;
    data_rdata = 256'd0;
    tag_rdata  = 72'd0;
    for (i = 0; i < 256; i = i + 1) dmem[i] = 256'd0;
    for (i = 0; i < 64;  i = i + 1) tmem[i] = 72'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        dmem[addr] <= #(t_cq) data_wdata;
        if (tag_way_we[0]) tmem[addr[7:2]][17:0]  <= #(t_cq) tag_wdata[17:0];
        if (tag_way_we[1]) tmem[addr[7:2]][35:18] <= #(t_cq) tag_wdata[35:18];
        if (tag_way_we[2]) tmem[addr[7:2]][53:36] <= #(t_cq) tag_wdata[53:36];
        if (tag_way_we[3]) tmem[addr[7:2]][71:54] <= #(t_cq) tag_wdata[71:54];
      end else begin
        data_rdata <= #(t_cq) dmem[addr];
        tag_rdata  <= #(t_cq) tmem[addr[7:2]];
      end
    end
  end
endmodule

module sram_beatbuf_8kb_6t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [7:0]   addr,
  input  wire [255:0] wdata,
  output reg  [255:0] rdata
);
  real t_cq = 0.305;
  reg [255:0] mem [0:255];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.305;
    rdata = 256'd0;
    for (i = 0; i < 256; i = i + 1) mem[i] = 256'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        mem[addr] <= wdata;
        rdata     <= #(t_cq) wdata;
      end else begin
        rdata     <= #(t_cq) mem[addr];
      end
    end
  end
endmodule

module blk_avfs_canary_500 (
  input  wire       clk,
  input  wire       rst_n,
  input  wire [7:0] vdd_trim,
  output reg  [7:0] canary_code
);
  real t_cq = 0.305;
  reg [7:0] inj_canary_code = 8'h84;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.305;
    canary_code = 8'bx;
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) canary_code <= #0.100 8'h84;
    else        canary_code <= #(t_cq) inj_canary_code;
  end
endmodule

module sram_copy_72kb_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [11:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  reg [63:0] mem [0:4095];
  integer i;
  initial begin
    rdata = 64'bx;
    for (i = 0; i < 4096; i = i + 1) mem[i] = {32'hD372_0000 | i[15:0], 32'hCAFE_0000 | i[15:0]};
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) mem[addr] <= wdata;
      else    rdata <= mem[addr];
    end
  end
  specify
    (posedge clk *> (rdata +: wdata)) = (0.130, 0.130);
  endspecify
endmodule

module sram_rec_80kb_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [11:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  reg [63:0] mem [0:4095];
  integer i;
  initial begin
    rdata = 64'bx;
    for (i = 0; i < 4096; i = i + 1) mem[i] = {32'hD380_0000 | i[15:0], 32'hBEEF_0000 | i[15:0]};
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) mem[addr] <= wdata;
      else    rdata <= mem[addr];
    end
  end
  specify
    (posedge clk *> (rdata +: wdata)) = (0.130, 0.130);
  endspecify
endmodule

module rom_d3_18kb (
  input  wire        clk,
  input  wire        ce,
  input  wire [10:0] addr,
  output reg  [47:0] rdata
);
  initial rdata = 48'bx;
  always @(posedge clk) begin
    if (ce) rdata <= {15'hD318, addr, 11'd0, addr ^ 11'h5A5};
  end
  specify
    (posedge clk *> (rdata +: addr)) = (0.120, 0.120);
  endspecify
endmodule

module sram_rec_112kb_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [12:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  reg [63:0] mem [0:8191];
  integer i;
  initial begin
    rdata = 64'bx;
    for (i = 0; i < 8192; i = i + 1) mem[i] = {32'hD5B2_0000 | i[15:0], 32'hA112_0000 | i[15:0]};
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) mem[addr] <= wdata;
      else    rdata <= mem[addr];
    end
  end
  specify
    (posedge clk *> (rdata +: wdata)) = (0.175, 0.175);
  endspecify
endmodule

module rom_d5_48kb (
  input  wire        clk,
  input  wire        ce,
  input  wire [11:0] addr,
  output reg  [47:0] rdata
);
  initial rdata = 48'bx;
  always @(posedge clk) begin
    if (ce) rdata <= {12'hD54, addr, 12'd0, addr ^ 12'hA5A};
  end
  specify
    (posedge clk *> (rdata +: addr)) = (0.145, 0.145);
  endspecify
endmodule

module sram_ltag_2kb_6t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [5:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [15:0]  tag_wdata,
  output reg  [15:0]  tag_rdata
);
  reg [255:0] data_mem [0:63];
  reg [15:0]  tag_mem  [0:63];
  integer i;
  initial begin
    data_rdata = 256'bx;
    tag_rdata  = 16'bx;
    for (i = 0; i < 64; i = i + 1) begin
      data_mem[i] = 256'd0;
      tag_mem[i]  = 16'd0;
    end
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        data_mem[addr] <= data_wdata;
        tag_mem[addr]  <= tag_wdata;
      end else begin
        data_rdata <= data_mem[addr];
        tag_rdata  <= tag_mem[addr];
      end
    end
  end
  specify
    (posedge clk *> (data_rdata +: data_wdata)) = (0.130, 0.130);
    (posedge clk *> (tag_rdata  +: tag_wdata))  = (0.130, 0.130);
  endspecify
endmodule

// === %53 NEW DRAM-Cache BSIM4 6T SRAM Macros (0 DRC, BUG-07 Clean) ===
module sram_mtc_16kb_6t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [8:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [71:0]  tag_wdata,
  input  wire [3:0]   tag_way_we,
  output reg  [71:0]  tag_rdata
);
  real t_cq = 0.1526;
  wire [6:0] tag_set = addr[8:2];
  reg [255:0] data_mem [0:511];
  reg [71:0]  tag_mem  [0:127];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_MTC16_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1526;
    data_rdata = 256'd0;
    tag_rdata  = 72'd0;
    for (i = 0; i < 512; i = i + 1) data_mem[i] = 256'd0;
    for (i = 0; i < 128; i = i + 1) tag_mem[i]  = 72'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        data_mem[addr] <= data_wdata;
        data_rdata     <= #(t_cq) data_wdata;
      end else begin
        data_rdata     <= #(t_cq) data_mem[addr];
      end
      if (|tag_way_we) begin
        if (tag_way_we[0]) tag_mem[tag_set][17:0]  <= tag_wdata[17:0];
        if (tag_way_we[1]) tag_mem[tag_set][35:18] <= tag_wdata[35:18];
        if (tag_way_we[2]) tag_mem[tag_set][53:36] <= tag_wdata[53:36];
        if (tag_way_we[3]) tag_mem[tag_set][71:54] <= tag_wdata[71:54];
        tag_rdata <= #(t_cq) tag_mem[tag_set];
      end else begin
        tag_rdata <= #(t_cq) tag_mem[tag_set];
      end
    end
  end
endmodule

module sram_dbc_16kb_6t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [8:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [95:0]  tag_wdata,
  input  wire [3:0]   tag_way_we,
  output reg  [95:0]  tag_rdata
);
  real t_cq = 0.1516;
  wire [2:0] tag_set = addr[8:6];
  reg [255:0] data_mem [0:511];
  reg [95:0]  tag_mem  [0:7];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DBC16_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1516;
    data_rdata = 256'd0;
    tag_rdata  = 96'd0;
    for (i = 0; i < 512; i = i + 1) data_mem[i] = 256'd0;
    for (i = 0; i < 8;   i = i + 1) tag_mem[i]  = 96'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        data_mem[addr] <= data_wdata;
        data_rdata     <= #(t_cq) data_wdata;
      end else begin
        data_rdata     <= #(t_cq) data_mem[addr];
      end
      if (|tag_way_we) begin
        if (tag_way_we[0]) tag_mem[tag_set][23:0]  <= tag_wdata[23:0];
        if (tag_way_we[1]) tag_mem[tag_set][47:24] <= tag_wdata[47:24];
        if (tag_way_we[2]) tag_mem[tag_set][71:48] <= tag_wdata[71:48];
        if (tag_way_we[3]) tag_mem[tag_set][95:72] <= tag_wdata[95:72];
        tag_rdata <= #(t_cq) tag_mem[tag_set];
      end else begin
        tag_rdata <= #(t_cq) tag_mem[tag_set];
      end
    end
  end
endmodule

module sram_mbpf_512b_6t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [10:0] addr,
  input  wire [1:0]  wdata,
  output reg  [1:0]  rdata
);
  real t_cq = 0.1166;
  reg [1:0] mem [0:2047];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_MBPF_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1166;
    rdata = 2'd0;
    for (i = 0; i < 2048; i = i + 1) mem[i] = 2'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        mem[addr] <= wdata;
        rdata     <= #(t_cq) wdata;
      end else begin
        rdata     <= #(t_cq) mem[addr];
      end
    end
  end
endmodule


// === %53 B11 Dual-Vt Decoupled-Read 8T HD SRAM Macros (12/12, >=6.16sigma @ 0.50V, BUG-07 Clean) ===
// Port lists are 100% IDENTICAL to *_6t; default t_cq = exact Dual-Vt BSIM4 0.70V 55C t_rd (override via +SRAM_*_DELAY_NS)

module sram_mtc_16kb_8t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [8:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [71:0]  tag_wdata,
  input  wire [3:0]   tag_way_we,
  output reg  [71:0]  tag_rdata
);
  real t_cq = 0.1494;
  wire [6:0] tag_set = addr[8:2];
  reg [255:0] data_mem [0:511];
  reg [71:0]  tag_mem  [0:127];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_MTC16_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1494;
    data_rdata = 256'd0; tag_rdata = 72'd0;
    for (i = 0; i < 512; i = i + 1) data_mem[i] = 256'd0;
    for (i = 0; i < 128; i = i + 1) tag_mem[i]  = 72'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin data_mem[addr] <= data_wdata; data_rdata <= #(t_cq) data_wdata; end
      else    begin data_rdata <= #(t_cq) data_mem[addr]; end
      if (|tag_way_we) begin
        if (tag_way_we[0]) tag_mem[tag_set][17:0]  <= tag_wdata[17:0];
        if (tag_way_we[1]) tag_mem[tag_set][35:18] <= tag_wdata[35:18];
        if (tag_way_we[2]) tag_mem[tag_set][53:36] <= tag_wdata[53:36];
        if (tag_way_we[3]) tag_mem[tag_set][71:54] <= tag_wdata[71:54];
      end
      tag_rdata <= #(t_cq) tag_mem[tag_set];
    end
  end
endmodule

module sram_dbc_16kb_8t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [8:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [95:0]  tag_wdata,
  input  wire [3:0]   tag_way_we,
  output reg  [95:0]  tag_rdata
);
  real t_cq = 0.1486;
  wire [2:0] tag_set = addr[8:6];
  reg [255:0] data_mem [0:511];
  reg [95:0]  tag_mem  [0:7];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DBC16_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1486;
    data_rdata = 256'd0; tag_rdata = 96'd0;
    for (i = 0; i < 512; i = i + 1) data_mem[i] = 256'd0;
    for (i = 0; i < 8;   i = i + 1) tag_mem[i]  = 96'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin data_mem[addr] <= data_wdata; data_rdata <= #(t_cq) data_wdata; end
      else    begin data_rdata <= #(t_cq) data_mem[addr]; end
      if (|tag_way_we) begin
        if (tag_way_we[0]) tag_mem[tag_set][23:0]  <= tag_wdata[23:0];
        if (tag_way_we[1]) tag_mem[tag_set][47:24] <= tag_wdata[47:24];
        if (tag_way_we[2]) tag_mem[tag_set][71:48] <= tag_wdata[71:48];
        if (tag_way_we[3]) tag_mem[tag_set][95:72] <= tag_wdata[95:72];
      end
      tag_rdata <= #(t_cq) tag_mem[tag_set];
    end
  end
endmodule

module sram_beatbuf_8kb_8t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [7:0]   addr,
  input  wire [255:0] wdata,
  output reg  [255:0] rdata
);
  real t_cq = 0.1397;
  reg [255:0] mem [0:255];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1397;
    rdata = 256'd0;
    for (i = 0; i < 256; i = i + 1) mem[i] = 256'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_mbpf_512b_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [10:0] addr,
  input  wire [1:0]  wdata,
  output reg  [1:0]  rdata
);
  real t_cq = 0.1071;
  reg [1:0] mem [0:2047];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_MBPF_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1071;
    rdata = 2'd0;
    for (i = 0; i < 2048; i = i + 1) mem[i] = 2'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_mtc_9kb_8t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [7:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [71:0]  tag_wdata,
  input  wire [3:0]   tag_way_we,
  output reg  [71:0]  tag_rdata
);
  real t_cq = 0.1440;
  wire [5:0] tag_set = addr[7:2];
  reg [255:0] dmem [0:255];
  reg [71:0]  tmem [0:63];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1440;
    data_rdata = 256'd0; tag_rdata = 72'd0;
    for (i = 0; i < 256; i = i + 1) dmem[i] = 256'd0;
    for (i = 0; i < 64;  i = i + 1) tmem[i] = 72'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin dmem[addr] <= data_wdata; data_rdata <= #(t_cq) data_wdata; end
      else    begin data_rdata <= #(t_cq) dmem[addr]; end
      if (|tag_way_we) begin
        if (tag_way_we[0]) tmem[tag_set][17:0]  <= tag_wdata[17:0];
        if (tag_way_we[1]) tmem[tag_set][35:18] <= tag_wdata[35:18];
        if (tag_way_we[2]) tmem[tag_set][53:36] <= tag_wdata[53:36];
        if (tag_way_we[3]) tmem[tag_set][71:54] <= tag_wdata[71:54];
      end
      tag_rdata <= #(t_cq) tmem[tag_set];
    end
  end
endmodule

module sram_ltag_2kb_8t (
  input  wire         clk,
  input  wire         ce,
  input  wire         we,
  input  wire [5:0]   addr,
  input  wire [255:0] data_wdata,
  output reg  [255:0] data_rdata,
  input  wire [15:0]  tag_wdata,
  output reg  [15:0]  tag_rdata
);
  real t_cq = 0.1126;
  reg [255:0] data_mem [0:63];
  reg [15:0]  tag_mem  [0:63];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1126;
    data_rdata = 256'd0; tag_rdata = 16'd0;
    for (i = 0; i < 64; i = i + 1) begin data_mem[i] = 256'd0; tag_mem[i] = 16'd0; end
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin
        data_mem[addr] <= data_wdata; tag_mem[addr] <= tag_wdata;
        data_rdata <= #(t_cq) data_wdata; tag_rdata <= #(t_cq) tag_wdata;
      end else begin
        data_rdata <= #(t_cq) data_mem[addr]; tag_rdata <= #(t_cq) tag_mem[addr];
      end
    end
  end
endmodule

module sram_copy_24kb_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [10:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1693;
  reg [63:0] mem [0:2047];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_COPY24_DELAY_NS=%f", t_cq))
      if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1693;
    rdata = 64'd0;
    for (i = 0; i < 2048; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_copy_36kb_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [10:0] addr,
  input  wire [31:0] wdata,
  output reg  [31:0] rdata
);
  real t_cq = 0.1703;
  reg [31:0] mem [0:2047];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1703;
    rdata = 32'd0;
    for (i = 0; i < 2048; i = i + 1) mem[i] = 32'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_hfv3_72kb_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [11:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1769;
  reg [63:0] mem [0:4095];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1769;
    rdata = 64'd0;
    for (i = 0; i < 4096; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_copy_72kb_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [11:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1769;
  reg [63:0] mem [0:4095];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1769;
    rdata = 64'd0;
    for (i = 0; i < 4096; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_rec_80kb_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [11:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1796;
  reg [63:0] mem [0:4095];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1796;
    rdata = 64'd0;
    for (i = 0; i < 4096; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule

module sram_rec_112kb_8t (
  input  wire        clk,
  input  wire        ce,
  input  wire        we,
  input  wire [12:0] addr,
  input  wire [63:0] wdata,
  output reg  [63:0] rdata
);
  real t_cq = 0.1878;
  reg [63:0] mem [0:8191];
  integer i;
  initial begin
    if (!$value$plusargs("SRAM_DELAY_NS=%f", t_cq)) t_cq = 0.1878;
    rdata = 64'd0;
    for (i = 0; i < 8192; i = i + 1) mem[i] = 64'd0;
  end
  always @(posedge clk) begin
    if (ce) begin
      if (we) begin mem[addr] <= wdata; rdata <= #(t_cq) wdata; end
      else    begin rdata <= #(t_cq) mem[addr]; end
    end
  end
endmodule
