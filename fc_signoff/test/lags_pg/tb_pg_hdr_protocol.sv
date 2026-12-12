`timescale 1ps/1ps
module tb_pg_hdr_protocol;
  reg rst_n = 0, pg_req_sleep = 0;
  integer t_wake_ps = 3500, dly_ps = 600;
  wire island_asleep, iso_en, vvdd_ok;
  reg req_in = 0, ack_in = 0;
  reg [15:0] data_in = 0;
  wire ack_out, req_out;
  wire [15:0] data_out;
  reg sram_we = 0; reg [5:0] sram_addr = 0; reg [15:0] sram_wdata = 0; wire [15:0] sram_rdata;

  pg_protected_lags_island #(.W(16)) dut (
    .rst_n(rst_n), .pg_req_sleep(pg_req_sleep), .t_wake_ps(t_wake_ps), .dly_ps(dly_ps),
    .island_asleep(island_asleep), .iso_en(iso_en), .vvdd_ok(vvdd_ok),
    .req_in(req_in), .ack_out(ack_out), .data_in(data_in),
    .req_out(req_out), .ack_in(ack_in), .data_out(data_out),
    .sram_we(sram_we), .sram_addr(sram_addr), .sram_wdata(sram_wdata), .sram_rdata(sram_rdata)
  );

  integer pe_i, xe_i, ts_i, pe_o, xe_o, ts_o;
  lags_4phase_monitor #(.DATA_W(16), .NAME("PG_IN"))  u_mi (.rst_n(rst_n), .req(req_in),  .ack(ack_out), .data(data_in),  .proto_errs(pe_i), .x_errs(xe_i), .tokens_seen(ts_i));
  lags_4phase_monitor #(.DATA_W(16), .NAME("PG_OUT")) u_mo (.rst_n(rst_n), .req(req_out), .ack(ack_in),  .data(data_out), .proto_errs(pe_o), .x_errs(xe_o), .tokens_seen(ts_o));

  integer cyc, data_errs = 0, sram_errs = 0, iso_x_errs = 0, seed = 99;
  reg [15:0] gold_sram [0:63];
  reg [15:0] tok, exp_d;

  initial begin
    #2000; rst_n = 1; #2000;
    // Populate always-on SRAM8T with 64 words before sleep cycles
    for (cyc = 0; cyc < 64; cyc = cyc + 1) begin
      gold_sram[cyc] = 16'hA500 ^ (cyc * 16'h0137);
      sram_addr = cyc[5:0]; sram_wdata = gold_sram[cyc]; #100; sram_we = 1; #100; sram_we = 0; #100;
    end

    for (cyc = 0; cyc < 50; cyc = cyc + 1) begin
      // 1. Send 2 live LAGS tokens while awake
      tok = 16'h1000 + cyc[15:0];
      exp_d = tok + 16'h0101;
      data_in = tok; #100; req_in = 1;
      wait (ack_out === 1'b1 && req_out === 1'b1);
      if (data_out !== exp_d) data_errs = data_errs + 1;
      #100; req_in = 0; ack_in = 1;
      wait (ack_out === 1'b0 && req_out === 1'b0);
      #100; ack_in = 0; #100;

      // 2. Write a fresh word to always-on SRAM8T right before sleeping
      sram_addr = cyc[5:0];
      gold_sram[cyc % 64] = 16'h5A00 ^ (cyc * 16'h029B);
      sram_wdata = gold_sram[cyc % 64];
      #50; sram_we = 1; #50; sram_we = 0; #50;

      // 3. Enter PG_HDR_16F_CUST SLEEP (VVDD collapses -> switched internal state becomes X!)
      t_wake_ps = 2000 + ({$random(seed)} % 10000); // 2 ns .. 12 ns (0.70V..0.40V wake range!)
      dly_ps    = 300  + ({$random(seed)} % 1200);
      pg_req_sleep = 1'b1;
      wait (island_asleep === 1'b1 && vvdd_ok === 1'b0);
      #1000;
      // Verify ZERO X-propagation at isolated outputs while VVDD == 0!
      if (iso_en !== 1'b1 || ack_out !== 1'b0 || req_out !== 1'b0 || (^data_out === 1'bx))
        iso_x_errs = iso_x_errs + 1;

      // 4. Wake island back up via PG_HDR_16F_CUST
      pg_req_sleep = 1'b0;
      wait (island_asleep === 1'b0 && vvdd_ok === 1'b1 && iso_en === 1'b0);
      #200;

      // 5. Verify 100% always-on SRAM8T retention!
      sram_addr = cyc[5:0]; #50;
      if (sram_rdata !== gold_sram[cyc % 64]) sram_errs = sram_errs + 1;

      // 6. Send post-wake LAGS token immediately to prove clean resume (0 X, 0 deadlock!)
      tok = 16'h8000 + cyc[15:0];
      exp_d = tok + 16'h0101;
      data_in = tok; #100; req_in = 1;
      wait (ack_out === 1'b1 && req_out === 1'b1);
      if (data_out !== exp_d) data_errs = data_errs + 1;
      #100; req_in = 0; ack_in = 1;
      wait (ack_out === 1'b0 && req_out === 1'b0);
      #100; ack_in = 0; #100;
    end

    // Final full-array SRAM8T retention check across all 64 words
    for (cyc = 0; cyc < 64; cyc = cyc + 1) begin
      sram_addr = cyc[5:0]; #20;
      if (sram_rdata !== gold_sram[cyc]) sram_errs = sram_errs + 1;
    end

    $display("PG_HDR_RESULT sleep_wake_cycles=50 tokens=%0d data_errs=%0d sram_errs=%0d iso_x_errs=%0d proto_errs=%0d x_errs=%0d",
             ts_o, data_errs, sram_errs, iso_x_errs, (pe_i + pe_o), (xe_i + xe_o));
    $finish;
  end
endmodule
