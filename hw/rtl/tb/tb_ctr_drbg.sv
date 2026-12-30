// Testbench of ctr_drbg_central with NIST CAVP vectors (AES-128, no derivation function).
// script.memh: commands {op[4], addl_valid, cmp, pad[2], nblocks[16], es[256], addl[256], reseed_counter[48]} with
// op 0 INSTANTIATE, 1 RESEED, 2 GENERATE, 3 end of a CAVP count; exp.memh: the output blocks of every GENERATE with cmp = 1.
// Checks blocks, out_last, reseed_counter, and the commands that must be rejected. out_ready is throttled.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/drbg"
`endif
`define SIM_HALF_NS 5
// delay from a clock edge to the sampling of combinational outputs
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_ctr_drbg;
  `include "params.svh"

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic         cmd_valid, cmd_ready, es_valid, es_ready, addl_valid;
  logic [1:0]   cmd_op;
  logic [15:0]  cmd_nblocks;
  logic [255:0] es_data, addl_data;
  logic         out_valid, out_ready, out_last, instantiated, busy, reseed_required, cmd_error;
  logic [127:0] out_block;
  logic [47:0]  reseed_counter;

  ctr_drbg_central #(.SBOX_IMPL(TB_SBOX_IMPL), .RESEED_INTERVAL_LOG2(TB_RESEED_LOG2)) dut (
    .clk(clk), .rst(rst),
    .cmd_valid(cmd_valid), .cmd_ready(cmd_ready), .cmd_op(cmd_op), .cmd_nblocks(cmd_nblocks),
    .es_data(es_data), .es_valid(es_valid), .es_ready(es_ready),
    .addl_data(addl_data), .addl_valid(addl_valid),
    .out_valid(out_valid), .out_ready(out_ready), .out_block(out_block), .out_last(out_last),
    .instantiated(instantiated), .busy(busy), .reseed_required(reseed_required),
    .reseed_counter(reseed_counter), .cmd_error(cmd_error)
  );

  logic [583:0] script [TB_N_SCRIPT];
  logic [127:0] expv   [TB_N_EXP];

  int errors = 0;
  int ep = 0;              // next expected block
  int n_out = 0;           // output blocks
  int n_out_cmd = 0;       // output blocks of the current command
  int cmp_cur = 0;         // 1: compare the blocks of the current command
  int nblk_cur = 0;
  int n_cmds = 0, n_counts = 0;
  int error_pulses = 0;
  int allow_cmd_error = 0;
  int cyc = 0;

  always @(posedge clk) cyc <= cyc + 1;

  always @(negedge clk) out_ready = ((cyc % 4) != 1);

  // output blocks
  always @(posedge clk) begin
    if (!rst && cmd_error) begin
      if (allow_cmd_error) error_pulses++;
      else begin
        errors++;
        if (errors <= 10) $display("  unexpected cmd_error");
      end
    end
    if (!rst && out_valid && out_ready) begin
      if (cmp_cur) begin
        if (ep < TB_N_EXP) begin
          if (out_block !== expv[ep]) begin
            errors++;
            if (errors <= 10) $display("  MISMATCH block %0d: got %h exp %h", ep, out_block, expv[ep]);
          end
        end else begin
          errors++;
          if (errors <= 10) $display("  EXTRA compared block %0d", ep);
        end
        ep++;
      end
      if (out_last !== (n_out_cmd + 1 == nblk_cur)) begin
        errors++;
        if (errors <= 10) $display("  out_last wrong on block %0d of %0d", n_out_cmd, nblk_cur);
      end
      n_out_cmd++;
      n_out++;
    end
  end

  task automatic do_cmd(input logic [583:0] e);
    logic [3:0] op;
    op = e[583:580];
    @(negedge clk);
    cmd_valid   = 1'b1;
    cmd_op      = op[1:0];
    cmd_nblocks = e[575:560];
    addl_data   = e[303:48];
    addl_valid  = e[579];
    cmp_cur     = e[578];
    nblk_cur    = e[575:560];
    n_out_cmd   = 0;
    #(`TB_SETTLE);
    while (!cmd_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    cmd_valid = 1'b0;
    if (op == 4'd0 || op == 4'd1) begin
      es_valid = 1'b1;
      es_data  = e[559:304];
      #(`TB_SETTLE);
      while (!es_ready) begin @(negedge clk); #(`TB_SETTLE); end
      @(negedge clk);
      es_valid = 1'b0;
    end
    #(`TB_SETTLE);
    while (busy) begin @(negedge clk); #(`TB_SETTLE); end
    if (reseed_counter !== e[47:0]) begin
      errors++;
      if (errors <= 10) $display("  reseed_counter after cmd %0d (op %0d): got %0d exp %0d", n_cmds, op, reseed_counter, e[47:0]);
    end
    if (op == 4'd2 && n_out_cmd !== nblk_cur) begin
      errors++;
      if (errors <= 10) $display("  GENERATE cmd %0d delivered %0d blocks, exp %0d", n_cmds, n_out_cmd, nblk_cur);
    end
    if (!instantiated) begin
      errors++;
      if (errors <= 10) $display("  not instantiated after cmd %0d", n_cmds);
    end
    n_cmds++;
  endtask

  task automatic check_oversize;
    logic [47:0] rc_before;
    int err_before;
    rc_before = reseed_counter;
    err_before = error_pulses;
    allow_cmd_error = 1;
    @(negedge clk);
    cmd_valid = 1'b1;
    cmd_op = 2'd2;
    cmd_nblocks = 16'd4097;
    addl_valid = 1'b0;
    #(`TB_SETTLE);
    while (!cmd_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    cmd_valid = 1'b0;
    repeat (2) @(posedge clk);
    if (error_pulses != err_before + 1 || busy || reseed_counter != rc_before) begin
      errors++;
      $display("  oversized GENERATE was not rejected atomically");
    end
    allow_cmd_error = 0;
  endtask

  // rejected commands
  task automatic check_reseed_before_inst;
    int err_before;
    err_before = error_pulses;
    allow_cmd_error = 1;
    @(negedge clk);
    cmd_valid = 1'b1;
    cmd_op = 2'd1;                          // RESEED before INSTANTIATE
    cmd_nblocks = '0;
    addl_valid = 1'b0;
    #(`TB_SETTLE);
    while (!cmd_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    cmd_valid = 1'b0;
    repeat (2) @(posedge clk);
    if (error_pulses != err_before + 1 || busy || instantiated) begin
      errors++;
      $display("  reseed-before-instantiate was not rejected");
    end
    allow_cmd_error = 0;
  endtask

  task automatic check_bad_opcode;
    logic [47:0] rc_before;
    int err_before;
    rc_before = reseed_counter;
    err_before = error_pulses;
    allow_cmd_error = 1;
    @(negedge clk);
    cmd_valid = 1'b1;
    cmd_op = 2'd3;                          // undefined command
    cmd_nblocks = 16'd1;
    addl_valid = 1'b0;
    #(`TB_SETTLE);
    while (!cmd_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    cmd_valid = 1'b0;
    repeat (2) @(posedge clk);
    if (error_pulses != err_before + 1 || busy || reseed_counter != rc_before) begin
      errors++;
      $display("  undefined opcode was not rejected atomically");
    end
    allow_cmd_error = 0;
  endtask

  task automatic check_gen_when_reseed_required;
    logic [47:0] rc_before;
    int err_before;
    rc_before = reseed_counter;
    err_before = error_pulses;
    allow_cmd_error = 1;
    force dut.rc_q = 48'h1_0000_0001;       // above the reseed interval
    @(negedge clk);
    #(`TB_SETTLE);
    if (!reseed_required) begin
      errors++;
      $display("  forced rc did not raise reseed_required");
    end
    cmd_valid = 1'b1;
    cmd_op = 2'd2;                          // GENERATE
    cmd_nblocks = 16'd1;
    addl_valid = 1'b0;
    #(`TB_SETTLE);
    while (!cmd_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    cmd_valid = 1'b0;
    repeat (2) @(posedge clk);
    if (error_pulses != err_before + 1 || busy) begin
      errors++;
      $display("  GENERATE past the reseed interval was not rejected");
    end
    // restore the counter before the release
    force dut.rc_q = rc_before;
    @(negedge clk);
    release dut.rc_q;
    #(`TB_SETTLE);
    if (reseed_counter != rc_before || reseed_required) begin
      errors++;
      $display("  rc_q disturbed by the rejected GENERATE");
    end
    allow_cmd_error = 0;
  endtask

  initial begin
    $readmemh({`VEC_DIR, "/script.memh"}, script);
    $readmemh({`VEC_DIR, "/exp.memh"}, expv);
    cmd_valid = 1'b0; cmd_op = '0; cmd_nblocks = '0; es_valid = 1'b0; es_data = '0;
    addl_data = '0; addl_valid = 1'b0; out_ready = 1'b1;

    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    // status after reset
    #(`TB_SETTLE);
    if (instantiated !== 1'b0 || busy !== 1'b0 || reseed_counter !== 48'd0) begin
      errors++;
      $display("  bad reset status");
    end
    check_reseed_before_inst();
    check_bad_opcode();

    for (int i = 0; i < TB_N_SCRIPT; i++) begin
      if (script[i][583:580] == 4'd3) n_counts++;
      else do_cmd(script[i]);
    end
    check_oversize();
    check_gen_when_reseed_required();
    repeat (20) @(posedge clk);

    if (ep !== TB_N_EXP) begin
      $display("  compared-block count mismatch: got %0d exp %0d", ep, TB_N_EXP);
      errors++;
    end
    if (n_counts !== TB_N_COUNTS) begin
      $display("  COUNT marker mismatch: got %0d exp %0d", n_counts, TB_N_COUNTS);
      errors++;
    end
    $display("  %0d commands, %0d CAVP COUNTs (+1 extra), %0d output blocks, %0d compared, %0d cycles",
             n_cmds, TB_N_COUNTS - 1, n_out, ep, cyc);

    if (errors == 0)
      $display("[PASS] %s : CTR_DRBG AES-128 no-df, %0d CAVP COUNTs (no_reseed + pr_false), %0d ReturnedBits blocks exact, reseed_counter tracked",
               `VEC_DIR, TB_N_COUNTS - 1, ep);
    else
      $display("[FAIL] %s : %0d mismatches", `VEC_DIR, errors);
    $finish;
  end

  initial begin
    #20000000;
    $display("[FAIL] TIMEOUT %s", `VEC_DIR);
    $finish;
  end
endmodule
