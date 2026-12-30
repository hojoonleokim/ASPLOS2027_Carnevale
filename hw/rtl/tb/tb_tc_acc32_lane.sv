// Testbench of tc_acc32_lane.
// req.memh: one record per cycle {en, f[32], c[32]}; exp.memh: c + f for every record with en = 1.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/acc32"
`endif
`define SIM_HALF_NS 5

module tb_tc_acc32_lane;
  `include "params.svh"

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic        en;
  logic [31:0] f, c, d;

  tc_acc32_lane dut (.clk(clk), .en(en), .f(f), .c(c), .d(d));

  logic [64:0] req  [TB_N_ENT];
  logic [31:0] expv [TB_N_EXP];
  int cyc = 0;
  int n_acc = 0, n_chk = 0, errors = 0;
  int acc_edge [TB_N_EXP];
  logic [31:0] d_prev;
  logic        en_prev;

  always @(posedge clk) cyc <= cyc + 1;

  always @(posedge clk) begin
    if (!rst) begin
      if (en_prev) begin
        if (n_chk < TB_N_EXP) begin
          if (d !== expv[n_chk]) begin
            errors++;
            if (errors <= 10) $display("  MISMATCH %0d: got %h exp %h", n_chk, d, expv[n_chk]);
          end
          if (cyc - acc_edge[n_chk] != TB_LAT) begin
            errors++;
            if (errors <= 10) $display("  LATENCY %0d: %0d (exp %0d)", n_chk, cyc - acc_edge[n_chk], TB_LAT);
          end
        end
        n_chk++;
      end else if (n_chk > 0 && d !== d_prev) begin
        errors++;
        if (errors <= 10) $display("  HOLD violated at edge %0d", cyc);
      end
      d_prev  <= d;
      en_prev <= en;
    end
  end

  initial begin
    $readmemh({`VEC_DIR, "/req.memh"}, req);
    $readmemh({`VEC_DIR, "/exp.memh"}, expv);
    en = 1'b0; f = '0; c = '0; en_prev = 1'b0; d_prev = '0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    for (int e = 0; e < TB_N_ENT; e++) begin
      @(negedge clk);
      en = req[e][64]; f = req[e][63:32]; c = req[e][31:0];
      if (en) begin acc_edge[n_acc] = cyc; n_acc++; end
    end
    @(negedge clk);
    en = 1'b0;
    repeat (TB_LAT + 20) @(posedge clk);
    if (n_acc != TB_N_EXP || n_chk != TB_N_EXP) begin
      errors++;
      $display("  count mismatch: acc %0d chk %0d exp %0d", n_acc, n_chk, TB_N_EXP);
    end
    if (errors == 0) $display("[PASS] %s : %0d INT32 accumulates exact, latency %0d", `VEC_DIR, n_chk, TB_LAT);
    else             $display("[FAIL] %s : %0d mismatches", `VEC_DIR, errors);
    $finish;
  end

  initial begin
    #(8.0 * TB_N_CYC * `SIM_HALF_NS);
    $display("[FAIL] TIMEOUT %s", `VEC_DIR);
    $finish;
  end
endmodule
