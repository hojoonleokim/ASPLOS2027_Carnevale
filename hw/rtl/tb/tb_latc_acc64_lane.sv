// Testbench of latc_acc64_lane.
// req.memh: one record per cycle {en, chk, second, w[3], f[32], c[32]}.
// exp.memh: d for every record with chk = 1, TB_LAT edges later. d must hold while en = 0.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/latc"
`endif
`define SIM_HALF_NS 5

module tb_latc_acc64_lane;
  `include "params.svh"

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic        en, chk, second;
  logic [2:0]  w;
  logic [31:0] f, c, d;

  latc_acc64_lane dut (.clk(clk), .en(en), .f(f), .second(second), .w(w), .c(c), .d(d));

  logic [69:0] req  [TB_N_ENT];
  logic [31:0] expv [TB_N_EXP];
  int cyc = 0;
  int n_acc = 0, n_chk = 0, n_hold = 0, errors = 0;
  int acc_edge [TB_N_EXP];
  logic [31:0] d_prev;
  logic        en_prev, chk_prev;

  always @(posedge clk) cyc <= cyc + 1;

  always @(posedge clk) begin
    if (!rst) begin
      if (en_prev && chk_prev) begin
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
      end else if (!en_prev && n_chk > 0) begin
        n_hold++;
        if (d !== d_prev) begin
          errors++;
          if (errors <= 10) $display("  HOLD violated at edge %0d", cyc);
        end
      end
      d_prev   <= d;
      en_prev  <= en;
      chk_prev <= chk;
    end
  end

  initial begin
    $readmemh({`VEC_DIR, "/req.memh"}, req);
    $readmemh({`VEC_DIR, "/exp.memh"}, expv);
    {en, chk, second, w, f, c} = '0; en_prev = 1'b0; chk_prev = 1'b0; d_prev = '0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    for (int e = 0; e < TB_N_ENT; e++) begin
      @(negedge clk);
      {en, chk, second, w, f, c} = req[e];
      if (en && chk) begin acc_edge[n_acc] = cyc; n_acc++; end
    end
    @(negedge clk);
    en = 1'b0;
    repeat (TB_LAT + 20) @(negedge clk);
    if (n_acc != TB_N_EXP || n_chk != TB_N_EXP) begin
      errors++;
      $display("  count mismatch: acc %0d chk %0d exp %0d", n_acc, n_chk, TB_N_EXP);
    end
    if (errors == 0) $display("[PASS] %s : %0d words exact, latency %0d, %0d hold checks", `VEC_DIR, n_chk, TB_LAT, n_hold);
    else             $display("[FAIL] %s : %0d mismatches", `VEC_DIR, errors);
    $finish;
  end

  initial begin
    #(8.0 * TB_N_CYC * `SIM_HALF_NS);
    $display("[FAIL] TIMEOUT %s", `VEC_DIR);
    $finish;
  end
endmodule
