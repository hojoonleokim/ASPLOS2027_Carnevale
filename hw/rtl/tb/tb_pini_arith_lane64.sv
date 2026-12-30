// Testbench of pini_arith_lane64 with the vectors of gen_pini_vectors.py.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/pini"
`endif
`define SIM_HALF_NS 5
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_pini_arith_lane64;
  localparam int N_VEC = 1760;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic        valid_i, flush_zero_i, phase_i, exp_rng_i, valid_o;
  logic [1:0]  op_i;
  logic [5:0]  k_i;
  logic [63:0] a_loc_i, b_loc_i, b_rem_i, res_o;
  logic [31:0] rw_i, rng_hi_i, rng_lo_i;

  pini_arith_lane64 #(.OPT_DUAL_RAND_MUL(1'b0)) dut (
    .clk(clk), .rst_n(rst_n),
    .valid_i(valid_i), .flush_zero_i(flush_zero_i),
    .op_i(op_i), .phase_i(phase_i), .exp_rng_i(exp_rng_i), .k_i(k_i),
    .a_loc_i(a_loc_i), .b_loc_i(b_loc_i), .b_rem_i(b_rem_i),
    .rw_i(rw_i), .rng_hi_i(rng_hi_i), .rng_lo_i(rng_lo_i), .rng_s_i({rng_lo_i, rng_hi_i}),
    .valid_o(valid_o), .res_o(res_o)
  );

  logic [303:0] stim [0:N_VEC-1];
  logic [63:0]  expv [0:N_VEC-1];
  int errors = 0;

  initial begin
    $readmemh({`VEC_DIR, "/stim_pini_arith_lane64.hex"}, stim);
    $readmemh({`VEC_DIR, "/exp_pini_arith_lane64.hex"},  expv);

    valid_i = 1'b0; flush_zero_i = 1'b0; op_i = 2'd0; phase_i = 1'b0; exp_rng_i = 1'b0; k_i = 6'd0;
    a_loc_i = 64'h0; b_loc_i = 64'h0; b_rem_i = 64'h0;
    rw_i = 32'h0; rng_hi_i = 32'h0; rng_lo_i = 32'h0;
    repeat (4) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    for (int cyc = 0; cyc < N_VEC + 3; cyc++) begin
      @(negedge clk);
      if (cyc < N_VEC) begin
        valid_i      = 1'b1;
        flush_zero_i = 1'b0;
        op_i         = stim[cyc][301:300];
        phase_i      = stim[cyc][296];
        exp_rng_i    = stim[cyc][297];
        k_i          = stim[cyc][293:288];
        a_loc_i      = stim[cyc][287:224];
        b_loc_i      = stim[cyc][223:160];
        b_rem_i      = stim[cyc][159:96];
        rw_i         = stim[cyc][95:64];
        rng_hi_i     = stim[cyc][63:32];
        rng_lo_i     = stim[cyc][31:0];
      end else begin
        valid_i      = 1'b0;
        flush_zero_i = 1'b1;
      end

      @(posedge clk);
      #(`TB_SETTLE);

      if (cyc >= 3) begin
        int idx;
        idx = cyc - 3;
        if (valid_o !== 1'b1 || res_o !== expv[idx]) begin
          if (errors < 10)
            $display("  MISMATCH vec=%0d op=%0d valid_o=%b got=%016x exp=%016x",
                     idx, stim[idx][301:300], valid_o, res_o, expv[idx]);
          errors++;
        end
      end
    end

    if (errors == 0)
      $display("[PASS] tb_pini_arith_lane64 : %0d vectors exact (0 mismatches)", N_VEC);
    else
      $display("[FAIL] tb_pini_arith_lane64 : %0d mismatches over %0d vectors", errors, N_VEC);
    $finish;
  end
endmodule
