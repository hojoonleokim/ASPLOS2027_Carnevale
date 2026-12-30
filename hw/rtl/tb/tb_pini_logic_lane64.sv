// Testbench of pini_logic_lane64 with the vectors of gen_pini_vectors.py.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/pini"
`endif
`define SIM_HALF_NS 5
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_pini_logic_lane64;
  localparam int N_VEC = 1984;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic        valid_i, flush_zero_i, phase_i, valid_o;
  logic [1:0]  op_i;
  logic [7:0]  imm8_i;
  logic [63:0] a_loc_i, b_loc_i, b_rem_i, rng_i, res_o;

  pini_logic_lane64 #(.FULL_CONFIG_A(1'b1)) dut (
    .clk(clk), .rst_n(rst_n),
    .valid_i(valid_i), .flush_zero_i(flush_zero_i),
    .op_i(op_i), .phase_i(phase_i), .imm8_i(imm8_i),
    .a_loc_i(a_loc_i), .b_loc_i(b_loc_i), .b_rem_i(b_rem_i), .rng_i(rng_i),
    .valid_o(valid_o), .res_o(res_o)
  );

  logic [271:0] stim_q [0:N_VEC-1];
  logic [63:0]  exp_q  [0:N_VEC-1];
  int errors = 0;

  initial begin
    $readmemh({`VEC_DIR, "/stim_pini_logic_lane64.hex"}, stim_q);
    $readmemh({`VEC_DIR, "/exp_pini_logic_lane64.hex"},  exp_q);

    valid_i = 1'b0; flush_zero_i = 1'b0; op_i = 2'd0; phase_i = 1'b0; imm8_i = 8'h0;
    a_loc_i = 64'h0; b_loc_i = 64'h0; b_rem_i = 64'h0; rng_i = 64'h0;
    repeat (4) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    for (int cyc = 0; cyc < N_VEC + 2; cyc++) begin
      @(negedge clk);
      if (cyc < N_VEC) begin
        valid_i      = 1'b1;
        flush_zero_i = 1'b0;
        op_i         = stim_q[cyc][269:268];
        phase_i      = stim_q[cyc][264];
        imm8_i       = stim_q[cyc][263:256];
        a_loc_i      = stim_q[cyc][255:192];
        b_loc_i      = stim_q[cyc][191:128];
        b_rem_i      = stim_q[cyc][127:64];
        rng_i        = stim_q[cyc][63:0];
      end else begin
        valid_i      = 1'b0;
        flush_zero_i = 1'b1;
      end

      @(posedge clk);
      #(`TB_SETTLE);

      if (cyc >= 2) begin
        int idx;
        idx = cyc - 2;
        if (valid_o !== 1'b1 || res_o !== exp_q[idx]) begin
          if (errors < 10)
            $display("  MISMATCH vec=%0d valid_o=%b got=%016x exp=%016x", idx, valid_o, res_o, exp_q[idx]);
          errors++;
        end
        if (stim_q[idx][269:268] == 2'd1 && res_o[63:32] !== 32'h0) begin
          if (errors < 10)
            $display("  MASKAND32 UPPER32 FAIL vec=%0d res=%016x", idx, res_o);
          errors++;
        end
      end
    end

    if (errors == 0)
      $display("[PASS] tb_pini_logic_lane64 : %0d vectors exact (0 mismatches)", N_VEC);
    else
      $display("[FAIL] tb_pini_logic_lane64 : %0d mismatches over %0d vectors", errors, N_VEC);
    $finish;
  end
endmodule
