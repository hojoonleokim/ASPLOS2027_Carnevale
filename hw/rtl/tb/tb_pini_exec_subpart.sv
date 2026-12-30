// Testbench of pini_exec_subpart: all lanes busy in every cycle, then the stall of a P1 right after its P0.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/pini"
`endif
`define SIM_HALF_NS 5
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_pini_exec_subpart;
  localparam int N_LOGIC = 1984;
  localparam int N_ARITH = 1760;
  localparam int N_CYC   = 1200;

  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic             lg_valid_i, lg_phase_i, lg_slice_i, lg_ready_o;
  logic [15:0]      lg_active_mask_i, lg_valid_o;
  logic [1:0]       lg_op_i;
  logic [7:0]       lg_imm8_i;
  logic [3:0]       lg_warp_id_i;
  logic [16*64-1:0] lg_a_loc_i, lg_b_loc_i, lg_b_rem_i, lg_rng_i, lg_res_o;

  logic             ar_valid_i, ar_phase_i, ar_exp_rng_i, ar_ready_o;
  logic [3:0]       ar_active_mask_i, ar_valid_o, ar_warp_id_i;
  logic [1:0]       ar_op_i;
  logic [5:0]       ar_k_i;
  logic [2:0]       ar_slice_i;
  logic [4*64-1:0]  ar_a_loc_i, ar_b_loc_i, ar_b_rem_i, ar_rs_i, ar_res_o;
  logic [4*32-1:0]  ar_rw_i, ar_rhi_i, ar_rlo_i;

  pini_exec_subpart #(.FULL_CONFIG_A(1'b1), .OPT_DUAL_RAND_MUL(1'b0)) dut (
    .clk(clk), .rst_n(rst_n),
    .lg_valid_i(lg_valid_i), .lg_active_mask_i(lg_active_mask_i),
    .lg_op_i(lg_op_i), .lg_phase_i(lg_phase_i), .lg_imm8_i(lg_imm8_i),
    .lg_slice_i(lg_slice_i), .lg_warp_id_i(lg_warp_id_i),
    .lg_a_loc_i(lg_a_loc_i), .lg_b_loc_i(lg_b_loc_i), .lg_b_rem_i(lg_b_rem_i), .lg_rng_i(lg_rng_i),
    .lg_ready_o(lg_ready_o), .lg_valid_o(lg_valid_o), .lg_res_o(lg_res_o),
    .ar_valid_i(ar_valid_i), .ar_active_mask_i(ar_active_mask_i),
    .ar_op_i(ar_op_i), .ar_phase_i(ar_phase_i), .ar_exp_rng_i(ar_exp_rng_i),
    .ar_k_i(ar_k_i), .ar_slice_i(ar_slice_i), .ar_warp_id_i(ar_warp_id_i),
    .ar_a_loc_i(ar_a_loc_i), .ar_b_loc_i(ar_b_loc_i), .ar_b_rem_i(ar_b_rem_i),
    .ar_rw_i(ar_rw_i), .ar_rhi_i(ar_rhi_i), .ar_rlo_i(ar_rlo_i), .ar_rs_i(ar_rs_i),
    .ar_ready_o(ar_ready_o), .ar_valid_o(ar_valid_o), .ar_res_o(ar_res_o)
  );

  logic [271:0] lg_all [0:N_LOGIC-1];
  logic [63:0]  lg_exp_all [0:N_LOGIC-1];
  logic [303:0] ar_all [0:N_ARITH-1];
  logic [63:0]  ar_exp_all [0:N_ARITH-1];

  // expected results: 3 stages (logic), 4 stages (arithmetic)
  logic             lg_exp_v_q [0:2];
  logic [16*64-1:0] lg_exp_d_q [0:2];
  logic             ar_exp_v_q [0:3];
  logic [4*64-1:0]  ar_exp_d_q [0:3];

  int errors = 0;
  int lg_checked = 0, ar_checked = 0;

  initial begin
    $readmemh({`VEC_DIR, "/stim_pini_logic_lane64.hex"}, lg_all);
    $readmemh({`VEC_DIR, "/exp_pini_logic_lane64.hex"},  lg_exp_all);
    $readmemh({`VEC_DIR, "/stim_pini_arith_lane64.hex"}, ar_all);
    $readmemh({`VEC_DIR, "/exp_pini_arith_lane64.hex"},  ar_exp_all);

    lg_valid_i = 0; lg_active_mask_i = 16'hFFFF; lg_op_i = 0; lg_phase_i = 0; lg_imm8_i = 0;
    lg_slice_i = 0; lg_warp_id_i = 0; lg_a_loc_i = '0; lg_b_loc_i = '0; lg_b_rem_i = '0; lg_rng_i = '0;
    ar_valid_i = 0; ar_active_mask_i = 4'hF; ar_op_i = 0; ar_phase_i = 0; ar_exp_rng_i = 0;
    ar_k_i = 0; ar_slice_i = 0; ar_warp_id_i = 0; ar_a_loc_i = '0; ar_b_loc_i = '0; ar_b_rem_i = '0;
    ar_rw_i = '0; ar_rhi_i = '0; ar_rlo_i = '0; ar_rs_i = '0;
    for (int s = 0; s < 3; s++) begin lg_exp_v_q[s] = 0; lg_exp_d_q[s] = '0; end
    for (int s = 0; s < 4; s++) begin ar_exp_v_q[s] = 0; ar_exp_d_q[s] = '0; end

    repeat (4) @(posedge clk);
    @(negedge clk);
    rst_n = 1'b1;
    @(posedge clk);

    // full rate; the slices alternate, so that no P1 has to wait
    // all lanes of an issue get vectors with the same operation, phase and immediate
    for (int cyc = 0; cyc < N_CYC + 5; cyc++) begin
      logic [16*64-1:0] cur_lg_exp;
      logic [4*64-1:0]  cur_ar_exp;
      bit issue;
      int base_l, base_a;

      @(negedge clk);
      issue = (cyc < N_CYC);

      if (issue) begin
        // one operation per warp (2 slices)
        base_l = (cyc / 2) % N_LOGIC;
        lg_valid_i       = 1'b1;
        lg_active_mask_i = 16'hFFFF;
        lg_op_i          = lg_all[base_l][269:268];
        lg_phase_i       = lg_all[base_l][264];
        lg_imm8_i        = lg_all[base_l][263:256];
        lg_slice_i       = cyc[0];
        lg_warp_id_i     = 4'((cyc / 4) & 15);
        for (int ln = 0; ln < 16; ln++) begin
          int pick;
          pick = base_l;
          for (int off = 0; off < 16; off++) begin
            int cand;
            cand = ((cyc / 2) + ln + off + (cyc[0] ? 7 : 0)) % N_LOGIC;
            if (lg_all[cand][269:256] == lg_all[base_l][269:256]) begin pick = cand; break; end
          end
          lg_a_loc_i[ln*64 +: 64] = lg_all[pick][255:192];
          lg_b_loc_i[ln*64 +: 64] = lg_all[pick][191:128];
          lg_b_rem_i[ln*64 +: 64] = lg_all[pick][127:64];
          lg_rng_i[ln*64 +: 64]   = lg_all[pick][63:0];
          cur_lg_exp[ln*64 +: 64] = lg_exp_all[pick];
        end
      end else begin
        lg_valid_i = 1'b0;
        cur_lg_exp = '0;
      end

      if (issue) begin
        base_a = (cyc / 8) % N_ARITH;
        ar_valid_i       = 1'b1;
        ar_active_mask_i = 4'hF;
        ar_op_i          = ar_all[base_a][301:300];
        ar_phase_i       = ar_all[base_a][296];
        ar_exp_rng_i     = ar_all[base_a][297];
        ar_k_i           = ar_all[base_a][293:288];
        ar_slice_i       = cyc[2:0];
        ar_warp_id_i     = 4'((cyc / 16) & 15);
        for (int ln = 0; ln < 4; ln++) begin
          int pick;
          pick = base_a;
          for (int off = 0; off < 32; off++) begin
            int cand;
            cand = (base_a + ln * 3 + cyc[2:0] + off) % N_ARITH;
            if (ar_all[cand][301:288] == ar_all[base_a][301:288]) begin pick = cand; break; end
          end
          ar_a_loc_i[ln*64 +: 64] = ar_all[pick][287:224];
          ar_b_loc_i[ln*64 +: 64] = ar_all[pick][223:160];
          ar_b_rem_i[ln*64 +: 64] = ar_all[pick][159:96];
          ar_rw_i[ln*32 +: 32]    = ar_all[pick][95:64];
          ar_rhi_i[ln*32 +: 32]   = ar_all[pick][63:32];
          ar_rlo_i[ln*32 +: 32]   = ar_all[pick][31:0];
          ar_rs_i[ln*64 +: 64]    = 64'h0;
          cur_ar_exp[ln*64 +: 64] = ar_exp_all[pick];
        end
      end else begin
        ar_valid_i = 1'b0;
        cur_ar_exp = '0;
      end

      #(`TB_SETTLE);
      if (issue && !lg_ready_o) begin errors++; $display("  UNEXPECTED lg_ready_o=0 at cyc=%0d", cyc); end
      if (issue && !ar_ready_o) begin errors++; $display("  UNEXPECTED ar_ready_o=0 at cyc=%0d", cyc); end

      @(posedge clk);
      #(`TB_SETTLE);
      if (lg_exp_v_q[1]) begin
        if (lg_valid_o !== 16'hFFFF || lg_res_o !== lg_exp_d_q[1]) begin
          if (errors < 10) $display("  LOGIC SUBPART MISMATCH cyc=%0d v=%h", cyc, lg_valid_o);
          errors++;
        end
        lg_checked += 16;
      end
      if (ar_exp_v_q[2]) begin
        if (ar_valid_o !== 4'hF || ar_res_o !== ar_exp_d_q[2]) begin
          if (errors < 10) $display("  ARITH SUBPART MISMATCH cyc=%0d v=%h", cyc, ar_valid_o);
          errors++;
        end
        ar_checked += 4;
      end
      lg_exp_v_q[2] = lg_exp_v_q[1]; lg_exp_d_q[2] = lg_exp_d_q[1];
      lg_exp_v_q[1] = lg_exp_v_q[0]; lg_exp_d_q[1] = lg_exp_d_q[0];
      lg_exp_v_q[0] = issue;         lg_exp_d_q[0] = cur_lg_exp;
      ar_exp_v_q[3] = ar_exp_v_q[2]; ar_exp_d_q[3] = ar_exp_d_q[2];
      ar_exp_v_q[2] = ar_exp_v_q[1]; ar_exp_d_q[2] = ar_exp_d_q[1];
      ar_exp_v_q[1] = ar_exp_v_q[0]; ar_exp_d_q[1] = ar_exp_d_q[0];
      ar_exp_v_q[0] = issue;         ar_exp_d_q[0] = cur_ar_exp;
    end

    // P1 right after its P0
    @(negedge clk);
    lg_valid_i = 1'b1; lg_phase_i = 1'b0; lg_warp_id_i = 4'd5; lg_slice_i = 1'b0;
    ar_valid_i = 1'b1; ar_phase_i = 1'b0; ar_warp_id_i = 4'd5; ar_slice_i = 3'd2;
    @(posedge clk);
    @(negedge clk);
    lg_phase_i = 1'b1; ar_phase_i = 1'b1;
    #(`TB_SETTLE);
    if (lg_ready_o !== 1'b0 || ar_ready_o !== 1'b0) begin
      errors++;
      $display("  P1 right after its P0: expected ready=0, got lg=%b ar=%b", lg_ready_o, ar_ready_o);
    end
    @(posedge clk);
    #(`TB_SETTLE);
    if (lg_ready_o !== 1'b1 || ar_ready_o !== 1'b1) begin
      errors++;
      $display("  P1 one cycle later: expected ready=1, got lg=%b ar=%b", lg_ready_o, ar_ready_o);
    end
    @(negedge clk); lg_valid_i = 1'b0; ar_valid_i = 1'b0;
    repeat (5) @(posedge clk);

    if (errors == 0)
      $display("[PASS] tb_pini_exec_subpart : %0d logic + %0d arith lane results exact, P1 stall OK",
               lg_checked, ar_checked);
    else
      $display("[FAIL] tb_pini_exec_subpart : %0d errors", errors);
    $finish;
  end
endmodule
