// Testbench of pini_rng_latch_ctrl.
`timescale 1ns/1ps
`define SIM_HALF_NS 5
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_pini_rng_latch_ctrl;
  logic clk = 1'b0;
  logic rst_n = 1'b0;
  always #(`SIM_HALF_NS) clk = ~clk;

  function automatic logic [63:0] h64(input logic [63:0] x);
    logic [63:0] z;
    z = x + 64'h9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) * 64'hBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) * 64'h94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
  endfunction

  logic          lg_req_valid_i, lg_phase_i, lg_span32_i, lg_slice_i, lg_rng_ready_o;
  logic [3:0]    lg_warp_id_i, ar_warp_id_i, fifo_rd_qwords_o;
  logic [16*64-1:0] lg_rng_lanes_o;
  logic          ar_req_valid_i, ar_phase_i, ar_exp_rng_i, ar_rng_ready_o;
  logic [1:0]    ar_op_i;
  logic [2:0]    ar_slice_i;
  logic [4*32-1:0] ar_rw_lanes_o, ar_rhi_lanes_o, ar_rlo_lanes_o;
  logic [4*64-1:0] ar_rs_lanes_o;
  logic          fifo_rd_en_o, fifo_rd_ready_i, err_p0, err_p1;
  logic [1023:0] fifo_rd_data_i;

  pini_rng_latch_ctrl dut (
    .clk(clk), .rst_n(rst_n),
    .lg_req_valid_i(lg_req_valid_i), .lg_phase_i(lg_phase_i), .lg_span32_i(lg_span32_i),
    .lg_slice_i(lg_slice_i), .lg_warp_id_i(lg_warp_id_i), .lg_pair_id_i(1'b0),
    .lg_rng_ready_o(lg_rng_ready_o), .lg_rng_lanes_o(lg_rng_lanes_o),
    .ar_req_valid_i(ar_req_valid_i), .ar_phase_i(ar_phase_i), .ar_op_i(ar_op_i),
    .ar_exp_rng_i(ar_exp_rng_i), .ar_slice_i(ar_slice_i), .ar_warp_id_i(ar_warp_id_i), .ar_pair_id_i(1'b0),
    .ar_rng_ready_o(ar_rng_ready_o), .ar_rw_lanes_o(ar_rw_lanes_o), .ar_rhi_lanes_o(ar_rhi_lanes_o),
    .ar_rlo_lanes_o(ar_rlo_lanes_o), .ar_rs_lanes_o(ar_rs_lanes_o),
    .fifo_rd_en_o(fifo_rd_en_o), .fifo_rd_qwords_o(fifo_rd_qwords_o),
    .fifo_rd_ready_i(fifo_rd_ready_i), .fifo_rd_data_i(fifo_rd_data_i),
    .err_illegal_p0_reentry_o(err_p0), .err_unmatched_p1_o(err_p1)
  );

  int errors = 0, checks = 0;

  initial begin
    lg_req_valid_i = 0; lg_phase_i = 0; lg_span32_i = 0; lg_slice_i = 0; lg_warp_id_i = 0;
    ar_req_valid_i = 0; ar_phase_i = 0; ar_op_i = 0; ar_exp_rng_i = 0; ar_slice_i = 0; ar_warp_id_i = 0;
    fifo_rd_ready_i = 1'b1; fifo_rd_data_i = '0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst_n = 1'b1;

    // P0 and P1 of the logic and arithmetic lanes in turn
    for (int it = 0; it < 200; it++) begin
      logic [1023:0] lg_saved [0:1];
      logic [4*32-1:0] ar_rlo_s [0:7], ar_rhi_s [0:7], ar_rw_s [0:7];
      logic [3:0] wl, wa;
      wl = 4'(it & 15);
      wa = 4'((it + 3) & 15);

      // logic P0
      for (int sl = 0; sl < 2; sl++) begin
        @(negedge clk);
        for (int k = 0; k < 16; k++) fifo_rd_data_i[k*64 +: 64] = h64(64'(it*1000 + sl*64 + k));
        lg_req_valid_i = 1'b1; lg_phase_i = 1'b0; lg_span32_i = it[0]; lg_slice_i = sl[0]; lg_warp_id_i = wl;
        ar_req_valid_i = 1'b0;
        #(`TB_SETTLE);
        if (!lg_rng_ready_o || !fifo_rd_en_o || err_p0 || err_p1) errors++;
        lg_saved[sl] = lg_rng_lanes_o;
        @(posedge clk);
      end
      // arithmetic P0 and logic P1
      for (int sl = 0; sl < 8; sl++) begin
        @(negedge clk);
        for (int k = 0; k < 16; k++) fifo_rd_data_i[k*64 +: 64] = h64(64'(it*2000 + sl*64 + k + 7));
        ar_req_valid_i = 1'b1; ar_phase_i = 1'b0; ar_op_i = 2'(it % 2); ar_exp_rng_i = 1'b0; ar_slice_i = sl[2:0]; ar_warp_id_i = wa;
        lg_req_valid_i = (sl < 2); lg_phase_i = 1'b1; lg_span32_i = it[0]; lg_slice_i = sl[0]; lg_warp_id_i = wl;
        #(`TB_SETTLE);
        if (!ar_rng_ready_o || !fifo_rd_en_o || err_p0 || err_p1) errors++;
        ar_rlo_s[sl] = ar_rlo_lanes_o; ar_rhi_s[sl] = ar_rhi_lanes_o; ar_rw_s[sl] = ar_rw_lanes_o;
        if (sl < 2) begin
          if (!lg_rng_ready_o || lg_rng_lanes_o !== lg_saved[sl]) errors++;
          checks++;
        end
        @(posedge clk);
      end
      // arithmetic P1
      for (int sl = 0; sl < 8; sl++) begin
        @(negedge clk);
        fifo_rd_data_i = '0;
        lg_req_valid_i = 1'b0;
        ar_req_valid_i = 1'b1; ar_phase_i = 1'b1; ar_op_i = 2'(it % 2); ar_exp_rng_i = 1'b0; ar_slice_i = sl[2:0]; ar_warp_id_i = wa;
        #(`TB_SETTLE);
        if (!ar_rng_ready_o || fifo_rd_en_o || err_p0 || err_p1) errors++;
        if (ar_rlo_lanes_o !== ar_rlo_s[sl] || ar_rhi_lanes_o !== ar_rhi_s[sl] || ar_rw_lanes_o !== ar_rw_s[sl]) errors++;
        checks++;
        @(posedge clk);
      end
    end
    if (errors == 0)
      $display("[PASS] tb_pini_rng_latch_ctrl : %0d P0->P1 latch replays exact (0 errors)", checks);
    else
      $display("[FAIL] tb_pini_rng_latch_ctrl : %0d errors", errors);
    $finish;
  end
endmodule
