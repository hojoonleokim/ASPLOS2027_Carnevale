// PINI Core with its own random-word FIFO and latches (not part of Table 1): 16 logic lanes, 4 arithmetic lanes,
// pini_rng_fifo, pini_rng_latch_ctrl, and the issue rule of pini_exec_subpart.
`timescale 1ns/1ps

module pini_subpart_top #(
    parameter bit FULL_CONFIG_A     = 1'b1,
    parameter bit OPT_DUAL_RAND_MUL = 1'b0,
    parameter int NUM_WARPS         = 16,
    parameter int PAIR_TAG_BITS     = 0
)(
    input  logic                                    clk,
    input  logic                                    rst_n,

    // random words
    input  logic                                    csprng_valid_i,
    input  logic [127:0]                            csprng_data_i,
    output logic                                    csprng_ready_o,

    // logic lanes: half a warp per cycle
    input  logic                                    lg_valid_i,
    input  logic [15:0]                             lg_active_mask_i,
    input  logic [1:0]                              lg_op_i,
    input  logic                                    lg_phase_i,
    input  logic [7:0]                              lg_imm8_i,
    input  logic                                    lg_slice_i,
    input  logic [$clog2(NUM_WARPS)-1:0]            lg_warp_id_i,
    input  logic [(PAIR_TAG_BITS>0?PAIR_TAG_BITS-1:0):0] lg_pair_id_i,
    input  logic [16*64-1:0]                        lg_a_loc_i,
    input  logic [16*64-1:0]                        lg_b_loc_i,
    input  logic [16*64-1:0]                        lg_b_rem_i,
    output logic                                    lg_ready_o,
    output logic [15:0]                             lg_valid_o,
    output logic [16*64-1:0]                        lg_res_o,

    // arithmetic lanes: 4 threads per cycle
    input  logic                                    ar_valid_i,
    input  logic [3:0]                              ar_active_mask_i,
    input  logic [1:0]                              ar_op_i,
    input  logic                                    ar_phase_i,
    input  logic                                    ar_exp_rng_i,
    input  logic [5:0]                              ar_k_i,
    input  logic [2:0]                              ar_slice_i,
    input  logic [$clog2(NUM_WARPS)-1:0]            ar_warp_id_i,
    input  logic [(PAIR_TAG_BITS>0?PAIR_TAG_BITS-1:0):0] ar_pair_id_i,
    input  logic [4*64-1:0]                         ar_a_loc_i,
    input  logic [4*64-1:0]                         ar_b_loc_i,
    input  logic [4*64-1:0]                         ar_b_rem_i,
    output logic                                    ar_ready_o,
    output logic [3:0]                              ar_valid_o,
    output logic [4*64-1:0]                         ar_res_o,

    // status and errors
    output logic [6:0]                              fifo_count_qwords_o,
    output logic                                    err_illegal_p0_reentry_o,
    output logic                                    err_unmatched_p1_o
);

    localparam int WARP_W = $clog2(NUM_WARPS);

    // P0 issued in the previous cycle
    logic              lg_prev_was_p0_r;
    logic [WARP_W-1:0] lg_prev_warp_r;
    logic              lg_prev_slice_r;

    logic              ar_prev_was_p0_r;
    logic [WARP_W-1:0] ar_prev_warp_r;
    logic [2:0]        ar_prev_slice_r;

    wire lg_t1_hazard = lg_valid_i && (lg_phase_i == 1'b1) && lg_prev_was_p0_r &&
                        (lg_warp_id_i == lg_prev_warp_r) && (lg_slice_i == lg_prev_slice_r);
    wire ar_t1_hazard = ar_valid_i && (ar_phase_i == 1'b1) && ar_prev_was_p0_r &&
                        (ar_warp_id_i == ar_prev_warp_r) && (ar_slice_i == ar_prev_slice_r);

    // operations that use a 32-bit random word
    wire lg_span32 = (lg_op_i == 2'd1) ||
                     ((lg_op_i == 2'd2) && (lg_imm8_i[0] == 1'b0) &&
                      ((lg_imm8_i[6:4] > 3'd0) || (lg_imm8_i[3] == 1'b0) || (lg_imm8_i[2:1] == 2'd3)));

    logic          fifo_rd_en;
    logic [3:0]    fifo_rd_qwords;
    logic          fifo_rd_ready;
    logic [1023:0] fifo_rd_data;

    logic          lg_rng_ready, ar_rng_ready;
    logic [16*64-1:0] lg_rng_lanes;
    logic [4*32-1:0]  ar_rw_lanes, ar_rhi_lanes, ar_rlo_lanes;
    logic [4*64-1:0]  ar_rs_lanes;

    wire lg_req_to_ctrl = lg_valid_i && !lg_t1_hazard;
    wire ar_req_to_ctrl = ar_valid_i && !ar_t1_hazard;

    assign lg_ready_o = !lg_t1_hazard && lg_rng_ready;
    assign ar_ready_o = !ar_t1_hazard && ar_rng_ready;

    wire lg_fire = lg_valid_i && lg_ready_o;
    wire ar_fire = ar_valid_i && ar_ready_o;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lg_prev_was_p0_r <= 1'b0;
            lg_prev_warp_r   <= '0;
            lg_prev_slice_r  <= 1'b0;
            ar_prev_was_p0_r <= 1'b0;
            ar_prev_warp_r   <= '0;
            ar_prev_slice_r  <= 3'd0;
        end else begin
            lg_prev_was_p0_r <= lg_fire && (lg_phase_i == 1'b0);
            lg_prev_warp_r   <= lg_warp_id_i;
            lg_prev_slice_r  <= lg_slice_i;

            ar_prev_was_p0_r <= ar_fire && (ar_phase_i == 1'b0);
            ar_prev_warp_r   <= ar_warp_id_i;
            ar_prev_slice_r  <= ar_slice_i;
        end
    end

    pini_rng_fifo u_rng_fifo (
        .clk            (clk),
        .rst_n          (rst_n),
        .wr_valid_i     (csprng_valid_i),
        .wr_data_i      (csprng_data_i),
        .wr_ready_o     (csprng_ready_o),
        .rd_en_i        (fifo_rd_en),
        .rd_qwords_i    (fifo_rd_qwords),
        .rd_ready_o     (fifo_rd_ready),
        .rd_data_o      (fifo_rd_data),
        .count_qwords_o (fifo_count_qwords_o)
    );

    pini_rng_latch_ctrl #(
        .NUM_WARPS         (NUM_WARPS),
        .PAIR_TAG_BITS     (PAIR_TAG_BITS),
        .OPT_DUAL_RAND_MUL (OPT_DUAL_RAND_MUL)
    ) u_rng_latch_ctrl (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .lg_req_valid_i           (lg_req_to_ctrl),
        .lg_phase_i               (lg_phase_i),
        .lg_span32_i              (lg_span32),
        .lg_slice_i               (lg_slice_i),
        .lg_warp_id_i             (lg_warp_id_i),
        .lg_pair_id_i             (lg_pair_id_i),
        .lg_rng_ready_o           (lg_rng_ready),
        .lg_rng_lanes_o           (lg_rng_lanes),
        .ar_req_valid_i           (ar_req_to_ctrl),
        .ar_phase_i               (ar_phase_i),
        .ar_op_i                  (ar_op_i),
        .ar_exp_rng_i             (ar_exp_rng_i),
        .ar_slice_i               (ar_slice_i),
        .ar_warp_id_i             (ar_warp_id_i),
        .ar_pair_id_i             (ar_pair_id_i),
        .ar_rng_ready_o           (ar_rng_ready),
        .ar_rw_lanes_o            (ar_rw_lanes),
        .ar_rhi_lanes_o           (ar_rhi_lanes),
        .ar_rlo_lanes_o           (ar_rlo_lanes),
        .ar_rs_lanes_o            (ar_rs_lanes),
        .fifo_rd_en_o             (fifo_rd_en),
        .fifo_rd_qwords_o         (fifo_rd_qwords),
        .fifo_rd_ready_i          (fifo_rd_ready),
        .fifo_rd_data_i           (fifo_rd_data),
        .err_illegal_p0_reentry_o (err_illegal_p0_reentry_o),
        .err_unmatched_p1_o       (err_unmatched_p1_o)
    );

    genvar gl;
    generate
        for (gl = 0; gl < 16; gl = gl + 1) begin : gen_logic_lane
            wire lane_vld   = lg_fire && lg_active_mask_i[gl];
            wire lane_flush = !lane_vld;
            pini_logic_lane64 #(
                .FULL_CONFIG_A (FULL_CONFIG_A)
            ) u_logic_lane (
                .clk          (clk),
                .rst_n        (rst_n),
                .valid_i      (lane_vld),
                .flush_zero_i (lane_flush),
                .op_i         (lg_op_i),
                .phase_i      (lg_phase_i),
                .imm8_i       (lg_imm8_i),
                .a_loc_i      (lg_a_loc_i[gl*64 +: 64]),
                .b_loc_i      (lg_b_loc_i[gl*64 +: 64]),
                .b_rem_i      (lg_b_rem_i[gl*64 +: 64]),
                .rng_i        (lg_rng_lanes[gl*64 +: 64]),
                .valid_o      (lg_valid_o[gl]),
                .res_o        (lg_res_o[gl*64 +: 64])
            );
        end
    endgenerate

    genvar ga;
    generate
        for (ga = 0; ga < 4; ga = ga + 1) begin : gen_arith_lane
            wire lane_vld   = ar_fire && ar_active_mask_i[ga];
            wire lane_flush = !lane_vld;
            pini_arith_lane64 #(
                .OPT_DUAL_RAND_MUL (OPT_DUAL_RAND_MUL)
            ) u_arith_lane (
                .clk          (clk),
                .rst_n        (rst_n),
                .valid_i      (lane_vld),
                .flush_zero_i (lane_flush),
                .op_i         (ar_op_i),
                .phase_i      (ar_phase_i),
                .exp_rng_i    (ar_exp_rng_i),
                .k_i          (ar_k_i),
                .a_loc_i      (ar_a_loc_i[ga*64 +: 64]),
                .b_loc_i      (ar_b_loc_i[ga*64 +: 64]),
                .b_rem_i      (ar_b_rem_i[ga*64 +: 64]),
                .rw_i         (ar_rw_lanes[ga*32 +: 32]),
                .rng_hi_i     (ar_rhi_lanes[ga*32 +: 32]),
                .rng_lo_i     (ar_rlo_lanes[ga*32 +: 32]),
                .rng_s_i      (ar_rs_lanes[ga*64 +: 64]),
                .valid_o      (ar_valid_o[ga]),
                .res_o        (ar_res_o[ga*64 +: 64])
            );
        end
    endgenerate

endmodule
