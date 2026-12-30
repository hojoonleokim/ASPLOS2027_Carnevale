// Lanes of one PINI Core (4 cores per SM): 16 logic lanes and 4 arithmetic lanes.
// A P1 waits for one cycle if the P0 of the same warp and slice was issued in the cycle before, and idle lanes load zeros,
// so that no register changes directly from one share of a value to the other.
// The random words come from the FIFOs and latches of the CSPRNG Core.
`timescale 1ns/1ps

module pini_exec_subpart #(
    parameter bit FULL_CONFIG_A     = 1'b1,
    parameter bit OPT_DUAL_RAND_MUL = 1'b0,
    parameter int NUM_WARPS         = 16
)(
    input  logic                         clk,
    input  logic                         rst_n,

    // logic lanes: half a warp per cycle
    input  logic                         lg_valid_i,
    input  logic [15:0]                  lg_active_mask_i,
    input  logic [1:0]                   lg_op_i,
    input  logic                         lg_phase_i,
    input  logic [7:0]                   lg_imm8_i,
    input  logic                         lg_slice_i,
    input  logic [$clog2(NUM_WARPS)-1:0] lg_warp_id_i,
    input  logic [16*64-1:0]             lg_a_loc_i,
    input  logic [16*64-1:0]             lg_b_loc_i,
    input  logic [16*64-1:0]             lg_b_rem_i,
    input  logic [16*64-1:0]             lg_rng_i,
    output logic                         lg_ready_o,
    output logic [15:0]                  lg_valid_o,
    output logic [16*64-1:0]             lg_res_o,

    // arithmetic lanes: 4 threads per cycle
    input  logic                         ar_valid_i,
    input  logic [3:0]                   ar_active_mask_i,
    input  logic [1:0]                   ar_op_i,
    input  logic                         ar_phase_i,
    input  logic                         ar_exp_rng_i,
    input  logic [5:0]                   ar_k_i,
    input  logic [2:0]                   ar_slice_i,
    input  logic [$clog2(NUM_WARPS)-1:0] ar_warp_id_i,
    input  logic [4*64-1:0]              ar_a_loc_i,
    input  logic [4*64-1:0]              ar_b_loc_i,
    input  logic [4*64-1:0]              ar_b_rem_i,
    input  logic [4*32-1:0]              ar_rw_i,
    input  logic [4*32-1:0]              ar_rhi_i,
    input  logic [4*32-1:0]              ar_rlo_i,
    input  logic [4*64-1:0]              ar_rs_i,
    output logic                         ar_ready_o,
    output logic [3:0]                   ar_valid_o,
    output logic [4*64-1:0]              ar_res_o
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

    assign lg_ready_o = !lg_t1_hazard;
    assign ar_ready_o = !ar_t1_hazard;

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
                .rng_i        (lg_rng_i[gl*64 +: 64]),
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
                .rw_i         (ar_rw_i[ga*32 +: 32]),
                .rng_hi_i     (ar_rhi_i[ga*32 +: 32]),
                .rng_lo_i     (ar_rlo_i[ga*32 +: 32]),
                .rng_s_i      (ar_rs_i[ga*64 +: 64]),
                .valid_o      (ar_valid_o[ga]),
                .res_o        (ar_res_o[ga*64 +: 64])
            );
        end
    endgenerate
endmodule
