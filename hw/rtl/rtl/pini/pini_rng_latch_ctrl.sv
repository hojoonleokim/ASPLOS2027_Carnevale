// Random-word latches of one sub-partition: a P0 takes its words from the FIFO and stores them, and the P1 of the same
// warp and slice reads them again and clears them. One open pair per warp and core, or 4 with PAIR_TAG_BITS = 2.
// A second P0 before the P1, or a P1 without a P0, raises an error flag.
`timescale 1ns/1ps

module pini_rng_latch_ctrl #(
    parameter int NUM_WARPS         = 16,
    parameter int PAIR_TAG_BITS     = 0,    // 0: one open pair, 2: up to 4 open pairs
    parameter bit OPT_DUAL_RAND_MUL = 1'b0,
    parameter int POOL_SLOTS        = 2     // entries per core
)(
    input  logic                                    clk,
    input  logic                                    rst_n,

    // logic lanes: slice = half of a warp
    input  logic                                    lg_req_valid_i,
    input  logic                                    lg_phase_i,
    input  logic                                    lg_span32_i,       // 1 = 32 random bits per lane, 0 = 64
    input  logic                                    lg_slice_i,
    input  logic [$clog2(NUM_WARPS)-1:0]            lg_warp_id_i,
    input  logic [(PAIR_TAG_BITS>0?PAIR_TAG_BITS-1:0):0] lg_pair_id_i,
    output logic                                    lg_rng_ready_o,
    output logic [16*64-1:0]                        lg_rng_lanes_o,

    // arithmetic lanes: slice = 4 threads
    input  logic                                    ar_req_valid_i,
    input  logic                                    ar_phase_i,
    input  logic [1:0]                              ar_op_i,
    input  logic                                    ar_exp_rng_i,      // B2A1 with random words as operands
    input  logic [2:0]                              ar_slice_i,
    input  logic [$clog2(NUM_WARPS)-1:0]            ar_warp_id_i,
    input  logic [(PAIR_TAG_BITS>0?PAIR_TAG_BITS-1:0):0] ar_pair_id_i,
    output logic                                    ar_rng_ready_o,
    output logic [4*32-1:0]                         ar_rw_lanes_o,
    output logic [4*32-1:0]                         ar_rhi_lanes_o,
    output logic [4*32-1:0]                         ar_rlo_lanes_o,
    output logic [4*64-1:0]                         ar_rs_lanes_o,     // only with OPT_DUAL_RAND_MUL = 1

    // FIFO; the logic lanes have priority
    output logic                                    fifo_rd_en_o,
    output logic [3:0]                              fifo_rd_qwords_o,
    input  logic                                    fifo_rd_ready_i,
    input  logic [1023:0]                           fifo_rd_data_i,

    // errors
    output logic                                    err_illegal_p0_reentry_o,
    output logic                                    err_unmatched_p1_o
);

    localparam int WARP_W    = $clog2(NUM_WARPS);
    localparam int TAG_W     = WARP_W + (PAIR_TAG_BITS > 0 ? PAIR_TAG_BITS : 0);
    localparam int SLOT_W    = (POOL_SLOTS > 1) ? $clog2(POOL_SLOTS) : 1;
    localparam int AR_LANE_W = OPT_DUAL_RAND_MUL ? 128 : 96;

    logic [TAG_W-1:0] lg_tag, ar_tag;
    generate
        if (PAIR_TAG_BITS > 0) begin : gen_tagged
            assign lg_tag = {lg_warp_id_i, lg_pair_id_i};
            assign ar_tag = {ar_warp_id_i, ar_pair_id_i};
        end else begin : gen_untagged
            assign lg_tag = lg_warp_id_i;
            assign ar_tag = ar_warp_id_i;
        end
    endgenerate

    // latches
    logic [1023:0]            lg_mem [0:POOL_SLOTS-1][0:1];
    logic [TAG_W-1:0]         lg_slot_tag_r  [0:POOL_SLOTS-1];
    logic [1:0]               lg_slot_vld_r  [0:POOL_SLOTS-1]; // one bit per slice

    logic [4*AR_LANE_W-1:0]   ar_mem [0:POOL_SLOTS-1][0:7];
    logic [TAG_W-1:0]         ar_slot_tag_r  [0:POOL_SLOTS-1];
    logic [7:0]               ar_slot_vld_r  [0:POOL_SLOTS-1]; // one bit per slice

    // entry of the warp, or a free entry
    logic              lg_hit, lg_has_free;
    logic [SLOT_W-1:0] lg_hit_slot, lg_free_slot;
    logic              ar_hit, ar_has_free;
    logic [SLOT_W-1:0] ar_hit_slot, ar_free_slot;

    always_comb begin : comb_slot_lookup
        lg_hit       = 1'b0;
        lg_hit_slot  = '0;
        lg_has_free  = 1'b0;
        lg_free_slot = '0;
        for (int i = 0; i < POOL_SLOTS; i = i + 1) begin
            if ((lg_slot_vld_r[i] != 2'b00) && (lg_slot_tag_r[i] == lg_tag)) begin
                lg_hit      = 1'b1;
                lg_hit_slot = SLOT_W'(i);
            end
            if ((lg_slot_vld_r[i] == 2'b00) && !lg_has_free) begin
                lg_has_free  = 1'b1;
                lg_free_slot = SLOT_W'(i);
            end
        end

        ar_hit       = 1'b0;
        ar_hit_slot  = '0;
        ar_has_free  = 1'b0;
        ar_free_slot = '0;
        for (int i = 0; i < POOL_SLOTS; i = i + 1) begin
            if ((ar_slot_vld_r[i] != 8'h00) && (ar_slot_tag_r[i] == ar_tag)) begin
                ar_hit      = 1'b1;
                ar_hit_slot = SLOT_W'(i);
            end
            if ((ar_slot_vld_r[i] == 8'h00) && !ar_has_free) begin
                ar_has_free  = 1'b1;
                ar_free_slot = SLOT_W'(i);
            end
        end
    end

    // 128-bit words needed
    wire       lg_needs_fifo = lg_req_valid_i && (lg_phase_i == 1'b0);
    wire [3:0] lg_qwords     = lg_span32_i ? 4'd4 : 4'd8;

    wire       ar_b2a_exp    = (ar_op_i == 2'd2) && ar_exp_rng_i;
    wire       ar_needs_fifo = ar_req_valid_i && (ar_phase_i == 1'b0) && !ar_b2a_exp;
    logic [3:0] ar_qwords;
    always_comb begin
        if (ar_b2a_exp)           ar_qwords = 4'd0;
        else if (ar_op_i == 2'd0) ar_qwords = OPT_DUAL_RAND_MUL ? 4'd4 : 4'd2;
        else                      ar_qwords = 4'd3;
    end

    // FIFO grant
    wire lg_slot_ok_p0 = lg_hit ? (!lg_slot_vld_r[lg_hit_slot][lg_slice_i]) : lg_has_free;
    wire ar_slot_ok_p0 = ar_hit ? (!ar_slot_vld_r[ar_hit_slot][ar_slice_i]) : ar_has_free;

    wire lg_grant_fifo = lg_needs_fifo && lg_slot_ok_p0;
    wire ar_grant_fifo = ar_needs_fifo && !lg_grant_fifo && ar_slot_ok_p0;

    assign fifo_rd_qwords_o = lg_grant_fifo ? lg_qwords : (ar_grant_fifo ? ar_qwords : 4'd0);
    assign fifo_rd_en_o     = (lg_grant_fifo || ar_grant_fifo) && fifo_rd_ready_i;

    // ready
    wire lg_p0_ok = lg_grant_fifo && fifo_rd_ready_i;
    wire lg_p1_ok = lg_req_valid_i && (lg_phase_i == 1'b1) && lg_hit && lg_slot_vld_r[lg_hit_slot][lg_slice_i];
    assign lg_rng_ready_o = (lg_phase_i == 1'b0) ? lg_p0_ok : lg_p1_ok;

    wire ar_p0_ok = ar_b2a_exp ? 1'b1 : (ar_grant_fifo && fifo_rd_ready_i);
    wire ar_p1_ok = ar_b2a_exp ? 1'b1 : (ar_req_valid_i && (ar_phase_i == 1'b1) && ar_hit && ar_slot_vld_r[ar_hit_slot][ar_slice_i]);
    assign ar_rng_ready_o = (ar_phase_i == 1'b0) ? ar_p0_ok : ar_p1_ok;

    // errors
    wire lg_err_p0 = lg_needs_fifo && lg_hit && lg_slot_vld_r[lg_hit_slot][lg_slice_i];
    wire ar_err_p0 = ar_needs_fifo && ar_hit && ar_slot_vld_r[ar_hit_slot][ar_slice_i];
    wire lg_err_p1 = lg_req_valid_i && (lg_phase_i == 1'b1) && !(lg_hit && lg_slot_vld_r[lg_hit_slot][lg_slice_i]);
    wire ar_err_p1 = ar_req_valid_i && (ar_phase_i == 1'b1) && !ar_b2a_exp && !(ar_hit && ar_slot_vld_r[ar_hit_slot][ar_slice_i]);

    assign err_illegal_p0_reentry_o = lg_err_p0 || ar_err_p0;
    assign err_unmatched_p1_o       = lg_err_p1 || ar_err_p1;

    // words of the 16 logic lanes
    logic [1023:0] lg_p0_packed;
    always_comb begin : comb_lg_pack
        for (int ln = 0; ln < 16; ln = ln + 1) begin
            if (lg_span32_i)
                lg_p0_packed[ln*64 +: 64] = {32'h0000_0000, fifo_rd_data_i[ln*32 +: 32]};
            else
                lg_p0_packed[ln*64 +: 64] = fifo_rd_data_i[ln*64 +: 64];
        end
        lg_rng_lanes_o = (lg_phase_i == 1'b0) ? lg_p0_packed
                       : (lg_hit ? lg_mem[lg_hit_slot][lg_slice_i] : 1024'h0);
    end

    // words of the 4 arithmetic lanes: {rs or rw, rng_hi, rng_lo}
    logic [4*AR_LANE_W-1:0] ar_p0_packed, ar_cur_packed;
    generate
        if (OPT_DUAL_RAND_MUL) begin : gen_ar_pack_dual
            always_comb begin : comb_ar_pack
                ar_p0_packed = '0;
                for (int ln = 0; ln < 4; ln = ln + 1) begin
                    if (ar_op_i == 2'd0) begin
                        ar_p0_packed[ln*AR_LANE_W +: 128] = fifo_rd_data_i[ln*128 +: 128];
                    end else begin
                        ar_p0_packed[ln*AR_LANE_W +: 96] = fifo_rd_data_i[ln*96 +: 96];
                    end
                end
                ar_cur_packed = (ar_phase_i == 1'b0) ? ar_p0_packed
                              : (ar_hit ? ar_mem[ar_hit_slot][ar_slice_i] : '0);

                for (int ln = 0; ln < 4; ln = ln + 1) begin
                    ar_rlo_lanes_o[ln*32 +: 32] = ar_cur_packed[ln*AR_LANE_W +: 32];
                    ar_rhi_lanes_o[ln*32 +: 32] = ar_cur_packed[ln*AR_LANE_W + 32 +: 32];
                    ar_rw_lanes_o[ln*32 +: 32]  = ar_cur_packed[ln*AR_LANE_W + 64 +: 32];
                    ar_rs_lanes_o[ln*64 +: 64]  = ar_cur_packed[ln*AR_LANE_W + 64 +: 64];
                end
            end
        end else begin : gen_ar_pack_single
            always_comb begin : comb_ar_pack
                ar_p0_packed = '0;
                for (int ln = 0; ln < 4; ln = ln + 1) begin
                    if (ar_op_i == 2'd0) begin
                        ar_p0_packed[ln*AR_LANE_W +: 96] = {32'h0, fifo_rd_data_i[ln*64 +: 64]};
                    end else begin
                        ar_p0_packed[ln*AR_LANE_W +: 96] = fifo_rd_data_i[ln*96 +: 96];
                    end
                end
                ar_cur_packed = (ar_phase_i == 1'b0) ? ar_p0_packed
                              : (ar_hit ? ar_mem[ar_hit_slot][ar_slice_i] : '0);

                for (int ln = 0; ln < 4; ln = ln + 1) begin
                    ar_rlo_lanes_o[ln*32 +: 32] = ar_cur_packed[ln*AR_LANE_W +: 32];
                    ar_rhi_lanes_o[ln*32 +: 32] = ar_cur_packed[ln*AR_LANE_W + 32 +: 32];
                    ar_rw_lanes_o[ln*32 +: 32]  = ar_cur_packed[ln*AR_LANE_W + 64 +: 32];
                    ar_rs_lanes_o[ln*64 +: 64]  = 64'h0;
                end
            end
        end
    endgenerate

    // P0 writes, P1 clears
    wire [SLOT_W-1:0] lg_wr_slot = lg_hit ? lg_hit_slot : lg_free_slot;
    wire [SLOT_W-1:0] ar_wr_slot = ar_hit ? ar_hit_slot : ar_free_slot;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s < POOL_SLOTS; s = s + 1) begin
                lg_slot_tag_r[s] <= '0;
                lg_slot_vld_r[s] <= 2'b00;
                for (int sl = 0; sl < 2; sl = sl + 1) lg_mem[s][sl] <= 1024'h0;
                ar_slot_tag_r[s] <= '0;
                ar_slot_vld_r[s] <= 8'h00;
                for (int sl = 0; sl < 8; sl = sl + 1) ar_mem[s][sl] <= '0;
            end
        end else begin
            if (lg_p0_ok) begin
                lg_slot_tag_r[lg_wr_slot]             <= lg_tag;
                lg_slot_vld_r[lg_wr_slot][lg_slice_i] <= 1'b1;
                lg_mem[lg_wr_slot][lg_slice_i]        <= lg_p0_packed;
            end else if (lg_p1_ok) begin
                lg_slot_vld_r[lg_hit_slot][lg_slice_i] <= 1'b0;
                lg_mem[lg_hit_slot][lg_slice_i]        <= 1024'h0;
            end

            if (ar_needs_fifo && ar_p0_ok) begin
                ar_slot_tag_r[ar_wr_slot]             <= ar_tag;
                ar_slot_vld_r[ar_wr_slot][ar_slice_i] <= 1'b1;
                ar_mem[ar_wr_slot][ar_slice_i]        <= ar_p0_packed;
            end else if (ar_req_valid_i && (ar_phase_i == 1'b1) && !ar_b2a_exp && ar_p1_ok) begin
                ar_slot_vld_r[ar_hit_slot][ar_slice_i] <= 1'b0;
                ar_mem[ar_hit_slot][ar_slice_i]        <= '0;
            end
        end
    end

endmodule
