// Arithmetic lane of a PINI Core (4 per sub-partition), 4 stages, one share per issue.
//   op_i 0  MaskMul: x_loc * (y_loc + r) + x_loc * (y_rem - r) +- r
//   op_i 1  MaskTrunc: arithmetic shift by k_i = 1 to 62
//   op_i 2  B2A1: one-bit Boolean-to-arithmetic conversion; with exp_rng_i = 1 its random words are operands
// Stages 1 to 3 are glitch-extended 1-PINI. The adder of stage 4 sees both products of MaskMul, which is first-order
// secure but not composable; OPT_DUAL_RAND_MUL = 1 adds a second random word and makes stage 4 glitch-extended 1-PINI too.
// Synthesis must not retime, merge or remove the registers between the stages.
`timescale 1ns/1ps

module pini_arith_lane64 #(
    parameter bit OPT_DUAL_RAND_MUL = 1'b0  // random words of MaskMul: 0 = one, 1 = two
)(
    input  logic        clk,
    input  logic        rst_n,

    // the same for the 4 lanes
    input  logic        valid_i,
    input  logic        flush_zero_i,   // load zeros
    input  logic [1:0]  op_i,
    input  logic        phase_i,        // 0: P0, 1: P1
    input  logic        exp_rng_i,
    input  logic [5:0]  k_i,            // shift of MaskTrunc

    // operands: loc = own share, rem = share of the other phase
    input  logic [63:0] a_loc_i,        // MaskMul: x | MaskTrunc: x | B2A1: {rrb, rbit, x}
    input  logic [63:0] b_loc_i,        // MaskMul: y | B2A1: rr
    input  logic [63:0] b_rem_i,        // MaskMul: y | MaskTrunc: x | B2A1: x

    // random words
    input  logic [31:0] rw_i,           // {rrb, rbit} of MaskTrunc and B2A1
    input  logic [31:0] rng_hi_i,
    input  logic [31:0] rng_lo_i,
    input  logic [63:0] rng_s_i,        // only with OPT_DUAL_RAND_MUL = 1

    output logic        valid_o,
    output logic [63:0] res_o
);

    localparam logic [1:0] OP_MASKMUL   = 2'd0;
    localparam logic [1:0] OP_MASKTRUNC = 2'd1;
    localparam logic [1:0] OP_B2A1      = 2'd2;

    // stage 1: each register depends on one share and random words
    wire        is_mul    = (op_i == OP_MASKMUL);
    wire        is_trunc  = (op_i == OP_MASKTRUNC);
    wire        is_b2a    = (op_i == OP_B2A1);

    wire [63:0] fifo_rr   = {rng_hi_i, rng_lo_i};
    wire [63:0] r_mul     = fifo_rr;
    wire [63:0] r_mask    = OPT_DUAL_RAND_MUL ? rng_s_i : r_mul;
    wire [63:0] r_pm_comb = (phase_i == 1'b0) ? r_mul : (~r_mul + 64'd1);

    // MaskTrunc and B2A1
    wire        u_loc     = is_trunc ? a_loc_i[63] : a_loc_i[0];
    wire        u_rem     = is_trunc ? b_rem_i[63] : b_rem_i[0];
    wire        rbit      = (is_b2a && exp_rng_i) ? a_loc_i[1] : rw_i[0];
    wire        rrb       = (is_b2a && exp_rng_i) ? a_loc_i[2] : rw_i[1];
    wire [63:0] rr_word   = (is_b2a && exp_rng_i) ? b_loc_i    : fifo_rr;
    wire [63:0] bsh_r_out = {1'b0, a_loc_i[62:0]} >> k_i;
    wire [5:0]  sh_l_comb = is_trunc ? (6'd63 - k_i) : 6'd0;

    wire        m_loc_comb  = u_loc ^ ((phase_i == 1'b0) ? (rbit ^ rrb) : rrb);
    wire        m_rem_comb  = u_rem ^ ((phase_i == 1'b0) ? rrb : (rbit ^ rrb));
    wire [63:0] rA_loc_comb = (phase_i == 1'b0) ? ({63'h0, rbit} - rr_word) : rr_word;

    logic        valid_s1_r;
    logic [1:0]  op_s1_r;
    logic        phase_s1_r;

    // MaskMul
    logic [63:0] x_loc_s1_r, y_loc_m_s1_r, y_rem_m_s1_r, r_pm_s1_r;

    // MaskTrunc and B2A1
    logic        m_loc_s1_r, m_rem_s1_r;
    logic [63:0] rA_loc_s1_r, shifted_s1_r;
    logic [5:0]  sh_left_s1_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s1_r   <= 1'b0;
            op_s1_r      <= OP_MASKMUL;
            phase_s1_r   <= 1'b0;
            x_loc_s1_r   <= 64'h0;
            y_loc_m_s1_r <= 64'h0;
            y_rem_m_s1_r <= 64'h0;
            r_pm_s1_r    <= 64'h0;
            m_loc_s1_r   <= 1'b0;
            m_rem_s1_r   <= 1'b0;
            rA_loc_s1_r  <= 64'h0;
            shifted_s1_r <= 64'h0;
            sh_left_s1_r <= 6'd0;
        end else if (!valid_i || flush_zero_i) begin
            valid_s1_r   <= 1'b0;
            op_s1_r      <= OP_MASKMUL;
            phase_s1_r   <= 1'b0;
            x_loc_s1_r   <= 64'h0;
            y_loc_m_s1_r <= 64'h0;
            y_rem_m_s1_r <= 64'h0;
            r_pm_s1_r    <= 64'h0;
            m_loc_s1_r   <= 1'b0;
            m_rem_s1_r   <= 1'b0;
            rA_loc_s1_r  <= 64'h0;
            shifted_s1_r <= 64'h0;
            sh_left_s1_r <= 6'd0;
        end else begin
            valid_s1_r   <= 1'b1;
            op_s1_r      <= op_i;
            phase_s1_r   <= phase_i;
            if (is_mul) begin
                x_loc_s1_r   <= a_loc_i;
                y_loc_m_s1_r <= b_loc_i + r_mask;
                y_rem_m_s1_r <= b_rem_i - r_mask;
                r_pm_s1_r    <= r_pm_comb;
                m_loc_s1_r   <= 1'b0;
                m_rem_s1_r   <= 1'b0;
                rA_loc_s1_r  <= 64'h0;
                shifted_s1_r <= 64'h0;
                sh_left_s1_r <= 6'd0;
            end else begin
                x_loc_s1_r   <= 64'h0;
                y_loc_m_s1_r <= 64'h0;
                y_rem_m_s1_r <= 64'h0;
                r_pm_s1_r    <= 64'h0;
                m_loc_s1_r   <= m_loc_comb;
                m_rem_s1_r   <= m_rem_comb;
                rA_loc_s1_r  <= rA_loc_comb;
                shifted_s1_r <= is_trunc ? bsh_r_out : 64'h0;
                sh_left_s1_r <= sh_l_comb;
            end
        end
    end

    // stage 2: 32-bit partial products of MaskMul; MaskTrunc and B2A1 open m_loc ^ m_rem and negate
    logic        valid_s2_r;
    logic [1:0]  op_s2_r;

    // MaskMul: m0 = x_loc * y_loc_m, m1 = x_loc * y_rem_m
    wire [63:0] m0_ll_64 = {32'h0, x_loc_s1_r[31:0]} * {32'h0, y_loc_m_s1_r[31:0]};
    wire [31:0] m0_lh_32 = x_loc_s1_r[31:0] * y_loc_m_s1_r[63:32];
    wire [31:0] m0_hl_32 = x_loc_s1_r[63:32] * y_loc_m_s1_r[31:0];

    wire [63:0] m1_ll_64 = {32'h0, x_loc_s1_r[31:0]} * {32'h0, y_rem_m_s1_r[31:0]};
    wire [31:0] m1_lh_32 = x_loc_s1_r[31:0] * y_rem_m_s1_r[63:32];
    wire [31:0] m1_hl_32 = x_loc_s1_r[63:32] * y_rem_m_s1_r[31:0];

    logic [63:0] m0_pp_ll_r_s2_r;
    logic [31:0] m0_pp_cross_s2_r;
    logic [63:0] m1_pp_ll_s2_r;
    logic [31:0] m1_pp_cross_s2_r;

    // MaskTrunc and B2A1
    wire         z_open = m_loc_s1_r ^ m_rem_s1_r;
    logic [63:0] carry_s2_r, sh_signed_s2_r;
    logic [5:0]  sh_left_s2_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s2_r       <= 1'b0;
            op_s2_r          <= OP_MASKMUL;
            m0_pp_ll_r_s2_r  <= 64'h0;
            m0_pp_cross_s2_r <= 32'h0;
            m1_pp_ll_s2_r    <= 64'h0;
            m1_pp_cross_s2_r <= 32'h0;
            carry_s2_r       <= 64'h0;
            sh_signed_s2_r   <= 64'h0;
            sh_left_s2_r     <= 6'd0;
        end else begin
            valid_s2_r <= valid_s1_r;
            op_s2_r    <= op_s1_r;
            if (!valid_s1_r) begin
                m0_pp_ll_r_s2_r  <= 64'h0;
                m0_pp_cross_s2_r <= 32'h0;
                m1_pp_ll_s2_r    <= 64'h0;
                m1_pp_cross_s2_r <= 32'h0;
                carry_s2_r       <= 64'h0;
                sh_signed_s2_r   <= 64'h0;
                sh_left_s2_r     <= 6'd0;
            end else if (op_s1_r == OP_MASKMUL) begin
                m0_pp_ll_r_s2_r  <= m0_ll_64 + r_pm_s1_r;
                m0_pp_cross_s2_r <= m0_lh_32 + m0_hl_32;
                m1_pp_ll_s2_r    <= m1_ll_64;
                m1_pp_cross_s2_r <= m1_lh_32 + m1_hl_32;
                carry_s2_r       <= 64'h0;
                sh_signed_s2_r   <= 64'h0;
                sh_left_s2_r     <= 6'd0;
            end else begin
                m0_pp_ll_r_s2_r  <= 64'h0;
                m0_pp_cross_s2_r <= 32'h0;
                m1_pp_ll_s2_r    <= 64'h0;
                m1_pp_cross_s2_r <= 32'h0;
                if (phase_s1_r == 1'b0) begin
                    carry_s2_r     <= z_open ? (64'd1 - rA_loc_s1_r) : rA_loc_s1_r;
                    sh_signed_s2_r <= shifted_s1_r;
                end else begin
                    carry_s2_r     <= z_open ? (~rA_loc_s1_r + 64'd1) : rA_loc_s1_r;
                    sh_signed_s2_r <= ~shifted_s1_r + 64'd1;
                end
                sh_left_s2_r <= sh_left_s1_r;
            end
        end
    end

    // stage 3: sums of the partial products; left shift of the sign bit
    logic        valid_s3_r;
    logic [1:0]  op_s3_r;
    logic [63:0] m0_s3_r, m1_s3_r;
    logic [63:0] carry_sh_s3_r, sh_signed_s3_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s3_r     <= 1'b0;
            op_s3_r        <= OP_MASKMUL;
            m0_s3_r        <= 64'h0;
            m1_s3_r        <= 64'h0;
            carry_sh_s3_r  <= 64'h0;
            sh_signed_s3_r <= 64'h0;
        end else begin
            valid_s3_r <= valid_s2_r;
            op_s3_r    <= op_s2_r;
            if (!valid_s2_r) begin
                m0_s3_r        <= 64'h0;
                m1_s3_r        <= 64'h0;
                carry_sh_s3_r  <= 64'h0;
                sh_signed_s3_r <= 64'h0;
            end else if (op_s2_r == OP_MASKMUL) begin
                m0_s3_r        <= m0_pp_ll_r_s2_r + {m0_pp_cross_s2_r, 32'h0};
                m1_s3_r        <= m1_pp_ll_s2_r   + {m1_pp_cross_s2_r, 32'h0};
                carry_sh_s3_r  <= 64'h0;
                sh_signed_s3_r <= 64'h0;
            end else begin
                m0_s3_r        <= 64'h0;
                m1_s3_r        <= 64'h0;
                carry_sh_s3_r  <= carry_s2_r << sh_left_s2_r;
                sh_signed_s3_r <= sh_signed_s2_r;
            end
        end
    end

    // stage 4: one 64-bit adder for all operations
    logic [63:0] cpa_in_a, cpa_in_b;

    always_comb begin
        case (op_s3_r)
            OP_MASKMUL: begin
                cpa_in_a = m0_s3_r;
                cpa_in_b = m1_s3_r;
            end
            OP_MASKTRUNC: begin
                cpa_in_a = sh_signed_s3_r;
                cpa_in_b = carry_sh_s3_r;
            end
            default: begin
                cpa_in_a = 64'h0;
                cpa_in_b = carry_sh_s3_r;
            end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
            res_o   <= 64'h0;
        end else begin
            valid_o <= valid_s3_r;
            res_o   <= valid_s3_r ? (cpa_in_a + cpa_in_b) : 64'h0;
        end
    end

endmodule
