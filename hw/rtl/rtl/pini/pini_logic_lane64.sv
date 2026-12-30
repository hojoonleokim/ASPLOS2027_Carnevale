// Logic lane of a PINI Core (16 per sub-partition), 3 stages, one share per issue, glitch-extended 1-PINI (HPC2).
//   op_i 0, 1  MaskAnd of 64 or 32 bits
//   op_i 2     MaskStep, controlled by imm8_i = {out_sel, level[3], packed, width[2], mode}:
//              mode 0 = one level of the carry tree, mode 1 = one round of the prefix adder,
//              out_sel 0 = generate (sum), 1 = propagate, width 0 to 3 = 8, 16, 32, 64 bits
// FULL_CONFIG_A = 0 leaves out the packed 8- and 16-bit trees and the prefix adder below 64 bits.
// Synthesis must not retime, merge or remove the registers between the stages.
`timescale 1ns/1ps

module pini_logic_lane64 #(
    parameter bit FULL_CONFIG_A = 1'b1
)(
    input  logic        clk,
    input  logic        rst_n,

    // the same for the 16 lanes
    input  logic        valid_i,
    input  logic        flush_zero_i,   // load zeros
    input  logic [1:0]  op_i,
    input  logic        phase_i,        // 0: P0, 1: P1
    input  logic [7:0]  imm8_i,

    // operands: loc = own share, rem = share of the other phase
    input  logic [63:0] a_loc_i,        // MaskAnd: x | MaskStep: propagate
    input  logic [63:0] b_loc_i,        // MaskAnd: y | MaskStep: generate, or propagate with out_sel = 1
    input  logic [63:0] b_rem_i,        // the other share of b_loc_i

    input  logic [63:0] rng_i,          // random word; only the low half with span32 = 1

    output logic        valid_o,
    output logic [63:0] res_o
);

    localparam logic [1:0] OP_MASKAND64 = 2'd0;
    localparam logic [1:0] OP_MASKAND32 = 2'd1;
    localparam logic [1:0] OP_MASKSTEP  = 2'd2;

    wire       mode    = imm8_i[0];    // 0: carry tree, 1: prefix adder
    wire [1:0] width   = imm8_i[2:1];
    wire       packed_f = imm8_i[3];   // carry tree: 0 = one value, 1 = packed values
    wire [2:0] level   = imm8_i[6:4];  // level or round, 0 to 5
    wire       out_sel = imm8_i[7];

    // bit reversal within each value
    function automatic logic [63:0] fn_apply_pi(
        input logic [63:0] v,
        input logic        is_pack,
        input logic [1:0]  w
    );
        logic [63:0] y;
        int b, rev3, rev4, rev5, rev6;
        y = v;
        if (!is_pack) begin
            case (w)
                2'd0: begin
                    for (b = 0; b < 8; b = b + 1) begin
                        rev3 = ((b & 1) << 2) | (b & 2) | ((b >> 2) & 1);
                        y[b] = v[rev3];
                    end
                end
                2'd1: begin
                    for (b = 0; b < 16; b = b + 1) begin
                        rev4 = ((b & 1) << 3) | ((b & 2) << 1) | ((b & 4) >> 1) | ((b >> 3) & 1);
                        y[b] = v[rev4];
                    end
                end
                2'd2: begin
                    for (b = 0; b < 32; b = b + 1) begin
                        rev5 = ((b & 1) << 4) | ((b & 2) << 2) | (b & 4) | ((b & 8) >> 2) | ((b >> 4) & 1);
                        y[b] = v[rev5];
                    end
                end
                default: begin
                    for (b = 0; b < 64; b = b + 1) begin
                        rev6 = ((b & 1) << 5) | ((b & 2) << 3) | ((b & 4) << 1)
                             | ((b & 8) >> 1) | ((b & 16) >> 3) | ((b >> 5) & 1);
                        y[b] = v[rev6];
                    end
                end
            endcase
        end else begin
            if (FULL_CONFIG_A) begin
                case (w)
                    2'd0: begin
                        for (b = 0; b < 64; b = b + 1) begin
                            rev3 = ((b & 1) << 2) | (b & 2) | ((b >> 2) & 1);
                            y[b] = v[(b & 32'h38) | rev3];
                        end
                    end
                    2'd1: begin
                        for (b = 0; b < 64; b = b + 1) begin
                            rev4 = ((b & 1) << 3) | ((b & 2) << 1) | ((b & 4) >> 1) | ((b >> 3) & 1);
                            y[b] = v[(b & 32'h30) | rev4];
                        end
                    end
                    2'd2: begin
                        for (b = 0; b < 64; b = b + 1) begin
                            rev5 = ((b & 1) << 4) | ((b & 2) << 2) | (b & 4) | ((b & 8) >> 2) | ((b >> 4) & 1);
                            y[b] = v[(b & 32'h20) | rev5];
                        end
                    end
                    default: begin
                        for (b = 0; b < 64; b = b + 1) begin
                            rev6 = ((b & 1) << 5) | ((b & 2) << 3) | ((b & 4) << 1)
                                 | ((b & 8) >> 1) | ((b & 16) >> 3) | ((b >> 5) & 1);
                            y[b] = v[rev6];
                        end
                    end
                endcase
            end else begin
                if (w == 2'd2) begin
                    for (b = 0; b < 64; b = b + 1) begin
                        rev5 = ((b & 1) << 4) | ((b & 2) << 2) | (b & 4) | ((b & 8) >> 2) | ((b >> 4) & 1);
                        y[b] = v[(b & 32'h20) | rev5];
                    end
                end else begin
                    for (b = 0; b < 64; b = b + 1) begin
                        rev6 = ((b & 1) << 5) | ((b & 2) << 3) | ((b & 4) << 1)
                             | ((b & 8) >> 1) | ((b & 16) >> 3) | ((b >> 5) & 1);
                        y[b] = v[rev6];
                    end
                end
            end
        end
        return y;
    endfunction

    // fan-out of round rnd of the prefix adder
    function automatic logic [63:0] fn_spk_fanout(
        input logic [63:0] v,
        input logic [1:0]  w,
        input logic [2:0]  rnd
    );
        logic [63:0] y;
        logic [63:0] wmask;
        int b;
        y = 64'h0;
        case (w)
            2'd0: wmask = 64'h0000_0000_0000_00FF;
            2'd1: wmask = 64'h0000_0000_0000_FFFF;
            2'd2: wmask = 64'h0000_0000_FFFF_FFFF;
            default: wmask = 64'hFFFF_FFFF_FFFF_FFFF;
        endcase
        if (FULL_CONFIG_A || (w == 2'd3)) begin
            if ({1'b0, rnd} < ({2'b00, w} + 4'd3)) begin
                case (rnd)
                    3'd0: for (b = 0; b < 64; b = b + 1) if ((b & 1)  != 0) y[b] = v[b & 32'h3E];
                    3'd1: for (b = 0; b < 64; b = b + 1) if ((b & 2)  != 0) y[b] = v[(b & 32'h3C) | 32'h01];
                    3'd2: for (b = 0; b < 64; b = b + 1) if ((b & 4)  != 0) y[b] = v[(b & 32'h38) | 32'h03];
                    3'd3: for (b = 0; b < 64; b = b + 1) if ((b & 8)  != 0) y[b] = v[(b & 32'h30) | 32'h07];
                    3'd4: for (b = 0; b < 64; b = b + 1) if ((b & 16) != 0) y[b] = v[(b & 32'h20) | 32'h0F];
                    3'd5: for (b = 0; b < 64; b = b + 1) if ((b & 32) != 0) y[b] = v[31];
                    default: y = 64'h0;
                endcase
            end
        end
        return y & (FULL_CONFIG_A ? wmask : 64'hFFFF_FFFF_FFFF_FFFF);
    endfunction

    function automatic logic [63:0] fn_spk_out_mask(
        input logic [1:0] w,
        input logic [2:0] rnd
    );
        logic [63:0] om64, wmask;
        case (w)
            2'd0: wmask = 64'h0000_0000_0000_00FF;
            2'd1: wmask = 64'h0000_0000_0000_FFFF;
            2'd2: wmask = 64'h0000_0000_FFFF_FFFF;
            default: wmask = 64'hFFFF_FFFF_FFFF_FFFF;
        endcase
        case (rnd)
            3'd0: om64 = 64'hAAAA_AAAA_AAAA_AAAA;
            3'd1: om64 = 64'hCCCC_CCCC_CCCC_CCCC;
            3'd2: om64 = 64'hF0F0_F0F0_F0F0_F0F0;
            3'd3: om64 = 64'hFF00_FF00_FF00_FF00;
            3'd4: om64 = 64'hFFFF_0000_FFFF_0000;
            3'd5: om64 = 64'hFFFF_FFFF_0000_0000;
            default: om64 = 64'h0;
        endcase
        if ({1'b0, rnd} < ({2'b00, w} + 4'd3))
            return om64 & (FULL_CONFIG_A ? wmask : 64'hFFFF_FFFF_FFFF_FFFF);
        else
            return 64'h0;
    endfunction

    // stage 1: each register depends on one share and random words
    logic [63:0] val_mask, sign_mask, fold_lo;
    logic [5:0]  fold_sh;
    logic [63:0] p_loc_pre, b_loc_pre, b_rem_pre;
    logic [63:0] p_perm, b_loc_perm, b_rem_perm;
    logic [63:0] a_loc, b_loc, b_rem, bypass_in, r_eff;
    logic [63:0] spk_om;
    logic        span32, do_compress_s1;

    always_comb begin
        // value and sign bits
        if (!packed_f) begin
            case (width)
                2'd0: begin val_mask = 64'h0000_0000_0000_007F; sign_mask = 64'h0000_0000_0000_0080; end
                2'd1: begin val_mask = 64'h0000_0000_0000_7FFF; sign_mask = 64'h0000_0000_0000_8000; end
                2'd2: begin val_mask = 64'h0000_0000_7FFF_FFFF; sign_mask = 64'h0000_0000_8000_0000; end
                default: begin val_mask = 64'h7FFF_FFFF_FFFF_FFFF; sign_mask = 64'h8000_0000_0000_0000; end
            endcase
        end else begin
            case (width)
                2'd0: begin val_mask = 64'h7F7F_7F7F_7F7F_7F7F; sign_mask = 64'h8080_8080_8080_8080; end
                2'd1: begin val_mask = 64'h7FFF_7FFF_7FFF_7FFF; sign_mask = 64'h8000_8000_8000_8000; end
                2'd2: begin val_mask = 64'h7FFF_FFFF_7FFF_FFFF; sign_mask = 64'h8000_0000_8000_0000; end
                default: begin val_mask = 64'h7FFF_FFFF_FFFF_FFFF; sign_mask = 64'h8000_0000_0000_0000; end
            endcase
        end

        // shift and mask of a level
        fold_sh = 6'd0;
        fold_lo = 64'h0;
        if (!packed_f || width == 2'd3) begin
            case ({width, level})
                5'b00_000: begin fold_sh = 6'd4;  fold_lo = 64'h0000_0000_0000_000F; end
                5'b00_001: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_0000_0003; end
                5'b00_010: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_0000_0001; end
                5'b01_000: begin fold_sh = 6'd8;  fold_lo = 64'h0000_0000_0000_00FF; end
                5'b01_001: begin fold_sh = 6'd4;  fold_lo = 64'h0000_0000_0000_000F; end
                5'b01_010: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_0000_0003; end
                5'b01_011: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_0000_0001; end
                5'b10_000: begin fold_sh = 6'd16; fold_lo = 64'h0000_0000_0000_FFFF; end
                5'b10_001: begin fold_sh = 6'd8;  fold_lo = 64'h0000_0000_0000_00FF; end
                5'b10_010: begin fold_sh = 6'd4;  fold_lo = 64'h0000_0000_0000_000F; end
                5'b10_011: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_0000_0003; end
                5'b10_100: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_0000_0001; end
                5'b11_000: begin fold_sh = 6'd32; fold_lo = 64'h0000_0000_FFFF_FFFF; end
                5'b11_001: begin fold_sh = 6'd16; fold_lo = 64'h0000_0000_0000_FFFF; end
                5'b11_010: begin fold_sh = 6'd8;  fold_lo = 64'h0000_0000_0000_00FF; end
                5'b11_011: begin fold_sh = 6'd4;  fold_lo = 64'h0000_0000_0000_000F; end
                5'b11_100: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_0000_0003; end
                5'b11_101: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_0000_0001; end
                default:   begin fold_sh = 6'd0;  fold_lo = 64'h0; end
            endcase
        end else begin
            case ({width, level})
                5'b00_000: begin fold_sh = 6'd4;  fold_lo = 64'h0F0F_0F0F_0F0F_0F0F; end
                5'b00_001: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_3333_3333; end
                5'b00_010: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_1111_1111; end
                5'b01_000: begin fold_sh = 6'd8;  fold_lo = 64'h00FF_00FF_00FF_00FF; end
                5'b01_001: begin fold_sh = 6'd4;  fold_lo = 64'h0000_0000_0F0F_0F0F; end
                5'b01_010: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_0303_0303; end
                5'b01_011: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_0101_0101; end
                5'b10_000: begin fold_sh = 6'd16; fold_lo = 64'h0000_FFFF_0000_FFFF; end
                5'b10_001: begin fold_sh = 6'd8;  fold_lo = 64'h0000_0000_00FF_00FF; end
                5'b10_010: begin fold_sh = 6'd4;  fold_lo = 64'h0000_0000_000F_000F; end
                5'b10_011: begin fold_sh = 6'd2;  fold_lo = 64'h0000_0000_0003_0003; end
                5'b10_100: begin fold_sh = 6'd1;  fold_lo = 64'h0000_0000_0001_0001; end
                default:   begin fold_sh = 6'd0;  fold_lo = 64'h0; end
            endcase
        end

        p_loc_pre = (a_loc_i & val_mask) | ((phase_i == 1'b0)              ? sign_mask : 64'h0);
        b_loc_pre = (b_loc_i & val_mask) | ((out_sel && (phase_i == 1'b0)) ? sign_mask : 64'h0);
        b_rem_pre = (b_rem_i & val_mask) | ((out_sel && (phase_i == 1'b1)) ? sign_mask : 64'h0);

        p_perm     = (level == 3'd0) ? fn_apply_pi(p_loc_pre, packed_f, width) : a_loc_i;
        b_loc_perm = (level == 3'd0) ? fn_apply_pi(b_loc_pre, packed_f, width) : b_loc_i;
        b_rem_perm = (level == 3'd0) ? fn_apply_pi(b_rem_pre, packed_f, width) : b_rem_i;

        spk_om = fn_spk_out_mask(width, level);

        // operations that use a 32-bit random word
        span32 = (op_i == OP_MASKAND32) ||
                 ((op_i == OP_MASKSTEP) && (mode == 1'b0) &&
                  ((level > 3'd0) || (packed_f == 1'b0) || (width == 2'd3)));
        r_eff  = span32 ? {32'h0000_0000, rng_i[31:0]} : rng_i;

        a_loc          = 64'h0;
        b_loc          = 64'h0;
        b_rem          = 64'h0;
        bypass_in      = 64'h0;
        do_compress_s1 = 1'b0;

        case (op_i)
            OP_MASKAND64: begin
                a_loc = a_loc_i;
                b_loc = b_loc_i;
                b_rem = b_rem_i;
            end
            OP_MASKAND32: begin
                a_loc = {32'h0000_0000, a_loc_i[31:0]};
                b_loc = {32'h0000_0000, b_loc_i[31:0]};
                b_rem = {32'h0000_0000, b_rem_i[31:0]};
            end
            OP_MASKSTEP: begin
                if (mode == 1'b0) begin
                    a_loc          = (p_perm >> fold_sh) & fold_lo;
                    b_loc          = b_loc_perm & fold_lo;
                    b_rem          = b_rem_perm & fold_lo;
                    bypass_in      = (out_sel == 1'b0) ? ((b_loc_perm >> fold_sh) & fold_lo) : 64'h0;
                    do_compress_s1 = (packed_f == 1'b1) && (level == 3'd0) && (width != 2'd3);
                end else begin
                    a_loc     = a_loc_i & spk_om;
                    b_loc     = fn_spk_fanout(b_loc_i, width, level);
                    b_rem     = fn_spk_fanout(b_rem_i, width, level);
                    bypass_in = (out_sel == 1'b0) ? b_loc_i : (a_loc_i & (~spk_om));
                end
            end
            default: begin
                a_loc = 64'h0;
                b_loc = 64'h0;
                b_rem = 64'h0;
            end
        endcase
    end

    logic        valid_s1_r, do_compress_r;
    logic [1:0]  width_s1_r;
    logic [63:0] s_cross_r, p_loc_r, a_loc_r, bypass_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s1_r    <= 1'b0;
            s_cross_r     <= 64'h0;
            p_loc_r       <= 64'h0;
            a_loc_r       <= 64'h0;
            bypass_r      <= 64'h0;
            do_compress_r <= 1'b0;
            width_s1_r    <= 2'd0;
        end else if (!valid_i || flush_zero_i) begin
            valid_s1_r    <= 1'b0;
            s_cross_r     <= 64'h0;
            p_loc_r       <= 64'h0;
            a_loc_r       <= 64'h0;
            bypass_r      <= 64'h0;
            do_compress_r <= 1'b0;
            width_s1_r    <= 2'd0;
        end else begin
            valid_s1_r    <= 1'b1;
            s_cross_r     <= b_rem ^ r_eff;
            p_loc_r       <= (a_loc & b_loc) ^ ((~a_loc) & r_eff);
            a_loc_r       <= a_loc;
            bypass_r      <= bypass_in;
            do_compress_r <= do_compress_s1;
            width_s1_r    <= width;
        end
    end

    // stage 2
    logic        valid_s2_r, do_compress_s2;
    logic [1:0]  width_s2_r;
    logic [63:0] w_cross_r, p_bypass_r2;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s2_r     <= 1'b0;
            w_cross_r      <= 64'h0;
            p_bypass_r2    <= 64'h0;
            do_compress_s2 <= 1'b0;
            width_s2_r     <= 2'd0;
        end else begin
            valid_s2_r     <= valid_s1_r;
            w_cross_r      <= a_loc_r & s_cross_r;
            p_bypass_r2    <= p_loc_r ^ bypass_r;
            do_compress_s2 <= do_compress_r;
            width_s2_r     <= width_s1_r;
        end
    end

    // stage 3: sum, and compression of packed values after level 0
    logic [63:0] res_raw, c1, c2, c3;

    always_comb begin
        res_raw = p_bypass_r2 ^ w_cross_r;
        if (FULL_CONFIG_A) begin
            c1 = (do_compress_s2 && (width_s2_r == 2'd0))
                    ? ((res_raw ^ (res_raw >> 4))  & 64'h00FF_00FF_00FF_00FF) : res_raw;
            c2 = (do_compress_s2 && (width_s2_r <= 2'd1))
                    ? ((c1      ^ (c1      >> 8))  & 64'h0000_FFFF_0000_FFFF) : c1;
            c3 = (do_compress_s2 && (width_s2_r <= 2'd2))
                    ? ((c2      ^ (c2      >> 16)) & 64'h0000_0000_FFFF_FFFF) : c2;
        end else begin
            c1 = res_raw;
            c2 = res_raw;
            c3 = (do_compress_s2 && (width_s2_r == 2'd2))
                    ? ((res_raw ^ (res_raw >> 16)) & 64'h0000_0000_FFFF_FFFF) : res_raw;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
            res_o   <= 64'h0;
        end else begin
            valid_o <= valid_s2_r;
            res_o   <= c3;
        end
    end

endmodule
