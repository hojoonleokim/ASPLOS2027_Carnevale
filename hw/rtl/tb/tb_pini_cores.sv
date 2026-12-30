// Testbench of pini_logic_lane64, pini_arith_lane64 and pini_subpart_top with the vectors of gen_pini_vectors.py (+VECD=folder).
`timescale 1ns/1ps

module tb_pini_cores;

    localparam int N_LOGIC = 1984;
    localparam int N_ARITH = 1760;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #5 clk = ~clk;

    // logic lane
    logic        lg_valid_i, lg_flush_i, lg_phase_i, lg_valid_o;
    logic [1:0]  lg_op_i;
    logic [7:0]  lg_imm8_i;
    logic [63:0] lg_a_loc_i, lg_b_loc_i, lg_b_rem_i, lg_rng_i, lg_res_o;

    pini_logic_lane64 #(
        .FULL_CONFIG_A (1'b1)
    ) dut_logic (
        .clk          (clk),
        .rst_n        (rst_n),
        .valid_i      (lg_valid_i),
        .flush_zero_i (lg_flush_i),
        .op_i         (lg_op_i),
        .phase_i      (lg_phase_i),
        .imm8_i       (lg_imm8_i),
        .a_loc_i      (lg_a_loc_i),
        .b_loc_i      (lg_b_loc_i),
        .b_rem_i      (lg_b_rem_i),
        .rng_i        (lg_rng_i),
        .valid_o      (lg_valid_o),
        .res_o        (lg_res_o)
    );

    // arithmetic lane
    logic        ar_valid_i, ar_flush_i, ar_phase_i, ar_exp_rng_i, ar_valid_o;
    logic [1:0]  ar_op_i;
    logic [5:0]  ar_k_i;
    logic [63:0] ar_a_loc_i, ar_b_loc_i, ar_b_rem_i, ar_res_o;
    logic [31:0] ar_rw_i, ar_rhi_i, ar_rlo_i;

    pini_arith_lane64 #(
        .OPT_DUAL_RAND_MUL (1'b0)
    ) dut_arith (
        .clk          (clk),
        .rst_n        (rst_n),
        .valid_i      (ar_valid_i),
        .flush_zero_i (ar_flush_i),
        .op_i         (ar_op_i),
        .phase_i      (ar_phase_i),
        .exp_rng_i    (ar_exp_rng_i),
        .k_i          (ar_k_i),
        .a_loc_i      (ar_a_loc_i),
        .b_loc_i      (ar_b_loc_i),
        .b_rem_i      (ar_b_rem_i),
        .rw_i         (ar_rw_i),
        .rng_hi_i     (ar_rhi_i),
        .rng_lo_i     (ar_rlo_i),
        .rng_s_i      (64'h0),
        .valid_o      (ar_valid_o),
        .res_o        (ar_res_o)
    );

    // sub-partition
    logic             sp_csprng_vld, sp_csprng_rdy;
    logic [127:0]     sp_csprng_dat;
    logic             sp_lg_vld, sp_lg_phase, sp_lg_slice, sp_lg_rdy;
    logic [15:0]      sp_lg_mask, sp_lg_vld_o;
    logic [1:0]       sp_lg_op;
    logic [7:0]       sp_lg_imm8;
    logic [3:0]       sp_lg_wid;
    logic [16*64-1:0] sp_lg_a, sp_lg_b, sp_lg_br, sp_lg_res;
    logic             sp_ar_vld, sp_ar_phase, sp_ar_exp, sp_ar_rdy;
    logic [3:0]       sp_ar_mask, sp_ar_vld_o, sp_ar_wid;
    logic [1:0]       sp_ar_op;
    logic [5:0]       sp_ar_k;
    logic [2:0]       sp_ar_slice;
    logic [4*64-1:0]  sp_ar_a, sp_ar_b, sp_ar_br, sp_ar_res;
    logic [6:0]       sp_fifo_cnt;
    logic             sp_err_p0, sp_err_p1;

    pini_subpart_top #(
        .FULL_CONFIG_A     (1'b1),
        .OPT_DUAL_RAND_MUL (1'b0),
        .NUM_WARPS         (16),
        .PAIR_TAG_BITS     (0)
    ) dut_subpart (
        .clk                      (clk),
        .rst_n                    (rst_n),
        .csprng_valid_i           (sp_csprng_vld),
        .csprng_data_i            (sp_csprng_dat),
        .csprng_ready_o           (sp_csprng_rdy),
        .lg_valid_i               (sp_lg_vld),
        .lg_active_mask_i         (sp_lg_mask),
        .lg_op_i                  (sp_lg_op),
        .lg_phase_i               (sp_lg_phase),
        .lg_imm8_i                (sp_lg_imm8),
        .lg_slice_i               (sp_lg_slice),
        .lg_warp_id_i             (sp_lg_wid),
        .lg_pair_id_i             (1'b0),
        .lg_a_loc_i               (sp_lg_a),
        .lg_b_loc_i               (sp_lg_b),
        .lg_b_rem_i               (sp_lg_br),
        .lg_ready_o               (sp_lg_rdy),
        .lg_valid_o               (sp_lg_vld_o),
        .lg_res_o                 (sp_lg_res),
        .ar_valid_i               (sp_ar_vld),
        .ar_active_mask_i         (sp_ar_mask),
        .ar_op_i                  (sp_ar_op),
        .ar_phase_i               (sp_ar_phase),
        .ar_exp_rng_i             (sp_ar_exp),
        .ar_k_i                   (sp_ar_k),
        .ar_slice_i               (sp_ar_slice),
        .ar_warp_id_i             (sp_ar_wid),
        .ar_pair_id_i             (1'b0),
        .ar_a_loc_i               (sp_ar_a),
        .ar_b_loc_i               (sp_ar_b),
        .ar_b_rem_i               (sp_ar_br),
        .ar_ready_o               (sp_ar_rdy),
        .ar_valid_o               (sp_ar_vld_o),
        .ar_res_o                 (sp_ar_res),
        .fifo_count_qwords_o      (sp_fifo_cnt),
        .err_illegal_p0_reentry_o (sp_err_p0),
        .err_unmatched_p1_o       (sp_err_p1)
    );

    // vectors
    logic [271:0] mem_logic_stim [0:N_LOGIC-1];
    logic [63:0]  mem_logic_exp  [0:N_LOGIC-1];

    logic [303:0] mem_arith_stim [0:N_ARITH-1];
    logic [63:0]  mem_arith_exp  [0:N_ARITH-1];

    string vec_dir;
    int    err_logic = 0;
    int    err_arith = 0;
    int    err_sp    = 0;

    initial begin
        if (!$value$plusargs("VECD=%s", vec_dir))
            vec_dir = "vectors/pini";

        $readmemh({vec_dir, "/stim_pini_logic_lane64.hex"}, mem_logic_stim);
        $readmemh({vec_dir, "/exp_pini_logic_lane64.hex"},  mem_logic_exp);
        $readmemh({vec_dir, "/stim_pini_arith_lane64.hex"}, mem_arith_stim);
        $readmemh({vec_dir, "/exp_pini_arith_lane64.hex"},  mem_arith_exp);

        rst_n         = 1'b0;
        lg_valid_i    = 1'b0; lg_flush_i = 1'b0; lg_op_i = 2'd0; lg_phase_i = 1'b0;
        lg_imm8_i     = 8'h0; lg_a_loc_i = 64'h0; lg_b_loc_i = 64'h0; lg_b_rem_i = 64'h0; lg_rng_i = 64'h0;
        ar_valid_i    = 1'b0; ar_flush_i = 1'b0; ar_op_i = 2'd0; ar_phase_i = 1'b0;
        ar_exp_rng_i  = 1'b0; ar_k_i = 6'd0; ar_a_loc_i = 64'h0; ar_b_loc_i = 64'h0; ar_b_rem_i = 64'h0;
        ar_rw_i       = 32'h0; ar_rhi_i = 32'h0; ar_rlo_i = 32'h0;
        sp_csprng_vld = 1'b0; sp_csprng_dat = 128'h0;
        sp_lg_vld     = 1'b0; sp_lg_mask = 16'hFFFF; sp_lg_op = 2'd0; sp_lg_phase = 1'b0;
        sp_lg_imm8    = 8'h0; sp_lg_slice = 1'b0; sp_lg_wid = 4'd0;
        sp_lg_a       = '0;   sp_lg_b = '0; sp_lg_br = '0;
        sp_ar_vld     = 1'b0; sp_ar_mask = 4'hF; sp_ar_op = 2'd0; sp_ar_phase = 1'b0;
        sp_ar_exp     = 1'b0; sp_ar_k = 6'd16; sp_ar_slice = 3'd0; sp_ar_wid = 4'd0;
        sp_ar_a       = '0;   sp_ar_b = '0; sp_ar_br = '0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // logic lane, one vector per cycle, result after 3 edges
        for (int cyc = 0; cyc < N_LOGIC + 2; cyc++) begin
            @(negedge clk);
            if (cyc < N_LOGIC) begin
                lg_valid_i = 1'b1;
                lg_flush_i = 1'b0;
                lg_op_i    = mem_logic_stim[cyc][269:268];
                lg_phase_i = mem_logic_stim[cyc][264];
                lg_imm8_i  = mem_logic_stim[cyc][263:256];
                lg_a_loc_i = mem_logic_stim[cyc][255:192];
                lg_b_loc_i = mem_logic_stim[cyc][191:128];
                lg_b_rem_i = mem_logic_stim[cyc][127:64];
                lg_rng_i   = mem_logic_stim[cyc][63:0];
            end else begin
                lg_valid_i = 1'b0;
                lg_flush_i = 1'b1;
            end

            @(posedge clk);
            #1;

            // result
            if (cyc >= 2) begin
                int idx3;
                idx3 = cyc - 2;
                if (lg_valid_o !== 1'b1 || lg_res_o !== mem_logic_exp[idx3]) begin
                    $display("[FAIL LOGIC] vec=%0d valid_o=%b got=%016x exp=%016x",
                             idx3, lg_valid_o, lg_res_o, mem_logic_exp[idx3]);
                    err_logic++;
                end
                // the high half of a 32-bit MaskAnd is zero
                if (mem_logic_stim[idx3][269:268] == 2'd1 && lg_res_o[63:32] !== 32'h0) begin
                    $display("[FAIL LOGIC MASKAND32 UPPER32] vec=%0d res_o=%016x", idx3, lg_res_o);
                    err_logic++;
                end
            end
        end

        // arithmetic lane, one vector per cycle, result after 4 edges
        for (int cyc = 0; cyc < N_ARITH + 3; cyc++) begin
            @(negedge clk);
            if (cyc < N_ARITH) begin
                ar_valid_i   = 1'b1;
                ar_flush_i   = 1'b0;
                ar_op_i      = mem_arith_stim[cyc][301:300];
                ar_phase_i   = mem_arith_stim[cyc][296];
                ar_exp_rng_i = mem_arith_stim[cyc][297];
                ar_k_i       = mem_arith_stim[cyc][293:288];
                ar_a_loc_i   = mem_arith_stim[cyc][287:224];
                ar_b_loc_i   = mem_arith_stim[cyc][223:160];
                ar_b_rem_i   = mem_arith_stim[cyc][159:96];
                ar_rw_i      = mem_arith_stim[cyc][95:64];
                ar_rhi_i     = mem_arith_stim[cyc][63:32];
                ar_rlo_i     = mem_arith_stim[cyc][31:0];
            end else begin
                ar_valid_i   = 1'b0;
                ar_flush_i   = 1'b1;
            end

            @(posedge clk);
            #1;

            // result
            if (cyc >= 3) begin
                int idx4;
                idx4 = cyc - 3;
                if (ar_valid_o !== 1'b1 || ar_res_o !== mem_arith_exp[idx4]) begin
                    $display("[FAIL ARITH] vec=%0d op=%0d valid_o=%b got=%016x exp=%016x",
                             idx4, mem_arith_stim[idx4][301:300], ar_valid_o, ar_res_o, mem_arith_exp[idx4]);
                    err_arith++;
                end
            end
        end

        // sub-partition
        // 16 words into the FIFO
        for (int q = 0; q < 16; q++) begin
            @(negedge clk);
            sp_csprng_vld = 1'b1;
            sp_csprng_dat = {32'(32'hA000_0000 + q*4 + 3), 32'(32'hA000_0000 + q*4 + 2),
                             32'(32'hA000_0000 + q*4 + 1), 32'(32'hA000_0000 + q*4 + 0)};
            @(posedge clk);
        end
        @(negedge clk);
        sp_csprng_vld = 1'b0;
        #1;
        if (sp_fifo_cnt !== 7'd16) begin
            $display("[FAIL SUBPART FIFO] expected count=16 got=%0d", sp_fifo_cnt);
            err_sp++;
        end

        // P0 of a 64-bit MaskAnd takes 8 words
        @(negedge clk);
        sp_lg_vld   = 1'b1;
        sp_lg_op    = 2'd0;
        sp_lg_phase = 1'b0;
        sp_lg_slice = 1'b0;
        sp_lg_wid   = 4'd3;
        sp_lg_mask  = 16'hFFFF;
        for (int ln = 0; ln < 16; ln++) begin
            sp_lg_a[ln*64 +: 64]  = 64'h0123_4567_89AB_CDEF ^ ln;
            sp_lg_b[ln*64 +: 64]  = 64'hFEDC_BA98_7654_3210 ^ ln;
            sp_lg_br[ln*64 +: 64] = 64'h1111_2222_3333_4444 ^ ln;
        end
        @(posedge clk);
        #1;
        if (sp_fifo_cnt !== 7'd8) begin
            $display("[FAIL SUBPART BURST POP] expected count=8 after 1024b pop, got=%0d", sp_fifo_cnt);
            err_sp++;
        end

        // its P1 in the next cycle has to wait for one cycle
        @(negedge clk);
        sp_lg_phase = 1'b1;
        #1;
        if (sp_lg_rdy !== 1'b0) begin
            $display("[FAIL SUBPART STALL] expected lg_ready_o==0 for a P1 right after its P0");
            err_sp++;
        end
        @(posedge clk);
        #1;
        // then it is accepted and takes no words
        if (sp_lg_rdy !== 1'b1) begin
            $display("[FAIL SUBPART STALL] expected lg_ready_o==1 one cycle later");
            err_sp++;
        end
        @(posedge clk);
        #1;
        if (sp_fifo_cnt !== 7'd8) begin
            $display("[FAIL SUBPART P1 POP] expected 0 FIFO pop on .P1 (count=8), got=%0d", sp_fifo_cnt);
            err_sp++;
        end
        @(negedge clk);
        sp_lg_vld = 1'b0;
        repeat (5) @(posedge clk);

        $display("[TB_PINI_CORES] logic_vecs=%0d err_logic=%0d | arith_vecs=%0d err_arith=%0d | err_subpart=%0d",
                 N_LOGIC, err_logic, N_ARITH, err_arith, err_sp);
        if (err_logic != 0 || err_arith != 0 || err_sp != 0) begin
            $fatal(1, "[TB_PINI_CORES] FAILED");
        end else begin
            $display("[TB_PINI_CORES] PASS: logic lane, arithmetic lane, sub-partition");
            $finish;
        end
    end

endmodule
