// Random-word FIFO of one sub-partition: 8 banks of 128 bits; one 128-bit word in and up to 8 words out per cycle.
// rd_ready_o = 1 when rd_qwords_i words are stored.
`timescale 1ns/1ps

module pini_rng_fifo #(
    parameter int NUM_BANKS   = 8,   // largest read: 8 x 128 bits
    parameter int BANK_DEPTH  = 8    // rows per bank
)(
    input  logic                 clk,
    input  logic                 rst_n,

    // write
    input  logic                 wr_valid_i,
    input  logic [127:0]         wr_data_i,
    output logic                 wr_ready_o,

    // read
    input  logic                 rd_en_i,
    input  logic [3:0]           rd_qwords_i,   // 128-bit words to read, 0 to 8
    output logic                 rd_ready_o,
    output logic [1023:0]        rd_data_o,     // word 0 in the low bits
    output logic [6:0]           count_qwords_o // words stored
);

    localparam int TOTAL_QWORDS = NUM_BANKS * BANK_DEPTH;
    localparam int PTR_W        = $clog2(TOTAL_QWORDS);
    localparam int ROW_W        = $clog2(BANK_DEPTH);
    localparam int BANK_W       = $clog2(NUM_BANKS);

    logic [127:0] bank_mem [0:NUM_BANKS-1][0:BANK_DEPTH-1];

    logic [PTR_W-1:0] wr_ptr_r, rd_ptr_r;
    logic [PTR_W:0]   count_r;

    assign count_qwords_o = count_r;
    assign wr_ready_o     = (count_r < TOTAL_QWORDS);
    assign rd_ready_o     = (count_r >= {3'd0, rd_qwords_i});

    wire do_wr = wr_valid_i && wr_ready_o;
    wire do_rd = rd_en_i && (rd_qwords_i != 4'd0) && rd_ready_o;

    // read all banks and rotate
    logic [127:0] bank_rd_raw [0:NUM_BANKS-1];
    logic [2:0]   rd_bank_base;
    logic [ROW_W-1:0] rd_row_base;

    assign rd_bank_base = rd_ptr_r[BANK_W-1:0];
    assign rd_row_base  = rd_ptr_r[PTR_W-1:BANK_W];

    always_comb begin : comb_bank_read
        logic [ROW_W-1:0] row_idx;
        logic [2:0]       phys_bank;
        for (int b = 0; b < NUM_BANKS; b = b + 1) begin
            // banks below the first one are in the next row
            row_idx        = (3'(b) < rd_bank_base) ? (rd_row_base + 3'd1) : rd_row_base;
            bank_rd_raw[b] = bank_mem[b][row_idx];
        end
        for (int k = 0; k < NUM_BANKS; k = k + 1) begin
            phys_bank               = rd_bank_base + 3'(k);
            rd_data_o[k*128 +: 128] = bank_rd_raw[phys_bank];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr_r <= '0;
            rd_ptr_r <= '0;
            count_r  <= '0;
            for (int b = 0; b < NUM_BANKS; b = b + 1)
                for (int r = 0; r < BANK_DEPTH; r = r + 1)
                    bank_mem[b][r] <= 128'h0;
        end else begin
            if (do_wr) begin
                bank_mem[wr_ptr_r[BANK_W-1:0]][wr_ptr_r[PTR_W-1:BANK_W]] <= wr_data_i;
                wr_ptr_r <= wr_ptr_r + 6'd1;
            end
            if (do_rd) begin
                rd_ptr_r <= rd_ptr_r + {2'b00, rd_qwords_i};
            end
            count_r <= count_r + (do_wr ? 7'd1 : 7'd0) - (do_rd ? {3'b000, rd_qwords_i} : 7'd0);
        end
    end

endmodule
