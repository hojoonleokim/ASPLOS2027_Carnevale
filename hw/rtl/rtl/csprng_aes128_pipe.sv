// Pipelined AES-128 encryption: one block per cycle, latency 11, in order, with a tag beside each block.
// The round keys rk must not change while blocks are in the pipeline.
module csprng_aes128_pipe #(
  parameter int SBOX_IMPL = 2,
  parameter int TAG_W     = 12
)(
  input  logic                clk,
  input  logic                rst,
  input  logic                in_valid,
  input  logic [127:0]        ctr_blk,
  input  logic [TAG_W-1:0]    in_tag,
  input  logic [10:0][127:0]  rk,          // round keys 0 to 10
  output logic                out_valid,
  output logic [127:0]        rand_blk,
  output logic [TAG_W-1:0]    out_tag
);
  logic [127:0]     st_q  [10];
  logic [TAG_W-1:0] tag_q [10];
  logic             val_q [10];
  logic [127:0]     rnd_o [11];

  generate
    for (genvar i = 1; i <= 10; i++) begin : g_rnd
      aes_round #(.LAST(i == 10), .SBOX_IMPL(SBOX_IMPL)) u_round (
        .s(st_q[i-1]), .rk(rk[i]), .o(rnd_o[i]));
    end
  endgenerate

  always_ff @(posedge clk) begin
    if (rst) begin
      for (int i = 0; i < 10; i++) begin
        st_q[i] <= '0; tag_q[i] <= '0; val_q[i] <= 1'b0;
      end
      rand_blk <= '0; out_tag <= '0; out_valid <= 1'b0;
    end else begin
      val_q[0] <= in_valid;
      if (in_valid) begin
        st_q[0]  <= ctr_blk ^ rk[0];
        tag_q[0] <= in_tag;
      end
      for (int i = 1; i < 10; i++) begin
        val_q[i] <= val_q[i-1];
        if (val_q[i-1]) begin
          st_q[i]  <= rnd_o[i];
          tag_q[i] <= tag_q[i-1];
        end
      end
      out_valid <= val_q[9];
      if (val_q[9]) begin
        rand_blk <= rnd_o[10];
        out_tag  <= tag_q[9];
      end
    end
  end
endmodule
