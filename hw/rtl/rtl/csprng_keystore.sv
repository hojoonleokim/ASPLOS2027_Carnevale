// The 11 round keys of the context key of an SM, read by all AES engines.
// key_valid falls with the first write of an install and rises with the last one (install_ack).
// invalidate clears key_valid; zeroize also clears the keys.
module csprng_keystore (
  input  logic               clk,
  input  logic               rst,
  // from csprng_keyexpand
  input  logic               wr_v,
  input  logic [3:0]         wr_idx,
  input  logic [127:0]       wr_rk,
  input  logic               wr_begin,
  input  logic               wr_done,
  input  logic               invalidate,
  input  logic               zeroize,
  // to the AES engines
  output logic [10:0][127:0] rk,
  output logic               key_valid,
  output logic               install_ack
);
  logic [127:0] rk_q [11];
  logic         valid_q;

  always_ff @(posedge clk) begin
    if (zeroize) begin
      for (int i = 0; i < 11; i++) rk_q[i] <= '0;
    end else if (wr_v) begin
      rk_q[wr_idx] <= wr_rk;
    end
  end
  always_ff @(posedge clk) begin
    if (rst || zeroize || invalidate)  valid_q <= 1'b0;
    else if (wr_v && wr_begin)         valid_q <= 1'b0;
    else if (wr_v && wr_done)          valid_q <= 1'b1;
  end
  always_comb begin
    for (int i = 0; i < 11; i++) rk[i] = rk_q[i];
  end
  assign key_valid   = valid_q;
  assign install_ack = wr_v & wr_done & ~zeroize;
endmodule
