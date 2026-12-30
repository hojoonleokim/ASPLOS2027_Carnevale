// AES-128 key schedule: writes the context key to csprng_keystore, one round key per cycle, 11 cycles.
// install_ok = 1 when no block is in flight under the old key.
module csprng_keyexpand #(
  parameter int SBOX_IMPL = 2
)(
  input  logic         clk,
  input  logic         rst,
  input  logic         kl_valid,
  output logic         kl_ready,
  input  logic [127:0] kl_key,
  input  logic         install_ok,
  output logic         busy,
  output logic         wr_v,
  output logic [3:0]   wr_idx,
  output logic [127:0] wr_rk,
  output logic         wr_begin,
  output logic         wr_done
);
  localparam logic [127:0] RCON_PK = {8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h36, 8'h1b, 8'h80,
                                      8'h40, 8'h20, 8'h10, 8'h08, 8'h04, 8'h02, 8'h01, 8'h00};
  logic [3:0]   cnt_q;         // round key being computed (1 to 10), 0 = idle
  logic [127:0] cur_q;         // last round key written
  logic [127:0] ke_o;
  logic         accept;

  aes_keyexp_step #(.SBOX_IMPL(SBOX_IMPL)) u_ke (.k(cur_q), .rcon(RCON_PK[8*cnt_q +: 8]), .kn(ke_o));

  assign busy     = (cnt_q != 4'd0);
  assign kl_ready = ~busy & install_ok;
  assign accept   = kl_valid & kl_ready;

  always_ff @(posedge clk) begin
    if (rst) begin
      cnt_q <= 4'd0; cur_q <= '0;
    end else if (accept) begin
      cnt_q <= 4'd1; cur_q <= kl_key;
    end else if (busy) begin
      cur_q <= ke_o;
      cnt_q <= (cnt_q == 4'd10) ? 4'd0 : cnt_q + 4'd1;
    end else begin
      cur_q <= '0;               // no copy of the key remains
    end
  end

  // round key 0 in the accept cycle, then round key cnt_q
  assign wr_v     = accept | busy;
  assign wr_idx   = accept ? 4'd0 : cnt_q;
  assign wr_rk    = accept ? kl_key : ke_o;
  assign wr_begin = accept;
  assign wr_done  = busy & (cnt_q == 4'd10);
endmodule
