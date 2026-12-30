// Iterative AES-128 encryption: one round per cycle, round keys computed on the fly, 11 cycles per block.
// start is ignored while busy = 1. dout is valid with done and stays until the next start.
module aes128_iter #(
  parameter int SBOX_IMPL = 1
)(
  input  logic         clk,
  input  logic         rst,
  input  logic         start,
  input  logic [127:0] key,
  input  logic [127:0] din,
  output logic         busy,
  output logic         done,
  output logic [127:0] dout
);
  // byte i = round constant of round key i
  localparam logic [127:0] RCON_PK = {8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h36, 8'h1b, 8'h80,
                                      8'h40, 8'h20, 8'h10, 8'h08, 8'h04, 8'h02, 8'h01, 8'h00};

  function automatic logic [7:0] xtime(input logic [7:0] a);
    return {a[6:0], 1'b0} ^ (a[7] ? 8'h1b : 8'h00);
  endfunction

  logic [127:0] st_q, rk_q, ke_in, ke_o;
  logic [7:0]   ke_rcon;
  logic [3:0]   cnt_q;          // next round (1 to 10); rk_q is its key
  logic         busy_q, done_q;
  logic         last;

  assign busy = busy_q;
  assign done = done_q;
  assign dout = st_q;
  assign last = (cnt_q == 4'd10);

  assign ke_in   = busy_q ? rk_q : key;
  assign ke_rcon = busy_q ? RCON_PK[8*(cnt_q + 4'd1) +: 8] : 8'h01;
  aes_keyexp_step #(.SBOX_IMPL(SBOX_IMPL)) u_ke (.k(ke_in), .rcon(ke_rcon), .kn(ke_o));

  // one round
  logic [7:0] sb [16];
  logic [7:0] sr [16];
  logic [7:0] mc [16];
  logic [127:0] rnd_o;

  generate
    for (genvar i = 0; i < 16; i++) begin : g_sb
      aes_sbox #(.SBOX_IMPL(SBOX_IMPL)) u_sbox (.x(st_q[127-8*i -: 8]), .y(sb[i]));
    end
  endgenerate

  always_comb begin
    for (int c = 0; c < 4; c++)
      for (int r = 0; r < 4; r++)
        sr[r + 4*c] = sb[r + 4*((c + r) % 4)];
    for (int c = 0; c < 4; c++) begin : col
      logic [7:0] a0, a1, a2, a3;
      a0 = sr[4*c+0]; a1 = sr[4*c+1]; a2 = sr[4*c+2]; a3 = sr[4*c+3];
      if (last) begin
        mc[4*c+0] = a0; mc[4*c+1] = a1; mc[4*c+2] = a2; mc[4*c+3] = a3;
      end else begin
        mc[4*c+0] = xtime(a0) ^ (xtime(a1) ^ a1) ^ a2 ^ a3;
        mc[4*c+1] = a0 ^ xtime(a1) ^ (xtime(a2) ^ a2) ^ a3;
        mc[4*c+2] = a0 ^ a1 ^ xtime(a2) ^ (xtime(a3) ^ a3);
        mc[4*c+3] = (xtime(a0) ^ a0) ^ a1 ^ a2 ^ xtime(a3);
      end
    end
    for (int i = 0; i < 16; i++)
      rnd_o[127-8*i -: 8] = mc[i] ^ rk_q[127-8*i -: 8];
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      st_q <= '0; rk_q <= '0; cnt_q <= '0; busy_q <= 1'b0; done_q <= 1'b0;
    end else begin
      done_q <= 1'b0;
      if (busy_q) begin
        st_q <= rnd_o;
        rk_q <= ke_o;
        if (last) begin
          busy_q <= 1'b0;
          done_q <= 1'b1;
        end else begin
          cnt_q <= cnt_q + 4'd1;
        end
      end else if (start) begin
        st_q   <= din ^ key;
        rk_q   <= ke_o;            // round key 1
        cnt_q  <= 4'd1;
        busy_q <= 1'b1;
      end
    end
  end
endmodule
