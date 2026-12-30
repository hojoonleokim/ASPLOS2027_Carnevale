// One AES round (combinational): SubBytes, ShiftRows, MixColumns (not with LAST = 1), AddRoundKey.
// Byte i of FIPS-197 is bits [127-8i -: 8].
module aes_round #(
  parameter bit LAST      = 1'b0,
  parameter int SBOX_IMPL = 1
)(
  input  logic [127:0] s,
  input  logic [127:0] rk,
  output logic [127:0] o
);
  function automatic logic [7:0] xtime(input logic [7:0] a);
    return {a[6:0], 1'b0} ^ (a[7] ? 8'h1b : 8'h00);
  endfunction

  logic [7:0] sb  [16];   // after SubBytes
  logic [7:0] sr  [16];   // after ShiftRows
  logic [7:0] mc  [16];   // after MixColumns

  generate
    for (genvar i = 0; i < 16; i++) begin : g_sb
      aes_sbox #(.SBOX_IMPL(SBOX_IMPL)) u_sbox (.x(s[127-8*i -: 8]), .y(sb[i]));
    end
  endgenerate

  always_comb begin
    for (int c = 0; c < 4; c++)
      for (int r = 0; r < 4; r++)
        sr[r + 4*c] = sb[r + 4*((c + r) % 4)];
  end

  generate
    if (LAST) begin : g_nomix
      always_comb for (int i = 0; i < 16; i++) mc[i] = sr[i];
    end else begin : g_mix
      always_comb begin
        for (int c = 0; c < 4; c++) begin : col
          logic [7:0] a0, a1, a2, a3;
          a0 = sr[4*c+0]; a1 = sr[4*c+1]; a2 = sr[4*c+2]; a3 = sr[4*c+3];
          mc[4*c+0] = xtime(a0) ^ (xtime(a1) ^ a1) ^ a2 ^ a3;
          mc[4*c+1] = a0 ^ xtime(a1) ^ (xtime(a2) ^ a2) ^ a3;
          mc[4*c+2] = a0 ^ a1 ^ xtime(a2) ^ (xtime(a3) ^ a3);
          mc[4*c+3] = (xtime(a0) ^ a0) ^ a1 ^ a2 ^ xtime(a3);
        end
      end
    end
  endgenerate

  always_comb begin
    for (int i = 0; i < 16; i++)
      o[127-8*i -: 8] = mc[i] ^ rk[127-8*i -: 8];
  end
endmodule
