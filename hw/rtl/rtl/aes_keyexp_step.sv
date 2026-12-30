// One step of the AES-128 key schedule (FIPS-197 5.2): k = round key i, kn = round key i+1, first word in the top bits.
module aes_keyexp_step #(
  parameter int SBOX_IMPL = 1
)(
  input  logic [127:0] k,
  input  logic [7:0]   rcon,
  output logic [127:0] kn
);
  logic [31:0] w0, w1, w2, w3, rot, sub, t, w4, w5, w6, w7;

  assign w0 = k[127:96];
  assign w1 = k[95:64];
  assign w2 = k[63:32];
  assign w3 = k[31:0];
  assign rot = {w3[23:0], w3[31:24]};     // RotWord

  generate
    for (genvar i = 0; i < 4; i++) begin : g_sb
      aes_sbox #(.SBOX_IMPL(SBOX_IMPL)) u_sbox (.x(rot[8*i +: 8]), .y(sub[8*i +: 8]));
    end
  endgenerate

  assign t  = sub ^ {rcon, 24'b0};
  assign w4 = w0 ^ t;
  assign w5 = w1 ^ w4;
  assign w6 = w2 ^ w5;
  assign w7 = w3 ^ w6;
  assign kn = {w4, w5, w6, w7};
endmodule
