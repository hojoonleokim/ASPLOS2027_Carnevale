// AES S-box. SBOX_IMPL: 0 = table, 1 = composite field (aes_sbox_tower), 2 = Boyar-Peralta (aes_sbox_bp).
module aes_sbox #(
  parameter int SBOX_IMPL = 1
)(
  input  logic [7:0] x,
  output logic [7:0] y
);
  generate
    if (SBOX_IMPL == 0) begin : g_lut
      aes_sbox_lut u_lut (.x(x), .y(y));
    end else if (SBOX_IMPL == 2) begin : g_bp
      aes_sbox_bp u_bp (.x(x), .y(y));
    end else begin : g_tower
      aes_sbox_tower u_tower (.x(x), .y(y));
    end
  endgenerate
endmodule
