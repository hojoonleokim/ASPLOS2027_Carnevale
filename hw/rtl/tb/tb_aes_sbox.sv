// Testbench of aes_sbox: the three implementations for all 256 inputs against sbox.memh, and four values of FIPS-197.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/sbox"
`endif

module tb_aes_sbox;
  `include "params.svh"

  logic [7:0] x;
  logic [7:0] y_lut, y_tower, y_bp;
  logic [7:0] ref_tab [TB_N];
  int errors = 0;

  aes_sbox #(.SBOX_IMPL(0)) u_lut   (.x(x), .y(y_lut));
  aes_sbox #(.SBOX_IMPL(1)) u_tower (.x(x), .y(y_tower));
  aes_sbox #(.SBOX_IMPL(2)) u_bp    (.x(x), .y(y_bp));

  initial begin
    $readmemh({`VEC_DIR, "/sbox.memh"}, ref_tab);
    if (ref_tab[8'h00] !== 8'h63 || ref_tab[8'h01] !== 8'h7c ||
        ref_tab[8'h53] !== 8'hed || ref_tab[8'hff] !== 8'h16) begin
      $display("  golden table fails the FIPS-197 anchors");
      errors++;
    end
    for (int i = 0; i < TB_N; i++) begin
      x = i[7:0];
      #1;
      if (y_lut !== ref_tab[i]) begin
        errors++;
        if (errors <= 8) $display("  MISMATCH lut   S(%02x): got %02x exp %02x", i, y_lut, ref_tab[i]);
      end
      if (y_tower !== ref_tab[i]) begin
        errors++;
        if (errors <= 8) $display("  MISMATCH tower S(%02x): got %02x exp %02x", i, y_tower, ref_tab[i]);
      end
      if (y_bp !== ref_tab[i]) begin
        errors++;
        if (errors <= 8) $display("  MISMATCH bp    S(%02x): got %02x exp %02x", i, y_bp, ref_tab[i]);
      end
    end
    if (errors == 0)
      $display("[PASS] %s : aes_sbox lut + tower + bp exhaustive 256/256 + FIPS anchors", `VEC_DIR);
    else
      $display("[FAIL] %s : %0d mismatches", `VEC_DIR, errors);
    $finish;
  end

  initial begin
    #100000;
    $display("[FAIL] TIMEOUT %s", `VEC_DIR);
    $finish;
  end
endmodule
