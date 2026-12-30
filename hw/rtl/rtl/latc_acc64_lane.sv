// Accumulate lane of the LATC MMA (128 per SM): D = C + (F << 8w) mod 2^64, F = sum of the 64 products of an output.
// f, c and d carry 32 bits per cycle: f the products 0-31, then 32-63 (second = 1); c and d the low word, then the
// high word. One output per two cycles, back to back. second = 0 in every cycle: 32-bit accumulation d = c + F.
//   cycle   0    1     2     3
//   f       F0   F1    F0'   F1'
//   second  0    1     0     1
//   w            w           w'
//   c            C.lo  C.hi  C'.lo
//   d                  D.lo  D.hi
module latc_acc64_lane (
  input  logic        clk,
  input  logic        en,
  input  logic [31:0] f,
  input  logic        second,
  input  logic [2:0]  w,
  input  logic [31:0] c,
  output logic [31:0] d
);
  logic [31:0] r, sum;   // r: first half of F, then the high word of the shifted sum
  logic [63:0] x;
  logic [32:0] a;
  logic        carry;
  assign sum = r + f;
  assign x   = {{32{sum[31]}}, sum} << {w, 3'b000};
  assign a   = {1'b0, c} + {1'b0, second ? x[31:0] : r} + 33'(carry);
  always_ff @(posedge clk) begin
    if (en) begin
      r     <= second ? x[63:32] : f;
      carry <= second & a[32];
      d     <= a[31:0];
    end
  end
endmodule
