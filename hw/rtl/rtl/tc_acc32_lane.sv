// Accumulate lane of the existing 32-bit MMA: d = c + f. Table 1 subtracts it from the LATC lane.
module tc_acc32_lane (
  input  logic        clk,
  input  logic        en,
  input  logic [31:0] f,
  input  logic [31:0] c,
  output logic [31:0] d
);
  always_ff @(posedge clk) begin
    if (en) d <= c + f;
  end
endmodule
