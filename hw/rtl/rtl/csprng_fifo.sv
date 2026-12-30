// FIFO between an AES engine and a latch pool: 32 blocks of 128 bits = one draw of a warp.
// One block is pushed per cycle. A pop takes all 32 blocks and needs a full FIFO; slot j holds the j-th block pushed.
// flush drops the blocks; zeroize also clears the data.
module csprng_fifo #(
  parameter int FIFO_BLOCKS = 32
)(
  input  logic                                clk,
  input  logic                                rst,
  input  logic                                push_v,
  input  logic [127:0]                        push_blk,
  input  logic                                pop_req,
  output logic                                pop_rdy,
  output logic [FIFO_BLOCKS-1:0][127:0]       pop_data,
  output logic [$clog2(FIFO_BLOCKS):0]        cnt,
  input  logic                                flush,
  input  logic                                zeroize
);
  localparam int PW = $clog2(FIFO_BLOCKS);
  initial begin
    if (FIFO_BLOCKS != 32) $fatal(1, "csprng_fifo: FIFO_BLOCKS must be 32 (one warp draw)");
  end
  logic [127:0] blk_q [FIFO_BLOCKS];
  logic [PW-1:0] wr_q;
  logic [PW:0]   cnt_q;
  logic          pop;

  assign pop_rdy = (cnt_q == FIFO_BLOCKS[PW:0]);
  assign pop     = pop_req & pop_rdy;
  assign cnt     = cnt_q;

  always_ff @(posedge clk) begin
    if (zeroize) begin
      for (int j = 0; j < FIFO_BLOCKS; j++) blk_q[j] <= '0;
    end else if (push_v) begin
      blk_q[wr_q] <= push_blk;
    end
  end
  always_ff @(posedge clk) begin
    if (rst || flush || zeroize) begin
      wr_q <= '0; cnt_q <= '0;
    end else begin
      if (push_v) wr_q <= wr_q + 1'b1;
      cnt_q <= cnt_q + {{PW{1'b0}}, push_v} - (pop ? FIFO_BLOCKS[PW:0] : '0);
    end
  end
  always_comb begin
    for (int j = 0; j < FIFO_BLOCKS; j++) pop_data[j] = blk_q[j];
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (!rst && push_v && cnt_q == FIFO_BLOCKS[PW:0] && !pop)
      $error("csprng_fifo: push into a full buffer (credit gate violated)");
    if (!rst && pop && wr_q != '0)
      $error("csprng_fifo: pop with a non-zero write pointer");
    if (!rst && (flush || zeroize) && push_v)
      $error("csprng_fifo: flush/zeroize while the producer is still pushing (not drained)");
  end
`endif
endmodule
