// Counter generator of one AES engine, which serves STREAMS sub-partitions.
//   streamed  {1, sm_id, sub-partition, counter}: refills a FIFO while fifo_cnt + blocks in flight < 32
//   indexed   {0, site, sequence, element}: 32 lanes in 32 cycles, with priority over the streamed blocks
// The stream counters continue over a rekey, and zeroize clears them. After the last value ctr_wrap stops the streams.
// An active lane with elem[63:47] != 0 raises fault.
// Tag of a block: {indexed, to_latch, sub-partition[2], entry[2], lane[5], active}.
module csprng_ctr
  import pkg_carnevale::*;
#(
  parameter int STREAMS = 1,          // 4 / AES_ENGINES
  parameter int SP_BASE = 0,          // sub-partition of stream 0
  parameter int TAG_W   = 12
)(
  input  logic                              clk,
  input  logic                              rst,
  input  logic [SM_ID_W-1:0]                sm_id,
  input  logic                              key_valid,
  input  logic                              zeroize,
  // blocks in the FIFO of each stream
  input  logic [STREAMS-1:0][5:0]           fifo_cnt,
  // indexed requests
  input  logic [STREAMS-1:0]                idx_v,
  output logic [STREAMS-1:0]                idx_rdy,
  input  logic [STREAMS-1:0][SITE_W-1:0]    idx_site,
  input  logic [STREAMS-1:0][SEQ_W-1:0]     idx_seq,
  input  logic [STREAMS-1:0][31:0]          idx_mask,
  input  logic [STREAMS-1:0]                idx_to_latch,
  input  logic [STREAMS-1:0][1:0]           idx_entry,
  // element register of lane elem_lane
  output logic [4:0]                        elem_lane,
  output logic [(STREAMS == 1 ? 1 : $clog2(STREAMS))-1:0] elem_stream,
  input  logic [STREAMS-1:0][63:0]          elem,
  output logic                              fault,
  output logic [4:0]                        fault_lane,
  // AES engine
  output logic                              in_valid,
  output logic [127:0]                      ctr_blk,
  output logic [TAG_W-1:0]                  in_tag,
  input  logic                              out_valid,
  input  logic [TAG_W-1:0]                  out_tag,
  output logic                              idle,
  output logic                              ctr_wrap
);
  initial begin
    if (STREAMS != 1 && STREAMS != 2) $fatal(1, "csprng_ctr: STREAMS must be 1 or 2");
    if (TAG_W != 12) $fatal(1, "csprng_ctr: TAG_W must be 12");
    if (1 + SM_ID_W + ENGINE_W + STREAM_CTR_W != 128) $fatal(1, "csprng_ctr: streamed counter fields must sum to 128");
    if (1 + SITE_W + SEQ_W + ELEM_W != 128) $fatal(1, "csprng_ctr: indexed counter fields must sum to 128");
  end
  localparam int SW = (STREAMS == 1) ? 1 : $clog2(STREAMS);

  logic [STREAM_CTR_W-1:0] ctr_q [STREAMS];
  logic [4:0]              inflight_q [STREAMS];       // streamed blocks in the engine
  logic [5:0]              idx_inflight_q;             // indexed blocks in the engine
  logic                    rr_q, wrap_q;
  logic                    idx_pend_q, idx_busy_q;
  logic [4:0]              idx_lane_q;
  logic [1:0]              idx_entry_q;
  logic [SITE_W-1:0]       idx_site_q;
  logic [SEQ_W-1:0]        idx_seq_q;
  logic [31:0]             idx_mask_q;
  logic                    idx_to_latch_q;
  logic [SW-1:0]           idx_stream_q;

  // arbitration
  logic        all_out, idx_start, idx_active, lane_active;
  logic [4:0]  idx_lane;
  logic [63:0] elem_sel;
  logic [STREAMS-1:0] credit;
  logic        str_issue, do_stream;
  logic [SW-1:0] str_sel;

  always_comb begin
    all_out = (idx_inflight_q == 6'd0);
    for (int s = 0; s < STREAMS; s++) all_out &= (inflight_q[s] == 5'd0);
    for (int s = 0; s < STREAMS; s++) credit[s] = ({1'b0, fifo_cnt[s]} + {2'b0, inflight_q[s]}) < 7'd32;
  end
  assign idx_start   = idx_pend_q & ~idx_busy_q & key_valid;
  assign idx_active  = idx_busy_q | idx_start;
  assign idx_lane    = idx_busy_q ? idx_lane_q : 5'd0;
  assign elem_lane   = idx_lane;
  assign elem_stream = idx_stream_q;
  assign elem_sel    = elem[idx_stream_q];
  assign lane_active = idx_mask_q[idx_lane];
  assign fault       = idx_active & lane_active & (|elem_sel[63:ELEM_W]);
  assign fault_lane  = idx_lane;

  // round-robin over the streams
  always_comb begin
    str_sel = '0;
    str_issue = 1'b0;
    if (STREAMS == 1) begin
      str_issue = credit[0];
    end else begin
      if (credit[rr_q])       begin str_sel = rr_q;  str_issue = 1'b1; end
      else if (credit[~rr_q]) begin str_sel = ~rr_q; str_issue = 1'b1; end
    end
  end
  assign do_stream = ~idx_active & key_valid & ~wrap_q & str_issue;

  always_comb begin
    in_valid = 1'b0; ctr_blk = '0; in_tag = '0;
    if (idx_active) begin
      in_valid = 1'b1;
      ctr_blk  = {1'b0, idx_site_q, idx_seq_q, elem_sel[ELEM_W-1:0]};
      in_tag   = {1'b1, idx_to_latch_q, 2'(SP_BASE + idx_stream_q), idx_entry_q, idx_lane, lane_active};
    end else if (do_stream) begin
      in_valid = 1'b1;
      ctr_blk  = {1'b1, sm_id, 2'(SP_BASE + str_sel), ctr_q[str_sel]};
      in_tag   = {1'b0, 1'b0, 2'(SP_BASE + str_sel), 2'b00, 5'd0, 1'b1};
    end
  end

  // one indexed request at a time, lowest stream first
  logic          idx_acc;
  logic [SW-1:0] idx_acc_s;
  always_comb begin
    idx_acc = 1'b0; idx_acc_s = '0;
    for (int s = STREAMS - 1; s >= 0; s--) begin
      if (idx_v[s]) begin idx_acc = 1'b1; idx_acc_s = s[SW-1:0]; end
    end
    idx_acc &= ~idx_pend_q & ~idx_busy_q & key_valid;
    for (int s = 0; s < STREAMS; s++) idx_rdy[s] = ~idx_pend_q & ~idx_busy_q & key_valid;
  end

  assign idle     = ~in_valid & all_out & ~idx_pend_q & ~idx_busy_q;
  assign ctr_wrap = wrap_q;

  // state
  logic out_streamed, out_indexed;
  logic [SW-1:0] out_stream;
  assign out_streamed = out_valid & ~out_tag[11];
  assign out_indexed  = out_valid &  out_tag[11];
  assign out_stream   = (STREAMS == 1) ? '0 : SW'(out_tag[9:8] - 2'(SP_BASE));

  always_ff @(posedge clk) begin
    if (rst || zeroize) begin
      for (int s = 0; s < STREAMS; s++) begin ctr_q[s] <= '0; inflight_q[s] <= '0; end
      idx_inflight_q <= '0; rr_q <= 1'b0; wrap_q <= 1'b0;
      idx_pend_q <= 1'b0; idx_busy_q <= 1'b0; idx_lane_q <= '0;
      idx_entry_q <= '0; idx_site_q <= '0; idx_seq_q <= '0;
      idx_mask_q <= '0; idx_to_latch_q <= 1'b0; idx_stream_q <= '0;
    end else begin
      // the all-ones value is the last counter
      if (do_stream) begin
        ctr_q[str_sel] <= ctr_q[str_sel] + 1'b1;
        rr_q <= ~str_sel[0];
        if (&ctr_q[str_sel]) wrap_q <= 1'b1;
      end
      for (int s = 0; s < STREAMS; s++) begin
        inflight_q[s] <= inflight_q[s] + {4'b0, (do_stream && str_sel == s[SW-1:0])}
                                       - {4'b0, (out_streamed && out_stream == s[SW-1:0])};
      end
      idx_inflight_q <= idx_inflight_q + {5'b0, idx_active} - {5'b0, out_indexed};
      // lanes of the indexed draw
      if (idx_start) begin idx_busy_q <= 1'b1; idx_lane_q <= 5'd1; end
      else if (idx_busy_q) begin
        if (idx_lane_q == 5'd31) begin idx_busy_q <= 1'b0; idx_pend_q <= 1'b0; idx_lane_q <= '0; end
        else idx_lane_q <= idx_lane_q + 5'd1;
      end
      if (idx_acc) begin
        idx_pend_q <= 1'b1; idx_stream_q <= idx_acc_s;
        idx_site_q <= idx_site[idx_acc_s]; idx_seq_q <= idx_seq[idx_acc_s];
        idx_mask_q <= idx_mask[idx_acc_s];
        idx_to_latch_q <= idx_to_latch[idx_acc_s]; idx_entry_q <= idx_entry[idx_acc_s];
      end
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (!rst && zeroize && (idx_busy_q || idx_pend_q || !all_out))
      $error("csprng_ctr: zeroize while blocks are in flight (not drained)");
  end
`endif
endmodule
