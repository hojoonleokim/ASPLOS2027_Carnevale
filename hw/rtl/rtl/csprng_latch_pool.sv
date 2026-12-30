// Per-warp latches of one sub-partition: LATCH_ENTRIES entries, each with a warp id, an active mask and 32 blocks of 128 bits.
//   alloc        at P0, lowest free entry; alloc_dup = the warp already holds an entry
//   fill         streamed: 32 blocks from the FIFO together with the alloc; indexed: one lane per cycle
//   lookup       at P1, by warp id
//   read         ra: 4 lanes x 128 bits for the arithmetic lanes; rl: 16 lanes x 64 bits for the logic lanes
//   release      after P1, two ports
//   zeroize      zr_v clears the entry of a warp; flush_all frees all entries; zeroize_all also clears the data
module csprng_latch_pool #(
  parameter int LATCH_ENTRIES = 4
)(
  input  logic                                 clk,
  input  logic                                 rst,
  // alloc and streamed fill
  input  logic                                 alloc_v,
  input  logic [3:0]                           alloc_warp,
  input  logic [31:0]                          alloc_mask,
  input  logic                                 alloc_filled,   // 1 = streamed fill
  output logic                                 alloc_rdy,
  output logic [$clog2(LATCH_ENTRIES)-1:0]     alloc_idx,
  output logic                                 alloc_dup,
  input  logic [31:0][127:0]                   fifo_data,
  // indexed fill
  input  logic                                 fill_lane_v,
  input  logic [4:0]                           fill_lane,
  input  logic [$clog2(LATCH_ENTRIES)-1:0]     fill_entry,
  input  logic [127:0]                         fill_blk,
  input  logic                                 fill_last,
  // lookup
  input  logic [3:0]                           lk_warp,
  output logic                                 lk_hit,
  output logic [$clog2(LATCH_ENTRIES)-1:0]     lk_idx,
  output logic [31:0]                          lk_mask,
  output logic                                 lk_filled,
  // read ports
  input  logic [$clog2(LATCH_ENTRIES)-1:0]     ra_idx,
  input  logic [2:0]                           ra_grp,
  output logic [3:0][127:0]                    ra_blk,
  input  logic [$clog2(LATCH_ENTRIES)-1:0]     rl_idx,
  input  logic                                 rl_grp,
  input  logic                                 rl_hi,
  output logic [15:0][63:0]                    rl_r,
  // release and zeroize
  input  logic [1:0]                           rel_v,
  input  logic [1:0][$clog2(LATCH_ENTRIES)-1:0] rel_idx,
  input  logic                                 zr_v,
  input  logic [3:0]                           zr_warp,
  input  logic                                 flush_all,
  input  logic                                 zeroize_all,
  // status
  output logic [LATCH_ENTRIES-1:0]             valid,
  output logic [LATCH_ENTRIES-1:0]             filled
);
  localparam int EW = $clog2(LATCH_ENTRIES);
  logic [LATCH_ENTRIES-1:0] valid_q, filled_q;
  logic [3:0]   warp_q [LATCH_ENTRIES];
  logic [31:0]  mask_q [LATCH_ENTRIES];
  logic [127:0] blk_q  [LATCH_ENTRIES][32];

  assign valid  = valid_q;
  assign filled = filled_q;

  logic [LATCH_ENTRIES-1:0] hit_alloc, hit_lk, hit_zr;
  logic has_free;
  always_comb begin
    has_free = 1'b0; alloc_idx = '0;
    for (int e = LATCH_ENTRIES - 1; e >= 0; e--) begin
      if (!valid_q[e]) begin has_free = 1'b1; alloc_idx = e[EW-1:0]; end
    end
    // a streamed alloc waits while an indexed fill uses the shared fill bus
    alloc_rdy = has_free & ~(fill_lane_v & alloc_filled);
    for (int e = 0; e < LATCH_ENTRIES; e++) begin
      // an entry that is released in this cycle does not count
      hit_alloc[e] = valid_q[e] & (warp_q[e] == alloc_warp) &
                     ~((rel_v[0] & (rel_idx[0] == e[EW-1:0])) | (rel_v[1] & (rel_idx[1] == e[EW-1:0])));
      hit_lk[e]    = valid_q[e] & (warp_q[e] == lk_warp);
      hit_zr[e]    = valid_q[e] & (warp_q[e] == zr_warp);
    end
    alloc_dup = |hit_alloc;
    lk_hit = |hit_lk; lk_idx = '0; lk_mask = '0; lk_filled = 1'b0;
    for (int e = 0; e < LATCH_ENTRIES; e++) begin
      if (hit_lk[e]) begin lk_idx = e[EW-1:0]; lk_mask = mask_q[e]; lk_filled = filled_q[e]; end
    end
  end

  // control state
  logic do_alloc;
  assign do_alloc = alloc_v & alloc_rdy & ~alloc_dup;
  always_ff @(posedge clk) begin
    if (rst || flush_all || zeroize_all) begin
      valid_q <= '0; filled_q <= '0;
      for (int e = 0; e < LATCH_ENTRIES; e++) begin warp_q[e] <= '0; mask_q[e] <= '0; end
    end else begin
      for (int i = 0; i < 2; i++) begin
        if (rel_v[i]) begin valid_q[rel_idx[i]] <= 1'b0; filled_q[rel_idx[i]] <= 1'b0; end
      end
      if (zr_v) begin
        for (int e = 0; e < LATCH_ENTRIES; e++) begin
          if (hit_zr[e]) begin valid_q[e] <= 1'b0; filled_q[e] <= 1'b0; end
        end
      end
      if (fill_lane_v && fill_last) filled_q[fill_entry] <= 1'b1;
      if (do_alloc) begin
        valid_q[alloc_idx]  <= 1'b1;
        filled_q[alloc_idx] <= alloc_filled;
        warp_q[alloc_idx]   <= alloc_warp;
        mask_q[alloc_idx]   <= alloc_mask;
      end
    end
  end

  // data
  logic [31:0][127:0] fill_bus;
  logic               fill_stream;
  assign fill_stream = do_alloc & alloc_filled;
  always_comb begin
    for (int l = 0; l < 32; l++) fill_bus[l] = (fill_lane_v && fill_lane == l[4:0]) ? fill_blk : fifo_data[l];
  end
  always_ff @(posedge clk) begin
    for (int e = 0; e < LATCH_ENTRIES; e++) begin
      for (int l = 0; l < 32; l++) begin
        if (zeroize_all || (zr_v && hit_zr[e]))
          blk_q[e][l] <= '0;
        else if ((fill_stream && alloc_idx == e[EW-1:0]) ||
                 (fill_lane_v && fill_entry == e[EW-1:0] && fill_lane == l[4:0]))
          blk_q[e][l] <= fill_bus[l];
      end
    end
  end

  // read ports
  always_comb begin
    for (int j = 0; j < 4; j++)  ra_blk[j] = blk_q[ra_idx][{ra_grp, j[1:0]}];
    for (int j = 0; j < 16; j++) rl_r[j]   = rl_hi ? blk_q[rl_idx][{rl_grp, j[3:0]}][127:64]
                                                    : blk_q[rl_idx][{rl_grp, j[3:0]}][63:0];
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (!rst && fill_lane_v && !valid_q[fill_entry])
      $error("csprng_latch_pool: indexed lane fill into an unallocated entry %0d", fill_entry);
    if (!rst && flush_all && |valid_q)
      $error("csprng_latch_pool: flush_all with a held entry (not drained)");
  end
`endif
endmodule
