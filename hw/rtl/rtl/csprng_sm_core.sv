// CSPRNG Core of one SM: AES_ENGINES AES-128 pipelines with their counters, one key store, and one FIFO and one latch pool
// for each of the 4 sub-partitions.
//   sp_alloc_*             P0: streamed (32 blocks from the FIFO) or indexed (the engine fills the entry lane by lane)
//   sp_lk_*, sp_ra_*, sp_rl_*, sp_rel_*, sp_zr_*   ports of the latch pools
//   rd_*                   indexed draw to registers, one lane per cycle
//   sp_elem_*, sp_fault*   element register of one lane of an indexed draw; fault if it is 2^47 or larger
//   kl_*                   key install, 11 cycles, accepted only without a valid key and with idle engines
//   ctl_drain              no new draws; ctl_drained = the engines are idle and all latches are released
//   ctl_flush              after the drain: drops the FIFOs, the latches and the key; the stream counters continue
//   ctl_zeroize            after the drain: clears keys, data and counters
//   fail_stop              a stream counter is exhausted, until ctl_zeroize
//   blk_count              AES blocks since the last ctl_zeroize
module csprng_sm_core
  import pkg_carnevale::*;
#(
  parameter int AES_ENGINES   = 4,
  parameter int FIFO_BLOCKS   = 32,
  parameter int LATCH_ENTRIES = 4,
  parameter int SBOX_IMPL     = 2
)(
  input  logic                        clk,
  input  logic                        rst,
  input  logic [SM_ID_W-1:0]          sm_id,
  // context key
  input  logic                        kl_valid,
  output logic                        kl_ready,
  input  logic [127:0]                kl_key,
  output logic                        key_valid,
  output logic                        install_ack,
  // context control
  input  logic                        ctl_drain,
  output logic                        ctl_drained,
  input  logic                        ctl_flush,
  output logic                        ctl_flushed,
  input  logic                        ctl_zeroize,
  output logic                        fail_stop,
  output logic [63:0]                 blk_count,
  // per sub-partition: P0
  input  logic [3:0]                  sp_alloc_v,
  input  logic [3:0][3:0]             sp_alloc_warp,
  input  logic [3:0][31:0]            sp_alloc_mask,
  input  logic [3:0]                  sp_alloc_indexed,
  input  logic [3:0][SITE_W-1:0]      sp_idx_site,
  input  logic [3:0][SEQ_W-1:0]       sp_idx_seq,
  output logic [3:0]                  sp_alloc_rdy,
  output logic [3:0][1:0]             sp_alloc_idx,
  output logic [3:0]                  sp_alloc_dup,
  // per sub-partition: latch pool
  input  logic [3:0][3:0]             sp_lk_warp,
  output logic [3:0]                  sp_lk_hit,
  output logic [3:0][1:0]             sp_lk_idx,
  output logic [3:0][31:0]            sp_lk_mask,
  output logic [3:0]                  sp_lk_filled,
  input  logic [3:0][1:0]             sp_ra_idx,
  input  logic [3:0][2:0]             sp_ra_grp,
  output logic [3:0][3:0][127:0]      sp_ra_blk,
  input  logic [3:0][1:0]             sp_rl_idx,
  input  logic [3:0]                  sp_rl_grp,
  input  logic [3:0]                  sp_rl_hi,
  output logic [3:0][15:0][63:0]      sp_rl_r,
  input  logic [3:0][1:0]             sp_rel_v,
  input  logic [3:0][1:0][1:0]        sp_rel_idx,
  input  logic [3:0]                  sp_zr_v,
  input  logic [3:0][3:0]             sp_zr_warp,
  output logic [3:0][LATCH_ENTRIES-1:0] sp_pool_valid,
  output logic [3:0][LATCH_ENTRIES-1:0] sp_pool_filled,
  // per sub-partition: indexed draw to registers
  input  logic [3:0]                  rd_v,
  output logic [3:0]                  rd_rdy,
  input  logic [3:0][SITE_W-1:0]      rd_site,
  input  logic [3:0][SEQ_W-1:0]       rd_seq,
  input  logic [3:0][31:0]            rd_mask,
  output logic [3:0]                  rd_out_v,
  output logic [3:0][4:0]             rd_out_lane,
  output logic [3:0][127:0]           rd_out_blk,
  output logic [3:0]                  rd_out_last,
  // per sub-partition: element register of the indexed draw
  output logic [3:0][4:0]             sp_elem_lane,
  input  logic [3:0][63:0]            sp_elem,
  output logic [3:0]                  sp_fault,
  output logic [3:0][4:0]             sp_fault_lane,
  // status
  output logic [3:0][5:0]             fifo_cnt,
  output logic [AES_ENGINES-1:0]      eng_idle
);
  localparam int TAG_W   = 12;
  localparam int STREAMS = 4 / AES_ENGINES;     // sub-partitions per engine
  initial begin
    if (AES_ENGINES != 4 && AES_ENGINES != 2) $fatal(1, "csprng_sm_core: AES_ENGINES must be 4 or 2");
    if (1 + SM_ID_W + ENGINE_W + STREAM_CTR_W != 128) $fatal(1, "csprng_sm_core: streamed counter fields must sum to 128");
    if (1 + SITE_W + SEQ_W + ELEM_W != 128) $fatal(1, "csprng_sm_core: indexed counter fields must sum to 128");
  end

  // context control
  logic                    all_idle, pools_empty, drained_now, do_flush, flushed_q, install_ok;
  logic [AES_ENGINES-1:0]  ctr_wrap;
  logic [3:0][LATCH_ENTRIES-1:0] pool_valid;
  logic [63:0]             blk_q;
  logic [2:0]              blk_inc;
  logic [AES_ENGINES-1:0]  eng_in_valid;

  always_comb begin
    pools_empty = 1'b1;
    for (int s = 0; s < 4; s++) pools_empty &= ~(|pool_valid[s]);
    blk_inc = '0;
    for (int e = 0; e < AES_ENGINES; e++) blk_inc += {2'b0, eng_in_valid[e]};
  end
  assign all_idle    = &eng_idle;
  assign drained_now = all_idle & pools_empty;
  assign ctl_drained = ctl_drain & drained_now;
  assign do_flush    = ctl_flush & drained_now & ~flushed_q;
  assign ctl_flushed = flushed_q;
  assign install_ok  = ~key_valid & drained_now;
  assign fail_stop   = |ctr_wrap;
  assign blk_count   = blk_q;
  always_ff @(posedge clk) begin
    if (rst || ctl_zeroize) begin
      flushed_q <= 1'b0; blk_q <= '0;
    end else begin
      if (do_flush) flushed_q <= 1'b1;
      else if (!ctl_flush) flushed_q <= 1'b0;
      blk_q <= blk_q + {61'b0, blk_inc};
    end
  end

  // key store
  logic                      kx_wr_v, kx_wr_begin, kx_wr_done, kx_busy;
  logic [3:0]                kx_wr_idx;
  logic [127:0]              kx_wr_rk;
  logic [10:0][127:0]        ks_rk;

  csprng_keyexpand #(.SBOX_IMPL(SBOX_IMPL)) u_keyexpand (
    .clk(clk), .rst(rst), .kl_valid(kl_valid), .kl_ready(kl_ready), .kl_key(kl_key),
    .install_ok(install_ok), .busy(kx_busy),
    .wr_v(kx_wr_v), .wr_idx(kx_wr_idx), .wr_rk(kx_wr_rk), .wr_begin(kx_wr_begin), .wr_done(kx_wr_done));
  csprng_keystore u_keystore (
    .clk(clk), .rst(rst), .wr_v(kx_wr_v), .wr_idx(kx_wr_idx), .wr_rk(kx_wr_rk),
    .wr_begin(kx_wr_begin), .wr_done(kx_wr_done),
    .invalidate(do_flush), .zeroize(ctl_zeroize),
    .rk(ks_rk), .key_valid(key_valid), .install_ack(install_ack));

  // FIFO and latch pool of each sub-partition
  logic [3:0]                 fifo_push_v, fifo_pop_req, fifo_pop_rdy;
  logic [3:0][127:0]          fifo_push_blk;
  logic [3:0][31:0][127:0]    fifo_pop_data;
  logic [3:0]                 pool_alloc_v, pool_alloc_filled, pool_alloc_rdy, pool_alloc_dup;
  logic [3:0][1:0]            pool_alloc_idx;
  logic [3:0]                 pool_fill_v, pool_fill_last;
  logic [3:0][4:0]            pool_fill_lane;
  logic [3:0][1:0]            pool_fill_entry;
  logic [3:0][127:0]          pool_fill_blk;
  // indexed requests to the engines
  logic [3:0]                 sp_idx_req_v, sp_idx_req_rdy, sp_idx_to_latch;
  logic [3:0][1:0]            sp_idx_req_entry;
  logic [3:0][SITE_W-1:0]     sp_idx_req_site;
  logic [3:0][SEQ_W-1:0]      sp_idx_req_seq;
  logic [3:0][31:0]           sp_idx_req_mask;
  logic [3:0]                 alloc_hs, alloc_hs_idx, idx_try;

  generate
    for (genvar s = 0; s < 4; s++) begin : g_sp
      csprng_fifo #(.FIFO_BLOCKS(FIFO_BLOCKS)) u_fifo (
        .clk(clk), .rst(rst), .push_v(fifo_push_v[s]), .push_blk(fifo_push_blk[s]),
        .pop_req(fifo_pop_req[s]), .pop_rdy(fifo_pop_rdy[s]), .pop_data(fifo_pop_data[s]), .cnt(fifo_cnt[s]),
        .flush(do_flush), .zeroize(ctl_zeroize));
      csprng_latch_pool #(.LATCH_ENTRIES(LATCH_ENTRIES)) u_pool (
        .clk(clk), .rst(rst),
        .alloc_v(pool_alloc_v[s]), .alloc_warp(sp_alloc_warp[s]), .alloc_mask(sp_alloc_mask[s]),
        .alloc_filled(pool_alloc_filled[s]), .alloc_rdy(pool_alloc_rdy[s]), .alloc_idx(pool_alloc_idx[s]),
        .alloc_dup(pool_alloc_dup[s]), .fifo_data(fifo_pop_data[s]),
        .fill_lane_v(pool_fill_v[s]), .fill_lane(pool_fill_lane[s]), .fill_entry(pool_fill_entry[s]),
        .fill_blk(pool_fill_blk[s]), .fill_last(pool_fill_last[s]),
        .lk_warp(sp_lk_warp[s]), .lk_hit(sp_lk_hit[s]), .lk_idx(sp_lk_idx[s]), .lk_mask(sp_lk_mask[s]), .lk_filled(sp_lk_filled[s]),
        .ra_idx(sp_ra_idx[s]), .ra_grp(sp_ra_grp[s]), .ra_blk(sp_ra_blk[s]),
        .rl_idx(sp_rl_idx[s]), .rl_grp(sp_rl_grp[s]), .rl_hi(sp_rl_hi[s]), .rl_r(sp_rl_r[s]),
        .rel_v(sp_rel_v[s]), .rel_idx(sp_rel_idx[s]), .zr_v(sp_zr_v[s]), .zr_warp(sp_zr_warp[s]),
        .flush_all(do_flush), .zeroize_all(ctl_zeroize),
        .valid(pool_valid[s]), .filled(sp_pool_filled[s]));
      assign sp_pool_valid[s] = pool_valid[s];

      // P0 needs a free entry and a full FIFO (streamed) or a free indexed port (indexed)
      assign sp_alloc_dup[s] = pool_alloc_dup[s];
      assign sp_alloc_rdy[s] = ~ctl_drain & pool_alloc_rdy[s] & (sp_alloc_indexed[s] ? sp_idx_req_rdy[s] : fifo_pop_rdy[s]);
      assign sp_alloc_idx[s] = pool_alloc_idx[s];
      assign alloc_hs[s]     = sp_alloc_v[s] & sp_alloc_rdy[s] & ~pool_alloc_dup[s];
      assign alloc_hs_idx[s] = alloc_hs[s] & sp_alloc_indexed[s];
      assign pool_alloc_v[s]      = sp_alloc_v[s] & sp_alloc_rdy[s];
      assign pool_alloc_filled[s] = ~sp_alloc_indexed[s];
      assign fifo_pop_req[s]      = alloc_hs[s] & ~sp_alloc_indexed[s];
      // an indexed P0 has priority over a draw to registers
      assign idx_try[s]          = sp_alloc_v[s] & sp_alloc_indexed[s] & ~pool_alloc_dup[s] & ~ctl_drain;
      assign sp_idx_req_v[s]     = alloc_hs_idx[s] | (rd_v[s] & ~ctl_drain & ~idx_try[s]);
      assign sp_idx_to_latch[s]  = alloc_hs_idx[s];
      assign sp_idx_req_site[s]  = alloc_hs_idx[s] ? sp_idx_site[s] : rd_site[s];
      assign sp_idx_req_seq[s]   = alloc_hs_idx[s] ? sp_idx_seq[s]  : rd_seq[s];
      assign sp_idx_req_mask[s]  = alloc_hs_idx[s] ? sp_alloc_mask[s] : rd_mask[s];
      assign sp_idx_req_entry[s] = pool_alloc_idx[s];
      assign rd_rdy[s] = sp_idx_req_rdy[s] & ~idx_try[s] & ~ctl_drain;
    end
  endgenerate

  // AES engines and counters
  logic [AES_ENGINES-1:0]             eng_out_valid;
  logic [AES_ENGINES-1:0][127:0]      eng_ctr, eng_out_blk;
  logic [AES_ENGINES-1:0][TAG_W-1:0]  eng_in_tag, eng_out_tag;

  generate
    for (genvar e = 0; e < AES_ENGINES; e++) begin : g_eng
      localparam int SP0 = e * STREAMS;
      localparam int SW  = (STREAMS == 1) ? 1 : $clog2(STREAMS);
      logic [STREAMS-1:0][5:0]        c_fifo_cnt;
      logic [STREAMS-1:0]             c_idx_v, c_idx_rdy, c_idx_to_latch;
      logic [STREAMS-1:0][1:0]        c_idx_entry;
      logic [STREAMS-1:0][SITE_W-1:0] c_idx_site;
      logic [STREAMS-1:0][SEQ_W-1:0]  c_idx_seq;
      logic [STREAMS-1:0][31:0]       c_idx_mask;
      logic [STREAMS-1:0][63:0]       c_elem;
      logic [4:0]                     c_elem_lane, c_fault_lane;
      logic [SW-1:0]                  c_elem_stream;
      logic                           c_fault;
      always_comb begin
        for (int t = 0; t < STREAMS; t++) begin
          c_fifo_cnt[t]     = fifo_cnt[SP0 + t];
          c_idx_v[t]        = sp_idx_req_v[SP0 + t];
          c_idx_site[t]     = sp_idx_req_site[SP0 + t];
          c_idx_seq[t]      = sp_idx_req_seq[SP0 + t];
          c_idx_mask[t]     = sp_idx_req_mask[SP0 + t];
          c_idx_to_latch[t] = sp_idx_to_latch[SP0 + t];
          c_idx_entry[t]    = sp_idx_req_entry[SP0 + t];
          c_elem[t]         = sp_elem[SP0 + t];
          sp_idx_req_rdy[SP0 + t] = c_idx_rdy[t];
          sp_elem_lane[SP0 + t]   = c_elem_lane;
          sp_fault[SP0 + t]       = c_fault & (c_elem_stream == t[SW-1:0]);
          sp_fault_lane[SP0 + t]  = c_fault_lane;
        end
      end
      csprng_ctr #(.STREAMS(STREAMS), .SP_BASE(SP0), .TAG_W(TAG_W)) u_ctr (
        .clk(clk), .rst(rst), .sm_id(sm_id), .key_valid(key_valid), .zeroize(ctl_zeroize),
        .fifo_cnt(c_fifo_cnt),
        .idx_v(c_idx_v), .idx_rdy(c_idx_rdy), .idx_site(c_idx_site), .idx_seq(c_idx_seq),
        .idx_mask(c_idx_mask), .idx_to_latch(c_idx_to_latch), .idx_entry(c_idx_entry),
        .elem_lane(c_elem_lane), .elem_stream(c_elem_stream), .elem(c_elem), .fault(c_fault), .fault_lane(c_fault_lane),
        .in_valid(eng_in_valid[e]), .ctr_blk(eng_ctr[e]), .in_tag(eng_in_tag[e]),
        .out_valid(eng_out_valid[e]), .out_tag(eng_out_tag[e]), .idle(eng_idle[e]), .ctr_wrap(ctr_wrap[e]));
      csprng_aes128_pipe #(.SBOX_IMPL(SBOX_IMPL), .TAG_W(TAG_W)) u_pipe (
        .clk(clk), .rst(rst), .in_valid(eng_in_valid[e]), .ctr_blk(eng_ctr[e]), .in_tag(eng_in_tag[e]),
        .rk(ks_rk), .out_valid(eng_out_valid[e]), .rand_blk(eng_out_blk[e]), .out_tag(eng_out_tag[e]));
    end
  endgenerate

  // routing of the engine outputs by tag
  // {indexed, to_latch, dst[2], entry[2], lane[5], active}
  logic [AES_ENGINES-1:0][1:0] dst;
  always_comb begin
    fifo_push_v = '0; fifo_push_blk = '0;
    pool_fill_v = '0; pool_fill_lane = '0; pool_fill_entry = '0; pool_fill_blk = '0; pool_fill_last = '0;
    rd_out_v = '0; rd_out_lane = '0; rd_out_blk = '0; rd_out_last = '0;
    for (int e = 0; e < AES_ENGINES; e++) dst[e] = eng_out_tag[e][9:8];
    for (int e = 0; e < AES_ENGINES; e++) begin
      if (eng_out_valid[e]) begin
        if (!eng_out_tag[e][11]) begin
          fifo_push_v[dst[e]]   = 1'b1;
          fifo_push_blk[dst[e]] = eng_out_blk[e];
        end else begin
          if (eng_out_tag[e][10]) begin
            pool_fill_v[dst[e]]     = 1'b1;
            pool_fill_lane[dst[e]]  = eng_out_tag[e][5:1];
            pool_fill_entry[dst[e]] = eng_out_tag[e][7:6];
            pool_fill_blk[dst[e]]   = eng_out_blk[e];
            pool_fill_last[dst[e]]  = (eng_out_tag[e][5:1] == 5'd31);
          end else begin
            rd_out_v[dst[e]]    = eng_out_tag[e][0];
            rd_out_lane[dst[e]] = eng_out_tag[e][5:1];
            rd_out_blk[dst[e]]  = eng_out_blk[e];
            rd_out_last[dst[e]] = (eng_out_tag[e][5:1] == 5'd31);
          end
        end
      end
    end
  end

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (!rst && ctl_flush && !drained_now && !flushed_q)
      $error("csprng_sm_core: ctl_flush before the drain completed (protocol violation)");
    if (!rst && ctl_zeroize && !drained_now)
      $error("csprng_sm_core: ctl_zeroize before the drain completed (protocol violation)");
  end
`endif
endmodule
