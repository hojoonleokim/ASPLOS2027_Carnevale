// Testbench of csprng_latch_pool: random operations against a cycle-exact model in the testbench.
// Streamed and indexed allocs, duplicate allocs, a full pool, lookups, both read ports, releases, zeroize, flush_all,
// zeroize_all, then TB_N_FULL cycles at the full rate.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/latch"
`endif
`define SIM_HALF_NS 5
// delay from a clock edge to the sampling of combinational outputs
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_csprng_latch_pool;
  `include "params.svh"
  localparam int E  = TB_ENTRIES;
  localparam int EW = $clog2(E);

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic              alloc_v, alloc_filled, alloc_rdy, alloc_dup;
  logic [3:0]        alloc_warp, lk_warp, zr_warp;
  logic [31:0]       alloc_mask, lk_mask;
  logic [EW-1:0]     alloc_idx, fill_entry, lk_idx, ra_idx, rl_idx;
  logic [31:0][127:0] fifo_data;
  logic              fill_lane_v, fill_last, lk_hit, lk_filled, rl_grp, rl_hi, zr_v;
  logic [4:0]        fill_lane;
  logic [127:0]      fill_blk;
  logic [2:0]        ra_grp;
  logic [3:0][127:0] ra_blk;
  logic [15:0][63:0] rl_r;
  logic [1:0]        rel_v;
  logic [1:0][EW-1:0] rel_idx;
  logic [E-1:0]      valid, filled;
  logic              flush_all, zeroize_all;

  csprng_latch_pool #(.LATCH_ENTRIES(E)) dut (
    .clk(clk), .rst(rst),
    .alloc_v(alloc_v), .alloc_warp(alloc_warp), .alloc_mask(alloc_mask), .alloc_filled(alloc_filled),
    .alloc_rdy(alloc_rdy), .alloc_idx(alloc_idx), .alloc_dup(alloc_dup), .fifo_data(fifo_data),
    .fill_lane_v(fill_lane_v), .fill_lane(fill_lane), .fill_entry(fill_entry), .fill_blk(fill_blk), .fill_last(fill_last),
    .lk_warp(lk_warp), .lk_hit(lk_hit), .lk_idx(lk_idx), .lk_mask(lk_mask), .lk_filled(lk_filled),
    .ra_idx(ra_idx), .ra_grp(ra_grp), .ra_blk(ra_blk), .rl_idx(rl_idx), .rl_grp(rl_grp), .rl_hi(rl_hi), .rl_r(rl_r),
    .rel_v(rel_v), .rel_idx(rel_idx), .zr_v(zr_v), .zr_warp(zr_warp),
    .flush_all(flush_all), .zeroize_all(zeroize_all), .valid(valid), .filled(filled)
  );

  // model
  logic         m_valid [E], m_filled [E];
  logic [3:0]   m_warp  [E];
  logic [31:0]  m_mask  [E];
  logic [127:0] m_data  [E][32];
  int errors = 0, n_alloc = 0, n_idx = 0, n_rel = 0, n_zr = 0, n_chk = 0, n_dup = 0, n_full = 0, n_flush = 0, n_zall = 0;
  int idx_pending = -1, idx_lane = 0;    // indexed alloc whose lanes are being filled
  int seed = 32'h5A7C;

  function automatic int rnd(input int n);
    return $urandom % n;
  endfunction
  function automatic logic [127:0] rnd128();
    return {$urandom, $urandom, $urandom, $urandom};
  endfunction

  task automatic check_outputs();
    logic exp_rdy, exp_dup, exp_hit, exp_filled;
    logic [EW-1:0] exp_idx, exp_lk;
    logic [31:0] exp_mask;
    // alloc
    exp_rdy = 0; exp_idx = 0;
    for (int e = E - 1; e >= 0; e--) if (!m_valid[e]) begin exp_rdy = 1; exp_idx = e[EW-1:0]; end
    if (fill_lane_v && alloc_filled) exp_rdy = 0;    // the fill bus is in use
    exp_dup = 0;
    for (int e = 0; e < E; e++)
      if (m_valid[e] && m_warp[e] == alloc_warp &&
          !((rel_v[0] && rel_idx[0] == e) || (rel_v[1] && rel_idx[1] == e))) exp_dup = 1;
    if (alloc_rdy !== exp_rdy || (exp_rdy && alloc_idx !== exp_idx) || alloc_dup !== exp_dup) begin
      errors++; if (errors <= 10) $display("  alloc outputs mismatch: rdy %0d/%0d idx %0d/%0d dup %0d/%0d", alloc_rdy, exp_rdy, alloc_idx, exp_idx, alloc_dup, exp_dup);
    end
    // lookup
    exp_hit = 0; exp_lk = 0; exp_mask = 0; exp_filled = 0;
    for (int e = 0; e < E; e++) if (m_valid[e] && m_warp[e] == lk_warp) begin exp_hit = 1; exp_lk = e[EW-1:0]; exp_mask = m_mask[e]; exp_filled = m_filled[e]; end
    if (lk_hit !== exp_hit || (exp_hit && (lk_idx !== exp_lk || lk_mask !== exp_mask || lk_filled !== exp_filled))) begin
      errors++; if (errors <= 10) $display("  lookup mismatch for warp %0d: hit %0d/%0d idx %0d/%0d", lk_warp, lk_hit, exp_hit, lk_idx, exp_lk);
    end
    // read ports
    for (int j = 0; j < 4; j++) begin
      if (ra_blk[j] !== m_data[ra_idx][ra_grp*4 + j]) begin
        errors++; if (errors <= 10) $display("  ra mismatch entry %0d grp %0d lane %0d: got %h exp %h", ra_idx, ra_grp, ra_grp*4+j, ra_blk[j], m_data[ra_idx][ra_grp*4+j]);
      end
    end
    for (int j = 0; j < 16; j++) begin
      logic [63:0] ex;
      ex = rl_hi ? m_data[rl_idx][rl_grp*16 + j][127:64] : m_data[rl_idx][rl_grp*16 + j][63:0];
      if (rl_r[j] !== ex) begin
        errors++; if (errors <= 10) $display("  rl mismatch entry %0d grp %0d hi %0d lane %0d: got %h exp %h", rl_idx, rl_grp, rl_hi, rl_grp*16+j, rl_r[j], ex);
      end
    end
    for (int e = 0; e < E; e++) begin
      if (valid[e] !== m_valid[e] || filled[e] !== m_filled[e]) begin
        errors++; if (errors <= 10) $display("  status mismatch entry %0d: valid %0d/%0d filled %0d/%0d", e, valid[e], m_valid[e], filled[e], m_filled[e]);
      end
    end
    n_chk++;
  endtask

  task automatic clear_inputs();
    alloc_v = 0; alloc_filled = 0; alloc_warp = 0; alloc_mask = 0;
    fill_lane_v = 0; fill_lane = 0; fill_entry = 0; fill_blk = 0; fill_last = 0;
    rel_v = 0; rel_idx = 0; zr_v = 0; zr_warp = 0; flush_all = 0; zeroize_all = 0;
  endtask

  // release all entries, then flush_all or zeroize_all
  task automatic lifecycle(input int zero);
    while (idx_pending >= 0) step(0);
    @(negedge clk); clear_inputs();
    for (int e = 0; e < E; e++) if (m_valid[e]) begin rel_v[0] = 1; rel_idx[0] = e[EW-1:0]; @(negedge clk); m_valid[e] = 0; m_filled[e] = 0; rel_v = 0; end
    @(negedge clk); clear_inputs();
    if (zero) zeroize_all = 1; else flush_all = 1;
    ra_idx = rnd(E); ra_grp = rnd(8); rl_idx = rnd(E); rl_grp = rnd(2); rl_hi = rnd(2);
    #(`TB_SETTLE);
    check_outputs();
    for (int e = 0; e < E; e++) begin
      m_valid[e] = 0; m_filled[e] = 0;
      if (zero) for (int l = 0; l < 32; l++) m_data[e][l] = '0;
    end
    if (zero) n_zall++; else n_flush++;
    @(negedge clk); clear_inputs();
    // the data stay (flush_all) or are zero (zeroize_all)
    for (int e = 0; e < E; e++) begin
      for (int g = 0; g < 8; g++) begin
        ra_idx = e[EW-1:0]; ra_grp = g[2:0]; rl_idx = e[EW-1:0]; rl_grp = g[2]; rl_hi = g[0];
        #(`TB_SETTLE); check_outputs(); @(negedge clk);
      end
    end
  endtask

  // one cycle
  task automatic step(input int full_rate);
    int do_alloc_s, do_alloc_i, do_rel, do_zr, w, e, r0, r1, nvalid;
    @(negedge clk);
    clear_inputs();
    nvalid = 0; for (int i = 0; i < E; i++) nvalid += m_valid[i];
    // reads
    ra_idx = rnd(E); ra_grp = rnd(8); rl_idx = rnd(E); rl_grp = rnd(2); rl_hi = rnd(2);
    lk_warp = (rnd(4) == 0) ? rnd(16) : (nvalid ? m_warp[rnd(E)] : rnd(16));
    // releases
    do_rel = full_rate ? (nvalid > 0) : (rnd(3) == 0);
    if (do_rel && nvalid > 0) begin
      r0 = rnd(E);
      if (m_valid[r0] && r0 != idx_pending) begin rel_v[0] = 1; rel_idx[0] = r0[EW-1:0]; end
      r1 = rnd(E);
      if (!full_rate && m_valid[r1] && r1 != r0 && r1 != idx_pending && rnd(2)) begin rel_v[1] = 1; rel_idx[1] = r1[EW-1:0]; end
    end
    // zeroize of a warp
    do_zr = (!full_rate && rnd(25) == 0);
    if (do_zr) begin
      e = rnd(E);
      if (m_valid[e] && !(rel_v[0] && rel_idx[0] == e) && !(rel_v[1] && rel_idx[1] == e) && e != idx_pending) begin
        zr_v = 1; zr_warp = m_warp[e];
      end
    end
    // indexed fill
    if (idx_pending >= 0) begin
      fill_lane_v = 1; fill_entry = idx_pending[EW-1:0]; fill_lane = idx_lane[4:0];
      fill_blk = rnd128();
      fill_last = (idx_lane == 31);
    end
    // alloc
    do_alloc_s = full_rate ? 1 : (rnd(2) == 0);
    do_alloc_i = (!full_rate && idx_pending < 0 && rnd(6) == 0);
    if (do_alloc_s || do_alloc_i) begin
      alloc_v = 1;
      if (!full_rate && nvalid > 0 && rnd(8) == 0) begin
        alloc_warp = m_warp[rnd(E)];               // duplicate alloc
      end else begin
        w = rnd(16);
        for (int i = 0; i < E; i++) if (m_valid[i] && m_warp[i] == w) w = (w + 5) % 16;
        for (int i = 0; i < E; i++) if (m_valid[i] && m_warp[i] == w) w = (w + 3) % 16;
        alloc_warp = w[3:0];
      end
      alloc_mask = $urandom;
      alloc_filled = do_alloc_i ? 0 : 1;
      for (int l = 0; l < 32; l++) fifo_data[l] = rnd128();
    end
    #(`TB_SETTLE);
    check_outputs();
    // update the model
    for (int i = 0; i < 2; i++) if (rel_v[i]) begin m_valid[rel_idx[i]] = 0; m_filled[rel_idx[i]] = 0; n_rel++; end
    if (zr_v) begin
      for (int i = 0; i < E; i++) if (m_valid[i] && m_warp[i] == zr_warp) begin
        m_valid[i] = 0; m_filled[i] = 0;
        for (int l = 0; l < 32; l++) m_data[i][l] = '0;
        n_zr++;
      end
    end
    if (fill_lane_v) begin
      m_data[fill_entry][fill_lane] = fill_blk;
      if (fill_last) begin m_filled[fill_entry] = 1; idx_pending = -1; idx_lane = 0; end
      else idx_lane++;
    end
    if (alloc_v) begin
      if (!alloc_rdy) n_full++;
      else if (alloc_dup) n_dup++;
      else begin
        m_valid[alloc_idx] = 1; m_filled[alloc_idx] = alloc_filled; m_warp[alloc_idx] = alloc_warp; m_mask[alloc_idx] = alloc_mask;
        if (alloc_filled) begin
          for (int l = 0; l < 32; l++) m_data[alloc_idx][l] = fifo_data[l];
          n_alloc++;
        end else begin
          idx_pending = alloc_idx; idx_lane = 0; n_idx++;
        end
      end
    end
  endtask

  initial begin
    void'($urandom(seed));
    for (int e = 0; e < E; e++) begin
      m_valid[e] = 0; m_filled[e] = 0; m_warp[e] = 0; m_mask[e] = 0;
      for (int l = 0; l < 32; l++) m_data[e][l] = '0;
    end
    clear_inputs(); ra_idx = 0; ra_grp = 0; rl_idx = 0; rl_grp = 0; rl_hi = 0; lk_warp = 0; fifo_data = '0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    for (int i = 0; i < TB_N_RAND; i++) step(0);
    // flush_all, more operations, zeroize_all
    lifecycle(0);
    for (int i = 0; i < TB_N_RAND / 4; i++) step(0);
    lifecycle(1);
    for (int i = 0; i < TB_N_RAND / 4; i++) step(0);
    // finish the indexed fill, release all entries
    while (idx_pending >= 0) step(0);
    @(negedge clk); clear_inputs();
    for (int e = 0; e < E; e++) if (m_valid[e]) begin rel_v[0] = 1; rel_idx[0] = e[EW-1:0]; @(negedge clk); m_valid[e] = 0; m_filled[e] = 0; rel_v = 0; end
    // full rate
    for (int i = 0; i < TB_N_FULL; i++) step(1);
    @(negedge clk); clear_inputs();
    repeat (4) @(posedge clk);
    if (n_alloc < 50 || n_idx < 3 || n_dup < 1 || n_full < 1 || n_zr < 1)
      $display("  coverage: streamed %0d indexed %0d dup %0d full %0d zeroize %0d releases %0d", n_alloc, n_idx, n_dup, n_full, n_zr, n_rel);
    if (errors == 0)
      $display("[PASS] %s : %0d cycles checked; %0d streamed allocs, %0d indexed fills, %0d dups, %0d pool-full, %0d zeroize, %0d releases, %0d flush_all, %0d zeroize_all exact",
               `VEC_DIR, n_chk, n_alloc, n_idx, n_dup, n_full, n_zr, n_rel, n_flush, n_zall);
    else
      $display("[FAIL] %s : %0d mismatches", `VEC_DIR, errors);
    $finish;
  end

  initial begin
    #(8.0 * TB_N_CYC * `SIM_HALF_NS);
    $display("[FAIL] TIMEOUT %s", `VEC_DIR);
    $finish;
  end
endmodule
