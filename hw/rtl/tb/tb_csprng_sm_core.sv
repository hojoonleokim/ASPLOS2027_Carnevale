// Testbench of csprng_sm_core; it acts as context controller and pipeline.
//   phase 0  key install
//   phase 1  streamed draws on the 4 sub-partitions, read back over both read ports;
//            rekeys as given in sched.memh: drain, flush, install, continue
//   phase 2  indexed draws to registers (first lane after 12 cycles) and to latches (44 cycles), faults of large elements
//   phase 3  teardown, create again (the stream counters restart at 0), fail-stop at the end of a stream counter
// Expected blocks: AES-128 of the counters under the key in use. The block counter is checked whenever the engines are idle.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/csm_e4"
`endif
`define SIM_HALF_NS 5
// delay from a clock edge to the sampling of combinational outputs
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_csprng_sm_core;
  `include "params.svh"
  localparam int E = TB_ENGINES;
  localparam int STREAMS = 4 / E;
  localparam int P = TB_N_POPS;
  localparam int P2 = TB_N_POPS2;
  localparam int R = TB_N_REKEY;

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic [9:0]          sm_id;
  logic                kl_valid, kl_ready, key_valid, install_ack;
  logic [127:0]        kl_key;
  logic                ctl_drain, ctl_drained, ctl_flush, ctl_flushed, ctl_zeroize, fail_stop;
  logic [63:0]         blk_count;
  logic [3:0]          sp_alloc_v, sp_alloc_indexed, sp_alloc_rdy, sp_alloc_dup;
  logic [3:0][3:0]     sp_alloc_warp, sp_lk_warp, sp_zr_warp;
  logic [3:0][31:0]    sp_alloc_mask, sp_lk_mask, rd_mask;
  logic [3:0][1:0]     sp_alloc_idx, sp_lk_idx, sp_ra_idx, sp_rl_idx;
  logic [3:0][15:0]    sp_idx_site, rd_site;
  logic [3:0][63:0]    sp_idx_seq, rd_seq;
  logic [3:0]          sp_lk_hit, sp_lk_filled, sp_rl_grp, sp_rl_hi, sp_zr_v, rd_v, rd_rdy, rd_out_v, rd_out_last;
  logic [3:0][2:0]     sp_ra_grp;
  logic [3:0][3:0][127:0] sp_ra_blk;
  logic [3:0][15:0][63:0] sp_rl_r;
  logic [3:0][1:0]     sp_rel_v;
  logic [3:0][1:0][1:0] sp_rel_idx;
  logic [3:0][3:0]     sp_pool_valid, sp_pool_filled;
  logic [3:0][4:0]     rd_out_lane, sp_elem_lane, sp_fault_lane;
  logic [3:0][127:0]   rd_out_blk;
  logic [3:0][63:0]    sp_elem;
  logic [3:0]          sp_fault;
  logic [3:0][5:0]     fifo_cnt;
  logic [E-1:0]        eng_idle;

  csprng_sm_core #(.AES_ENGINES(E), .FIFO_BLOCKS(32), .LATCH_ENTRIES(4), .SBOX_IMPL(TB_SBOX_IMPL)) dut (
    .clk(clk), .rst(rst), .sm_id(sm_id),
    .kl_valid(kl_valid), .kl_ready(kl_ready), .kl_key(kl_key), .key_valid(key_valid), .install_ack(install_ack),
    .ctl_drain(ctl_drain), .ctl_drained(ctl_drained), .ctl_flush(ctl_flush), .ctl_flushed(ctl_flushed),
    .ctl_zeroize(ctl_zeroize), .fail_stop(fail_stop), .blk_count(blk_count),
    .sp_alloc_v(sp_alloc_v), .sp_alloc_warp(sp_alloc_warp), .sp_alloc_mask(sp_alloc_mask), .sp_alloc_indexed(sp_alloc_indexed),
    .sp_idx_site(sp_idx_site), .sp_idx_seq(sp_idx_seq),
    .sp_alloc_rdy(sp_alloc_rdy), .sp_alloc_idx(sp_alloc_idx), .sp_alloc_dup(sp_alloc_dup),
    .sp_lk_warp(sp_lk_warp), .sp_lk_hit(sp_lk_hit), .sp_lk_idx(sp_lk_idx), .sp_lk_mask(sp_lk_mask), .sp_lk_filled(sp_lk_filled),
    .sp_ra_idx(sp_ra_idx), .sp_ra_grp(sp_ra_grp), .sp_ra_blk(sp_ra_blk),
    .sp_rl_idx(sp_rl_idx), .sp_rl_grp(sp_rl_grp), .sp_rl_hi(sp_rl_hi), .sp_rl_r(sp_rl_r),
    .sp_rel_v(sp_rel_v), .sp_rel_idx(sp_rel_idx), .sp_zr_v(sp_zr_v), .sp_zr_warp(sp_zr_warp),
    .sp_pool_valid(sp_pool_valid), .sp_pool_filled(sp_pool_filled),
    .rd_v(rd_v), .rd_rdy(rd_rdy), .rd_site(rd_site), .rd_seq(rd_seq), .rd_mask(rd_mask),
    .rd_out_v(rd_out_v), .rd_out_lane(rd_out_lane), .rd_out_blk(rd_out_blk), .rd_out_last(rd_out_last),
    .sp_elem_lane(sp_elem_lane), .sp_elem(sp_elem), .sp_fault(sp_fault), .sp_fault_lane(sp_fault_lane),
    .fifo_cnt(fifo_cnt), .eng_idle(eng_idle)
  );

  logic [127:0] keys     [TB_N_KEYS];
  logic [7:0]   sched    [R];
  logic [127:0] exp_pop  [4*P*32];
  logic [114:0] idxreq   [TB_N_IDX];
  logic [63:0]  idx_elem [TB_N_IDX*32];
  logic [127:0] exp_idx  [TB_N_IDX*32];
  logic [127:0] exp_pop2 [4*P2*32];

  int errors = 0;
  int cyc = 0;
  int pops [4];                   // draws done per sub-partition
  int rd_grp [4];                 // group being read, -1 = idle
  int rd_entry [4];
  int cur_P;                      // draws per sub-partition
  int cur_phase;                  // 1: exp_pop, 3: exp_pop2, 9: data not checked
  int next_rekey = 0;
  int n_blocks_checked = 0, n_idx_done = 0, n_rd_lanes = 0, n_latch_fills = 0, n_rekeys = 0, n_faults = 0, n_acks = 0;
  logic [31:0][63:0] cur_elem [4];      // element registers
  logic [31:0] fault_seen [4];

  always @(posedge clk) cyc <= cyc + 1;
  always @(posedge clk) if (!rst && install_ack) n_acks <= n_acks + 1;
  always_comb begin
    for (int s = 0; s < 4; s++) sp_elem[s] = cur_elem[s][sp_elem_lane[s]];
  end
  // range faults
  always @(posedge clk) begin
    for (int s = 0; s < 4; s++) if (!rst && sp_fault[s]) fault_seen[s][sp_fault_lane[s]] <= 1'b1;
  end

  task automatic clear_sp();
    sp_alloc_v = '0; sp_alloc_indexed = '0; sp_alloc_warp = '0; sp_alloc_mask = '0;
    sp_idx_site = '0; sp_idx_seq = '0;
    sp_lk_warp = '0; sp_ra_idx = '0; sp_ra_grp = '0; sp_rl_idx = '0; sp_rl_grp = '0; sp_rl_hi = '0;
    sp_rel_v = '0; sp_rel_idx = '0; sp_zr_v = '0; sp_zr_warp = '0;
    rd_v = '0; rd_site = '0; rd_seq = '0; rd_mask = '0;
  endtask

  // key install
  task automatic install_key(input int k);
    int acks0;
    acks0 = n_acks;
    @(negedge clk);
    kl_valid = 1'b1; kl_key = keys[k];
    #(`TB_SETTLE);
    while (!kl_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    kl_valid = 1'b0;
    while (!key_valid) @(negedge clk);
    #(`TB_SETTLE);
    if (n_acks != acks0 + 1) begin errors++; $display("  install of key %0d: %0d acks (exp 1)", k, n_acks - acks0); end
  endtask

  // one cycle of streamed draws on all sub-partitions
  // rd_grp: 0 to 7 = group that is read, 8 = release
  task automatic pop_step();
    for (int s = 0; s < 4; s++) begin
      sp_alloc_v[s] = 1'b0; sp_rel_v[s] = 2'b00;
      if (rd_grp[s] >= 0 && rd_grp[s] < 8) begin
        sp_ra_idx[s] = rd_entry[s][1:0]; sp_ra_grp[s] = rd_grp[s][2:0];
        sp_rl_idx[s] = rd_entry[s][1:0]; sp_rl_grp[s] = rd_grp[s][2]; sp_rl_hi[s] = rd_grp[s][0];
      end else if (rd_grp[s] == 8) begin
        sp_rel_v[s] = 2'b01; sp_rel_idx[s][0] = rd_entry[s][1:0];
      end else if (pops[s] < cur_P && !(cur_phase == 1 && next_rekey < R && pops[s] >= sched[next_rekey])) begin
        // a sub-partition waits at the next rekey
        sp_alloc_v[s] = 1'b1; sp_alloc_indexed[s] = 1'b0;
        sp_alloc_warp[s] = pops[s][3:0]; sp_alloc_mask[s] = 32'hFFFF_FFFF;
      end
    end
  endtask

  // sample the read ports and the handshakes
  task automatic pop_check();
    for (int s = 0; s < 4; s++) begin
      if (rd_grp[s] >= 0 && rd_grp[s] < 8) begin
        int p, g, base;
        p = pops[s] - 1; g = rd_grp[s];
        base = (s * cur_P + p) * 32;
        if (cur_phase != 9) begin
          for (int j = 0; j < 4; j++) begin
            logic [127:0] ex;
            ex = (cur_phase == 1) ? exp_pop[base + g*4 + j] : exp_pop2[base + g*4 + j];
            if (sp_ra_blk[s][j] !== ex) begin
              errors++;
              if (errors <= 10) $display("  POP MISMATCH phase %0d sp %0d pop %0d lane %0d (ra): got %h exp %h", cur_phase, s, p, g*4+j, sp_ra_blk[s][j], ex);
            end
            if (cur_phase == 1) n_blocks_checked++;
          end
          // port rl
          for (int j = 0; j < 16; j++) begin
            logic [127:0] exb;
            logic [63:0] ex;
            int lane;
            lane = g[2] * 16 + j;
            exb = (cur_phase == 1) ? exp_pop[base + lane] : exp_pop2[base + lane];
            ex = g[0] ? exb[127:64] : exb[63:0];
            if (sp_rl_r[s][j] !== ex) begin
              errors++;
              if (errors <= 10) $display("  POP MISMATCH phase %0d sp %0d pop %0d lane %0d (rl hi=%0d): got %h exp %h", cur_phase, s, p, lane, g[0], sp_rl_r[s][j], ex);
            end
          end
        end
        rd_grp[s]++;
      end else if (rd_grp[s] == 8) begin
        rd_grp[s] = -1;
      end else if (sp_alloc_v[s] && sp_alloc_rdy[s] && !sp_alloc_dup[s]) begin
        // alloc accepted at the next edge
        rd_entry[s] = sp_alloc_idx[s]; rd_grp[s] = 0;
        pops[s]++;
      end
    end
  endtask

  // rekey: drain, flush, install
  task automatic do_rekey(input int r);
    logic [63:0] blk0;
    int t;
    @(negedge clk); clear_sp();
    ctl_drain = 1'b1;
    // no P0 during a drain
    sp_alloc_v[0] = 1'b1; sp_alloc_warp[0] = 4'd14; sp_alloc_mask[0] = '1;
    #(`TB_SETTLE);
    if (sp_alloc_rdy[0]) begin errors++; $display("  rekey %0d: P0 accepted during the drain", r); end
    if (rd_rdy[0]) begin errors++; $display("  rekey %0d: RandDraw ready during the drain", r); end
    @(negedge clk); sp_alloc_v[0] = 1'b0;
    t = 0;
    while (!ctl_drained) begin @(negedge clk); #(`TB_SETTLE); t++; if (t > 200) begin errors++; $display("  rekey %0d: drain never completed", r); break; end end
    // engines idle, FIFOs full
    for (int s = 0; s < 4; s++) if (fifo_cnt[s] != 6'd32) begin errors++; $display("  rekey %0d: FIFO %0d holds %0d blocks at the drain (exp 32)", r, s, fifo_cnt[s]); end
    for (int e = 0; e < E; e++) if (!eng_idle[e]) begin errors++; $display("  rekey %0d: engine %0d not idle at the drain", r, e); end
    for (int s = 0; s < 4; s++) if (|sp_pool_valid[s]) begin errors++; $display("  rekey %0d: pool %0d holds an entry at the drain", r, s); end
    blk0 = blk_count;
    @(negedge clk); ctl_flush = 1'b1;
    t = 0;
    while (!ctl_flushed) begin @(negedge clk); #(`TB_SETTLE); t++; if (t > 20) begin errors++; $display("  rekey %0d: flush never acknowledged", r); break; end end
    if (key_valid) begin errors++; $display("  rekey %0d: key still valid after the flush", r); end
    for (int s = 0; s < 4; s++) if (fifo_cnt[s] != 6'd0 || |sp_pool_valid[s]) begin errors++; $display("  rekey %0d: FIFO / pool %0d not flushed", r, s); end
    if (blk_count != blk0) begin errors++; $display("  rekey %0d: block counter changed across the flush", r); end
    @(negedge clk); ctl_flush = 1'b0;
    // no blocks without a key
    repeat (6) @(negedge clk);
    #(`TB_SETTLE);
    if (blk_count != blk0) begin errors++; $display("  rekey %0d: blocks generated without a key", r); end
    install_key(r);
    @(negedge clk); ctl_drain = 1'b0;
    n_rekeys++;
  endtask

  // streamed draws
  task automatic run_pops(input int phase, input int npops);
    int all_done;
    cur_phase = phase; cur_P = npops;
    for (int s = 0; s < 4; s++) begin pops[s] = 0; rd_grp[s] = -1; rd_entry[s] = 0; end
    all_done = (npops == 0);
    while (!all_done) begin
      if (cur_phase == 1 && next_rekey < R) begin
        int ready;
        ready = 1;
        for (int s = 0; s < 4; s++) if (pops[s] != sched[next_rekey] || rd_grp[s] >= 0) ready = 0;
        if (ready) begin do_rekey(next_rekey + 1); next_rekey++; end
      end
      @(negedge clk);
      pop_step();
      #(`TB_SETTLE);
      pop_check();
      all_done = 1;
      for (int s = 0; s < 4; s++) if (pops[s] < cur_P || rd_grp[s] >= 0) all_done = 0;
    end
    @(negedge clk); clear_sp();
  endtask

  task automatic wait_idle(input string what);
    int t;
    t = 0;
    @(negedge clk); #(`TB_SETTLE);
    while (!(&eng_idle)) begin @(negedge clk); #(`TB_SETTLE); t++; if (t > 300) begin errors++; $display("  %s: engines never idle", what); break; end end
  endtask

  task automatic check_blocks(input logic [63:0] exp, input string what);
    if (blk_count != exp) begin errors++; $display("  %s: block counter %0d (exp %0d)", what, blk_count, exp); end
  endtask

  // indexed draws
  task automatic run_indexed(input int i);
    int sp, to_latch, e, acc_edge, first_lane, lane_exp, n_lanes, entry, t0, expect_exact;
    logic [31:0] mask, exp_fault;
    sp = idxreq[i][114:113]; to_latch = idxreq[i][112]; mask = idxreq[i][31:0];
    e = sp / STREAMS;
    for (int l = 0; l < 32; l++) cur_elem[sp][l] = idx_elem[i*32 + l];
    for (int l = 0; l < 32; l++) exp_fault[l] = mask[l] & (|idx_elem[i*32 + l][63:47]);
    fault_seen[sp] = '0;
    expect_exact = eng_idle[e];
    @(negedge clk);
    if (to_latch) begin
      sp_alloc_v[sp] = 1'b1; sp_alloc_indexed[sp] = 1'b1; sp_alloc_warp[sp] = 4'd15; sp_alloc_mask[sp] = mask;
      sp_idx_site[sp] = idxreq[i][112-1:96]; sp_idx_seq[sp] = idxreq[i][95:32];
      #(`TB_SETTLE);
      while (!(sp_alloc_rdy[sp] && !sp_alloc_dup[sp])) begin @(negedge clk); #(`TB_SETTLE); end
      entry = sp_alloc_idx[sp];
      acc_edge = cyc;
      @(negedge clk);
      sp_alloc_v[sp] = 1'b0; sp_alloc_indexed[sp] = 1'b0;
      while (!sp_pool_filled[sp][entry]) @(negedge clk);
      t0 = cyc - acc_edge;
      // 1 + 32 lanes + 11 of the pipeline = 44 cycles
      if (expect_exact && t0 != 44) begin errors++; $display("  indexed latch fill %0d: filled after %0d cycles (exp 44)", i, t0); end
      if (t0 > 44 + 24) begin errors++; $display("  indexed latch fill %0d: filled after %0d cycles (> 44 + drain bound)", i, t0); end
      for (int g = 0; g < 8; g++) begin
        sp_ra_idx[sp] = entry[1:0]; sp_ra_grp[sp] = g[2:0];
        #(`TB_SETTLE);
        for (int j = 0; j < 4; j++) begin
          if (sp_ra_blk[sp][j] !== exp_idx[i*32 + g*4 + j]) begin
            errors++;
            if (errors <= 10) $display("  INDEXED MISMATCH req %0d lane %0d (latch): got %h exp %h", i, g*4+j, sp_ra_blk[sp][j], exp_idx[i*32 + g*4 + j]);
          end
          n_latch_fills++;
        end
        @(negedge clk);
      end
      sp_rel_v[sp] = 2'b10; sp_rel_idx[sp][1] = entry[1:0];
      @(negedge clk);
      sp_rel_v[sp] = 2'b00;
    end else begin
      rd_v[sp] = 1'b1; rd_site[sp] = idxreq[i][111:96]; rd_seq[sp] = idxreq[i][95:32]; rd_mask[sp] = mask;
      #(`TB_SETTLE);
      while (!rd_rdy[sp]) begin @(negedge clk); #(`TB_SETTLE); end
      acc_edge = cyc;
      @(negedge clk);
      rd_v[sp] = 1'b0;
      first_lane = -1; n_lanes = 0; lane_exp = 0;
      while (lane_exp < 32) begin
        @(posedge clk);
        if (rd_out_v[sp]) begin
          while (lane_exp < 32 && !mask[lane_exp]) lane_exp++;
          if (lane_exp >= 32 || rd_out_lane[sp] != lane_exp[4:0]) begin
            errors++; if (errors <= 10) $display("  RandDraw %0d: lane order: got lane %0d exp %0d", i, rd_out_lane[sp], lane_exp);
            lane_exp = 32;
          end else begin
            if (rd_out_blk[sp] !== exp_idx[i*32 + lane_exp]) begin
              errors++; if (errors <= 10) $display("  RandDraw %0d lane %0d: got %h exp %h", i, lane_exp, rd_out_blk[sp], exp_idx[i*32 + lane_exp]);
            end
            if (rd_out_last[sp] !== (lane_exp == 31)) begin errors++; if (errors <= 10) $display("  RandDraw %0d: last flag wrong on lane %0d", i, lane_exp); end
            if (first_lane < 0) begin
              first_lane = lane_exp;
              if (expect_exact && cyc - acc_edge != 12 + lane_exp) begin
                errors++; $display("  RandDraw %0d: first lane %0d at %0d cycles (exp %0d)", i, lane_exp, cyc - acc_edge, 12 + lane_exp);
              end
              if (cyc - acc_edge > 12 + lane_exp + 24) begin errors++; $display("  RandDraw %0d: first lane too late (%0d)", i, cyc - acc_edge); end
            end
            n_lanes++; n_rd_lanes++;
            lane_exp++;
            while (lane_exp < 32 && !mask[lane_exp]) lane_exp++;    // inactive lanes are skipped
          end
        end
        if (cyc - acc_edge > 200) begin
          errors++;
          $display("  RandDraw %0d: lanes never delivered (sp %0d idle %0d rd_rdy %0d fifo %0d mask %h got %0d lanes)",
                   i, sp, eng_idle[sp / STREAMS], rd_rdy[sp], fifo_cnt[sp], mask, n_lanes);
          lane_exp = 32;
        end
      end
      @(negedge clk);
    end
    // faults
    repeat (2) @(negedge clk);
    if (fault_seen[sp] !== exp_fault) begin
      errors++; if (errors <= 10) $display("  indexed %0d: fault lanes %h (exp %h)", i, fault_seen[sp], exp_fault);
    end
    for (int l = 0; l < 32; l++) n_faults += exp_fault[l];
    n_idx_done++;
  endtask

  // teardown: drain, zeroize
  task automatic teardown();
    int t;
    @(negedge clk); clear_sp();
    ctl_drain = 1'b1;
    t = 0;
    @(negedge clk); #(`TB_SETTLE);
    while (!ctl_drained) begin @(negedge clk); #(`TB_SETTLE); t++; if (t > 200) begin errors++; $display("  teardown: drain never completed"); break; end end
    @(negedge clk); ctl_zeroize = 1'b1;
    @(negedge clk); ctl_zeroize = 1'b0;
    #(`TB_SETTLE);
    if (key_valid || fail_stop || blk_count != 64'd0) begin errors++; $display("  teardown: key_valid %0d fail_stop %0d blk_count %0d after zeroize", key_valid, fail_stop, blk_count); end
    for (int s = 0; s < 4; s++) if (fifo_cnt[s] != 6'd0 || |sp_pool_valid[s]) begin errors++; $display("  teardown: FIFO / pool %0d not cleared", s); end
    for (int i = 0; i < 11; i++) if (dut.u_keystore.rk_q[i] !== 128'h0) begin errors++; $display("  teardown: round key %0d not zeroized", i); end
    if (dut.g_eng[0].u_ctr.ctr_q[0] !== '0) begin errors++; $display("  teardown: stream counter not zeroized"); end
    if (dut.g_sp[0].u_fifo.blk_q[0] !== 128'h0 || dut.g_sp[3].u_pool.blk_q[0][0] !== 128'h0) begin errors++; $display("  teardown: FIFO / pool data not zeroized"); end
    @(negedge clk); ctl_drain = 1'b0;
  endtask

  initial begin
    $readmemh({`VEC_DIR, "/keys.memh"}, keys);
    $readmemh({`VEC_DIR, "/sched.memh"}, sched);
    $readmemh({`VEC_DIR, "/exp_pop.memh"}, exp_pop);
    $readmemh({`VEC_DIR, "/idx.memh"}, idxreq);
    $readmemh({`VEC_DIR, "/idx_elem.memh"}, idx_elem);
    $readmemh({`VEC_DIR, "/exp_idx.memh"}, exp_idx);
    $readmemh({`VEC_DIR, "/exp_pop2.memh"}, exp_pop2);
    sm_id = TB_SM_ID[9:0];
    kl_valid = 1'b0; kl_key = '0; ctl_drain = 1'b0; ctl_flush = 1'b0; ctl_zeroize = 1'b0;
    clear_sp();
    for (int s = 0; s < 4; s++) begin pops[s] = 0; rd_grp[s] = -1; rd_entry[s] = 0; fault_seen[s] = '0; cur_elem[s] = '0; end
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    #(`TB_SETTLE);
    if (key_valid) begin errors++; $display("  key_valid high after reset"); end
    // phase 0
    install_key(0);
    // phase 1
    run_pops(1, P);
    if (next_rekey != R) begin errors++; $display("  %0d of %0d rekeys performed", next_rekey, R); end
    // blocks: 32 x (draws + rekeys + full FIFO) per sub-partition
    wait_idle("after phase 1");
    check_blocks(64'(4 * 32 * (P + R + 1)), "after phase 1");
    // phase 2
    for (int i = 0; i < TB_N_IDX; i++) run_indexed(i);
    repeat (40) @(posedge clk);
    if (n_faults != TB_N_FAULT_LANES) begin errors++; $display("  %0d fault lanes seen (exp %0d)", n_faults, TB_N_FAULT_LANES); end
    wait_idle("after phase 2");
    check_blocks(64'(4 * 32 * (P + R + 1) + 32 * TB_N_IDX), "after phase 2");
    // phase 3
    teardown();
    install_key(R + 1);
    run_pops(3, P2);
    wait_idle("after phase 3");
    check_blocks(64'(4 * 32 * (P2 + 1)), "after the re-create");
    // counter set to 2^115 - 3: three more blocks, then the fail-stop
    dut.g_eng[0].u_ctr.ctr_q[0] = {115{1'b1}} - 115'd2;
    run_pops(9, 1);                        // empty the FIFOs
    begin
      int t;
      t = 0;
      @(negedge clk); #(`TB_SETTLE);
      while (!fail_stop && t < 80) begin @(negedge clk); #(`TB_SETTLE); t++; end
      if (!fail_stop) begin errors++; $display("  wrap: fail_stop never rose"); end
      repeat (20) @(negedge clk); #(`TB_SETTLE);
      if (fifo_cnt[0] != 6'd3) begin errors++; $display("  wrap: FIFO 0 holds %0d blocks (exp 3: the last three counters)", fifo_cnt[0]); end
      sp_alloc_v[0] = 1'b1; sp_alloc_warp[0] = 4'd9; sp_alloc_mask[0] = '1; #(`TB_SETTLE);
      if (sp_alloc_rdy[0]) begin errors++; $display("  wrap: a P0 was accepted after the fail-stop"); end
      @(negedge clk); sp_alloc_v[0] = 1'b0;
      teardown();
      if (fail_stop) begin errors++; $display("  wrap: fail_stop survived the teardown"); end
    end
    if (n_blocks_checked != 4 * P * 32) begin errors++; $display("  streamed blocks checked %0d (exp %0d)", n_blocks_checked, 4*P*32); end
    if (errors == 0)
      $display("[PASS] %s : E=%0d, %0d streamed draws exact (%0d blocks, %0d rekeys), %0d indexed draws (%0d register lanes, %0d latch lanes, %0d range faults) exact, %0d re-create draws, block counter exact",
               `VEC_DIR, E, 4*P, n_blocks_checked, n_rekeys, n_idx_done, n_rd_lanes, n_latch_fills, n_faults, 4*P2);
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
