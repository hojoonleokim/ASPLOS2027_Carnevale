// Testbench of csprng_keyexpand, csprng_keystore and csprng_aes128_pipe with the vectors of NIST AESAVS (ECB, 128-bit keys).
// vec.memh: {key[128], pt[128], ct[128]}. Checks ciphertexts, tags, order, latency and the number of key installs.
// Blocks under one key are issued back to back.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/aesavs_kat"
`endif
`define SIM_HALF_NS 5
// delay from a clock edge to the sampling of combinational outputs
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_csprng_aes_kat;
  `include "params.svh"
  localparam int TAG_W  = 12;
  localparam int FLIGHT = 32;               // more than the 11 blocks of the pipeline

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  // key path
  logic               kl_valid, kl_ready, kx_busy, install_ok;
  logic [127:0]       kl_key;
  logic               wr_v, wr_begin, wr_done;
  logic [3:0]         wr_idx;
  logic [127:0]       wr_rk;
  logic               invalidate, zeroize, key_valid, install_ack;
  logic [10:0][127:0] rk;
  // AES engine
  logic               in_valid, out_valid;
  logic [127:0]       ctr_blk, rand_blk;
  logic [TAG_W-1:0]   in_tag, out_tag;

  int n_acc = 0, n_rcv = 0, n_inst = 0, errors = 0;
  int cyc = 0;

  // as in csprng_sm_core
  assign install_ok = ~key_valid & (n_acc == n_rcv);

  csprng_keyexpand #(.SBOX_IMPL(TB_SBOX_IMPL)) u_kx (
    .clk(clk), .rst(rst), .kl_valid(kl_valid), .kl_ready(kl_ready), .kl_key(kl_key), .install_ok(install_ok),
    .busy(kx_busy), .wr_v(wr_v), .wr_idx(wr_idx), .wr_rk(wr_rk), .wr_begin(wr_begin), .wr_done(wr_done)
  );
  csprng_keystore u_ks (
    .clk(clk), .rst(rst), .wr_v(wr_v), .wr_idx(wr_idx), .wr_rk(wr_rk), .wr_begin(wr_begin), .wr_done(wr_done),
    .invalidate(invalidate), .zeroize(zeroize), .rk(rk), .key_valid(key_valid), .install_ack(install_ack)
  );
  csprng_aes128_pipe #(.SBOX_IMPL(TB_SBOX_IMPL), .TAG_W(TAG_W)) dut (
    .clk(clk), .rst(rst), .in_valid(in_valid), .ctr_blk(ctr_blk), .in_tag(in_tag), .rk(rk),
    .out_valid(out_valid), .rand_blk(rand_blk), .out_tag(out_tag)
  );

  logic [383:0] vec [TB_N_VEC];
  function automatic logic [127:0] v_key(input int i); return vec[i][383:256]; endfunction
  function automatic logic [127:0] v_pt (input int i); return vec[i][255:128]; endfunction
  function automatic logic [127:0] v_ct (input int i); return vec[i][127:0];   endfunction

  int           acc_edge [FLIGHT];
  logic [127:0] cur_key;
  bit           have_key = 1'b0;

  always @(posedge clk) cyc <= cyc + 1;

  // results
  always @(posedge clk) begin
    if (!rst && out_valid) begin
      if (n_rcv >= n_acc) begin
        errors++;
        if (errors <= 10) $display("  EXTRA result (received %0d, accepted %0d)", n_rcv + 1, n_acc);
      end else begin
        if (rand_blk !== v_ct(n_rcv)) begin
          errors++;
          if (errors <= 10) $display("  MISMATCH record %0d: key %h pt %h -> got %h exp %h",
                                     n_rcv, v_key(n_rcv), v_pt(n_rcv), rand_blk, v_ct(n_rcv));
        end
        if (out_tag !== n_rcv[TAG_W-1:0]) begin
          errors++;
          if (errors <= 10) $display("  TAG block %0d: got %h exp %h", n_rcv, out_tag, n_rcv[TAG_W-1:0]);
        end
        if (cyc - acc_edge[n_rcv % FLIGHT] != TB_LAT) begin
          errors++;
          if (errors <= 10) $display("  LATENCY block %0d: %0d (exp %0d)", n_rcv, cyc - acc_edge[n_rcv % FLIGHT], TB_LAT);
        end
      end
      n_rcv++;
    end
  end

  task automatic drain;
    in_valid = 1'b0;
    while (n_rcv != n_acc) @(negedge clk);
  endtask

  task automatic install_key(input logic [127:0] k);
    drain();
    if (key_valid) begin
      invalidate = 1'b1; @(negedge clk); invalidate = 1'b0; #(`TB_SETTLE);
      if (key_valid) begin errors++; $display("  invalidate did not clear key_valid"); end
    end
    kl_valid = 1'b1; kl_key = k;
    #(`TB_SETTLE);
    while (!kl_ready) begin @(negedge clk); #(`TB_SETTLE); end
    @(negedge clk);
    kl_valid = 1'b0; kl_key = '0;
    #(`TB_SETTLE);
    while (!key_valid) begin @(negedge clk); #(`TB_SETTLE); end
    cur_key = k; have_key = 1'b1; n_inst++;
  endtask

  task automatic issue(input logic [127:0] blk);
    in_valid = 1'b1; ctr_blk = blk; in_tag = n_acc[TAG_W-1:0];
    acc_edge[n_acc % FLIGHT] = cyc; n_acc++;
    @(negedge clk);
    in_valid = 1'b0;
  endtask

  initial begin
    $readmemh({`VEC_DIR, "/vec.memh"}, vec);
    kl_valid = 1'b0; kl_key = '0; invalidate = 1'b0; zeroize = 1'b0;
    in_valid = 1'b0; ctr_blk = '0; in_tag = '0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    #(`TB_SETTLE);
    if (key_valid) begin errors++; $display("  key_valid high after reset"); end
    @(negedge clk);
    for (int i = 0; i < TB_N_VEC; i++) begin
      if (!have_key || v_key(i) !== cur_key) install_key(v_key(i));
      issue(v_pt(i));
    end
    drain();
    repeat (TB_LAT + 8) @(posedge clk);
    if (n_acc != TB_N_VEC || n_rcv != TB_N_VEC) begin
      errors++;
      $display("  count mismatch: accepted %0d received %0d exp %0d", n_acc, n_rcv, TB_N_VEC);
    end
    if (n_inst != TB_N_INST) begin
      errors++;
      $display("  key installs %0d (exp %0d)", n_inst, TB_N_INST);
    end
    if (errors != 0)
      $display("[FAIL] %s : %0d mismatches", `VEC_DIR, errors);
    else
      $display("[PASS] %s : NIST AESAVS ECB-128 encrypt: KAT %0d (GFSbox %0d, KeySbox %0d, VarKey %0d, VarTxt %0d) + MMT %0d blocks exact through keyexpand -> keystore -> pipe, %0d key installs, latency %0d",
               `VEC_DIR, TB_N_GFSBOX + TB_N_KEYSBOX + TB_N_VARKEY + TB_N_VARTXT, TB_N_GFSBOX, TB_N_KEYSBOX,
               TB_N_VARKEY, TB_N_VARTXT, TB_N_MMT, n_inst, TB_LAT);
    $finish;
  end

  initial begin
    #(8.0 * TB_N_CYC * `SIM_HALF_NS);
    $display("[FAIL] TIMEOUT %s", `VEC_DIR);
    $finish;
  end
endmodule
