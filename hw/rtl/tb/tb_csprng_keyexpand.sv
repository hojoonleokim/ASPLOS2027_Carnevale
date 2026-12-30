// Testbench of csprng_keyexpand and csprng_keystore.
// inst.memh: one key per install; exp.memh: its 11 round keys. Checks the round keys, 11 cycles per install, key_valid and
// install_ack, that no install starts while a key is valid or blocks are in flight, invalidate, and zeroize.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/keyexp"
`endif
`define SIM_HALF_NS 5
// delay from a clock edge to the sampling of combinational outputs
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_csprng_keyexpand;
  `include "params.svh"

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic              kl_valid, kl_ready, busy, install_ok, block_install;
  logic [127:0]      kl_key;
  logic              wr_v, wr_begin, wr_done;
  logic [3:0]        wr_idx;
  logic [127:0]      wr_rk;
  logic              invalidate, zeroize, key_valid, install_ack;
  logic [10:0][127:0] rk;

  // block_install = 1: blocks are in flight
  assign install_ok = ~key_valid & ~block_install;

  csprng_keyexpand #(.SBOX_IMPL(TB_SBOX_IMPL)) u_kx (
    .clk(clk), .rst(rst), .kl_valid(kl_valid), .kl_ready(kl_ready), .kl_key(kl_key), .install_ok(install_ok),
    .busy(busy), .wr_v(wr_v), .wr_idx(wr_idx), .wr_rk(wr_rk), .wr_begin(wr_begin), .wr_done(wr_done)
  );
  csprng_keystore u_ks (
    .clk(clk), .rst(rst), .wr_v(wr_v), .wr_idx(wr_idx), .wr_rk(wr_rk), .wr_begin(wr_begin), .wr_done(wr_done),
    .invalidate(invalidate), .zeroize(zeroize), .rk(rk), .key_valid(key_valid), .install_ack(install_ack)
  );
  logic [127:0] inst [TB_N_INST];
  logic [127:0] expv [TB_N_INST*11];
  int errors = 0;
  int cyc = 0;
  int n_ack = 0;
  always @(posedge clk) cyc <= cyc + 1;
  always @(posedge clk) if (!rst && install_ack) n_ack <= n_ack + 1;

  task automatic install(input int i, output int cycles);
    int t0;
    @(negedge clk);
    kl_valid = 1'b1; kl_key = inst[i];
    #(`TB_SETTLE);
    while (!kl_ready) begin @(negedge clk); #(`TB_SETTLE); end
    t0 = cyc;
    @(negedge clk);
    kl_valid = 1'b0;
    #(`TB_SETTLE);
    if (key_valid) begin errors++; $display("  install %0d: key_valid not cleared at begin", i); end
    while (busy) begin
      if (kl_ready) begin errors++; $display("  install %0d: kl_ready high while busy", i); end
      if (key_valid) begin errors++; $display("  install %0d: key_valid high during the install", i); end
      @(negedge clk); #(`TB_SETTLE);
    end
    cycles = cyc - t0;
    if (!key_valid) begin errors++; $display("  install %0d: key_valid low after the install", i); end
  endtask

  task automatic check_rk(input int i, input string what);
    int bad;
    bad = 0;
    for (int r = 0; r < 11; r++) if (rk[r] !== expv[i*11 + r]) bad++;
    if (bad) begin errors++; $display("  %s: %0d round-key mismatches (install %0d)", what, bad, i); end
  endtask

  initial begin
    int cycles, bad;
    $readmemh({`VEC_DIR, "/inst.memh"}, inst);
    $readmemh({`VEC_DIR, "/exp.memh"}, expv);
    kl_valid = 1'b0; kl_key = '0; block_install = 1'b0; invalidate = 1'b0; zeroize = 1'b0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    #(`TB_SETTLE);
    if (key_valid) begin errors++; $display("  key_valid high after reset"); end
    for (int i = 0; i < TB_N_INST; i++) begin
      if (i > 0) begin
        // no install over a valid key
        @(negedge clk); kl_valid = 1'b1; kl_key = inst[i]; #(`TB_SETTLE);
        repeat (4) begin if (kl_ready) begin errors++; $display("  install %0d accepted over a valid key", i); end @(negedge clk); #(`TB_SETTLE); end
        kl_valid = 1'b0;
        if (i == TB_N_INST - 1) begin
          // zeroize
          @(negedge clk); zeroize = 1'b1; @(negedge clk); zeroize = 1'b0; #(`TB_SETTLE);
          bad = 0; for (int r = 0; r < 11; r++) if (rk[r] !== 128'h0) bad++;
          if (bad || key_valid) begin errors++; $display("  zeroize: %0d non-zero round keys, key_valid %0d", bad, key_valid); end
        end else begin
          // invalidate
          @(negedge clk); invalidate = 1'b1; @(negedge clk); invalidate = 1'b0; #(`TB_SETTLE);
          if (key_valid) begin errors++; $display("  invalidate did not clear key_valid"); end
          check_rk(i - 1, "bank after invalidate");
        end
        // no install while blocks are in flight
        block_install = 1'b1;
        @(negedge clk); kl_valid = 1'b1; #(`TB_SETTLE);
        repeat (5) begin if (kl_ready) begin errors++; $display("  install %0d accepted while not drained", i); end @(negedge clk); #(`TB_SETTLE); end
        block_install = 1'b0; kl_valid = 1'b0;
        #(`TB_SETTLE);
        if (!kl_ready) begin errors++; $display("  kl_ready stuck low after the drain"); end
      end
      install(i, cycles);
      if (cycles != 11) begin errors++; $display("  install %0d took %0d cycles (exp 11)", i, cycles); end
      @(negedge clk); #(`TB_SETTLE);
      check_rk(i, "read-back");
      if (n_ack != i + 1) begin errors++; $display("  install %0d: %0d acks (exp %0d)", i, n_ack, i + 1); end
    end
    @(negedge clk);
    if (errors == 0)
      $display("[PASS] %s : %0d context-key installs, 11 cycles each, round keys exact on the static fanout, key_valid / ack / install_ok / invalidate / zeroize lifecycle", `VEC_DIR, TB_N_INST);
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
