// Testbench of csprng_aes128_pipe.
// req.memh: one record per cycle {valid, ksel[2], ctr[128], tag[12]}; keys.memh: 4 x 11 round keys;
// exp.memh: {block, tag} for every valid record. Checks blocks, tags, order and latency.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/aesp_kat"
`endif
`define SIM_HALF_NS 5

module tb_csprng_aes128_pipe;
  `include "params.svh"
  localparam int TAG_W = TB_TAG_W;

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic               in_valid, out_valid;
  logic [127:0]       ctr_blk, rand_blk;
  logic [TAG_W-1:0]   in_tag, out_tag;
  logic [10:0][127:0] rk;

  csprng_aes128_pipe #(.SBOX_IMPL(TB_SBOX_IMPL), .TAG_W(TAG_W)) dut (
    .clk(clk), .rst(rst), .in_valid(in_valid), .ctr_blk(ctr_blk), .in_tag(in_tag), .rk(rk),
    .out_valid(out_valid), .rand_blk(rand_blk), .out_tag(out_tag)
  );

  logic [1+2+128+TAG_W-1:0] req  [TB_N_ENT];
  logic [127:0]             keys [TB_N_KEYS*11];
  logic [128+TAG_W-1:0]     expv [TB_N_EXP];
  int cyc = 0;
  int n_acc = 0, n_rcv = 0, errors = 0;
  int acc_edge [TB_N_EXP];
  int cur_key = 0;

  always @(posedge clk) cyc <= cyc + 1;

  always @(posedge clk) begin
    if (!rst && out_valid) begin
      if (n_rcv < TB_N_EXP) begin
        if ({rand_blk, out_tag} !== expv[n_rcv]) begin
          errors++;
          if (errors <= 10) $display("  MISMATCH %0d: got %h/%h exp %h/%h", n_rcv, rand_blk, out_tag,
                                     expv[n_rcv][128+TAG_W-1:TAG_W], expv[n_rcv][TAG_W-1:0]);
        end
        if (n_rcv < n_acc && cyc - acc_edge[n_rcv] != TB_LAT) begin
          errors++;
          if (errors <= 10) $display("  LATENCY %0d: %0d (exp %0d)", n_rcv, cyc - acc_edge[n_rcv], TB_LAT);
        end
      end else begin
        errors++;
        if (errors <= 10) $display("  EXTRA result %0d", n_rcv);
      end
      n_rcv++;
    end
  end

  task automatic load_key(input int ks);
    for (int i = 0; i < 11; i++) rk[i] = keys[ks*11 + i];
    cur_key = ks;
  endtask

  initial begin
    $readmemh({`VEC_DIR, "/req.memh"}, req);
    $readmemh({`VEC_DIR, "/keys.memh"}, keys);
    $readmemh({`VEC_DIR, "/exp.memh"}, expv);
    in_valid = 1'b0; ctr_blk = '0; in_tag = '0;
    load_key(0);
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    for (int e = 0; e < TB_N_ENT; e++) begin
      @(negedge clk);
      in_valid = req[e][1+2+128+TAG_W-1];
      if (in_valid) begin
        int ks;
        ks = req[e][2+128+TAG_W-1 -: 2];
        if (ks != cur_key) load_key(ks);          // the pipeline is idle here
        ctr_blk = req[e][128+TAG_W-1 -: 128];
        in_tag  = req[e][TAG_W-1:0];
        acc_edge[n_acc] = cyc; n_acc++;
      end
    end
    @(negedge clk);
    in_valid = 1'b0;
    repeat (TB_LAT + 40) @(posedge clk);
    if (n_acc != TB_N_EXP || n_rcv != TB_N_EXP) begin
      errors++;
      $display("  count mismatch: acc %0d rcv %0d exp %0d", n_acc, n_rcv, TB_N_EXP);
    end
    if (errors == 0)
      $display("[PASS] %s : %0d AES-128 blocks exact in order (KATs first), latency %0d", `VEC_DIR, n_rcv, TB_LAT);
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
