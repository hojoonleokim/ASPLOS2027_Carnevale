// Testbench of csprng_context_ctrl with models of the DRBG and of TB_N_SM SMs that answer after random delays.
// Checks create, sequence numbers, launches that are rejected, rekeys, fail_stop, exhaustion of the sequence number,
// teardown, and that no launch is accepted without a valid context.
`timescale 1ns/1ps
`ifndef VEC_DIR
  `define VEC_DIR "vectors/ctx"
`endif
`define SIM_HALF_NS 5
`define TB_SETTLE (`SIM_HALF_NS * 0.25)

module tb_csprng_context_ctrl;
  `include "params.svh"
  localparam int N = TB_N_SM;
  localparam logic [63:0] Q_MAX   = 64'd4294967296;
  localparam logic [63:0] RESERVE = 64'(N) * 64'd172;

  logic clk = 1'b0;
  logic rst = 1'b1;
  always #(`SIM_HALF_NS) clk = ~clk;

  logic         create_v, teardown_v, cmd_ready;
  logic         launch_v, launch_advance, launch_ready, launch_reject;
  logic [63:0]  launch_bound, grid_seq;
  logic         drbg_req, drbg_valid;
  logic [127:0] drbg_key;
  logic         bcast_v, sm_drain, sm_flush, sm_zeroize, ctx_valid, fail_stop;
  logic [127:0] bcast_key;
  logic [N-1:0] sm_key_valid, sm_drained, sm_flushed, sm_fail_stop;
  logic [3:0]   state_dbg;

  csprng_context_ctrl #(.N_SM(N), .Q_MAX(Q_MAX), .PREFETCH_RESERVE(RESERVE)) dut (
    .clk(clk), .rst(rst), .create_v(create_v), .teardown_v(teardown_v), .cmd_ready(cmd_ready),
    .launch_v(launch_v), .launch_advance(launch_advance), .launch_bound(launch_bound),
    .launch_ready(launch_ready), .launch_reject(launch_reject), .grid_seq(grid_seq),
    .drbg_req(drbg_req), .drbg_valid(drbg_valid), .drbg_key(drbg_key),
    .bcast_v(bcast_v), .bcast_key(bcast_key), .sm_key_valid(sm_key_valid),
    .sm_drain(sm_drain), .sm_drained(sm_drained), .sm_flush(sm_flush), .sm_flushed(sm_flushed),
    .sm_zeroize(sm_zeroize), .sm_fail_stop(sm_fail_stop), .ctx_valid(ctx_valid), .fail_stop(fail_stop), .state_dbg(state_dbg)
  );

  int errors = 0, seed = 32'h0C7C;
  int n_launch = 0, n_no_advance = 0, n_reject = 0, n_rekey = 0, n_create = 0, n_teardown = 0, n_keys = 0;
  logic [127:0] cur_key;
  logic [63:0]  m_seq, m_used;

  // SMs
  logic [N-1:0][5:0] inst_cnt, drain_cnt, flush_cnt;
  always @(posedge clk) begin
    if (rst) begin
      sm_key_valid <= '0; sm_drained <= '0; sm_flushed <= '0;
      for (int i = 0; i < N; i++) begin inst_cnt[i] <= 0; drain_cnt[i] <= 0; flush_cnt[i] <= 0; end
    end else begin
      for (int i = 0; i < N; i++) begin
        if (sm_zeroize) begin
          sm_key_valid[i] <= 1'b0; sm_drained[i] <= 1'b0; sm_flushed[i] <= 1'b0; inst_cnt[i] <= 0; drain_cnt[i] <= 0; flush_cnt[i] <= 0;
        end else begin
          // install: 11 cycles and a random delay
          if (bcast_v && !sm_key_valid[i]) begin
            if (inst_cnt[i] == 0) inst_cnt[i] <= 11 + ($urandom % 5);
            else if (inst_cnt[i] == 1) begin sm_key_valid[i] <= 1'b1; inst_cnt[i] <= 0; end
            else inst_cnt[i] <= inst_cnt[i] - 1;
          end
          // drain: after a random delay
          if (sm_drain && !sm_drained[i]) begin
            if (drain_cnt[i] == 0) drain_cnt[i] <= 2 + ($urandom % 30);
            else if (drain_cnt[i] == 1) begin sm_drained[i] <= 1'b1; drain_cnt[i] <= 0; end
            else drain_cnt[i] <= drain_cnt[i] - 1;
          end
          if (!sm_drain) begin sm_drained[i] <= 1'b0; drain_cnt[i] <= 0; end
          // flush: after 1 to 3 cycles, the key becomes invalid
          if (sm_flush && !sm_flushed[i]) begin
            if (flush_cnt[i] == 0) flush_cnt[i] <= 1 + ($urandom % 3);
            else if (flush_cnt[i] == 1) begin sm_flushed[i] <= 1'b1; sm_key_valid[i] <= 1'b0; flush_cnt[i] <= 0; end
            else flush_cnt[i] <= flush_cnt[i] - 1;
          end
          if (!sm_flush) begin sm_flushed[i] <= 1'b0; flush_cnt[i] <= 0; end
        end
      end
    end
  end
  // protocol checks
  always @(posedge clk) begin
    if (!rst) begin
      if (sm_flush && !(&sm_drained)) begin errors++; if (errors <= 10) $display("  flush asserted before every SM drained"); end
      if (sm_zeroize && !(&sm_drained)) begin errors++; if (errors <= 10) $display("  zeroize asserted before every SM drained"); end
      if (launch_ready && !ctx_valid) begin errors++; if (errors <= 10) $display("  launch accepted without a valid context"); end
      if (bcast_v && bcast_key !== cur_key) begin errors++; if (errors <= 10) $display("  broadcast key differs from the DRBG output"); end
      if (!bcast_v && bcast_key !== 128'h0) begin errors++; if (errors <= 10) $display("  transient broadcast register not zeroized"); end
    end
  end
  // DRBG: a new key 3 cycles after the request
  int drbg_cnt = 0;
  always @(posedge clk) begin
    if (rst) begin drbg_valid <= 1'b0; drbg_key <= '0; drbg_cnt <= 0; end
    else begin
      drbg_valid <= 1'b0;
      if (drbg_req && drbg_cnt == 0) drbg_cnt <= 3;
      else if (drbg_req && drbg_cnt == 1) begin
        drbg_valid <= 1'b1; drbg_key <= {$urandom, $urandom, $urandom, $urandom} | 128'h1; drbg_cnt <= 0;
        n_keys <= n_keys + 1;
      end else if (drbg_cnt > 1) drbg_cnt <= drbg_cnt - 1;
    end
  end
  always @(posedge clk) if (drbg_valid) cur_key <= drbg_key;

  task automatic wait_ready(input string what, input int max);
    int t;
    t = 0;
    #(`TB_SETTLE);
    while (!cmd_ready) begin @(negedge clk); #(`TB_SETTLE); t++; if (t > max) begin errors++; $display("  %s: cmd_ready never rose", what); break; end end
  endtask

  task automatic do_create();
    int keys0;
    keys0 = n_keys;
    @(negedge clk); create_v = 1'b1; @(negedge clk); create_v = 1'b0;
    wait_ready("create", 400);
    if (!ctx_valid) begin errors++; $display("  create: ctx_valid low"); end
    if (n_keys != keys0 + 1) begin errors++; $display("  create: %0d keys drawn (exp 1)", n_keys - keys0); end
    if (!(&sm_key_valid)) begin errors++; $display("  create: not every SM holds the key"); end
    m_seq = '0; m_used = RESERVE; n_create++;
  endtask

  // outcome: 0 accepted, 1 accepted with launch_advance = 0, 2 rejected, 3 not accepted within max cycles
  task automatic do_launch(input int advance, input logic [63:0] bound, input int max, output int outcome, output logic [63:0] seq);
    int t, keys0;
    keys0 = n_keys;
    @(negedge clk); launch_v = 1'b1; launch_advance = advance[0]; launch_bound = bound;
    #(`TB_SETTLE);
    t = 0;
    while (!launch_ready && t < max) begin @(negedge clk); #(`TB_SETTLE); t++; end
    if (!launch_ready) begin outcome = 3; seq = '0; end
    else begin
      seq = grid_seq;
      outcome = launch_reject ? 2 : (advance ? 0 : 1);
      if (n_keys != keys0) n_rekey++;
    end
    @(negedge clk); launch_v = 1'b0;
  endtask

  task automatic check_launch(input int advance, input logic [63:0] bound, input int exp_outcome, input string what);
    int outcome, exp_rekey;
    logic [63:0] seq, exp_seq;
    int keys0;
    keys0 = n_keys;
    // model
    exp_rekey = 0; exp_seq = m_seq;
    if (advance && exp_outcome == 0) begin
      if (m_used + bound > Q_MAX) begin exp_rekey = 1; m_used = RESERVE; end
      m_used = m_used + bound; m_seq = m_seq + 1; exp_seq = m_seq;
    end
    do_launch(advance, bound, 3000, outcome, seq);
    if (outcome != exp_outcome) begin errors++; $display("  %s: outcome %0d (exp %0d)", what, outcome, exp_outcome); end
    else if (outcome != 2 && seq !== exp_seq) begin errors++; $display("  %s: grid_seq %0d (exp %0d)", what, seq, exp_seq); end
    if ((n_keys - keys0) != exp_rekey) begin errors++; $display("  %s: %0d rekeys (exp %0d)", what, n_keys - keys0, exp_rekey); end
    if (exp_rekey && !(&sm_key_valid)) begin errors++; $display("  %s: SMs not re-keyed", what); end
    case (outcome) 0: n_launch++; 1: n_no_advance++; 2: n_reject++; default: ; endcase
  endtask

  task automatic do_teardown();
    @(negedge clk); teardown_v = 1'b1; @(negedge clk); teardown_v = 1'b0;
    wait_ready("teardown", 400);
    if (ctx_valid || fail_stop) begin errors++; $display("  teardown: ctx_valid %0d fail_stop %0d", ctx_valid, fail_stop); end
    if (|sm_key_valid) begin errors++; $display("  teardown: SMs still hold a key"); end
    n_teardown++;
  endtask

  initial begin
    int outcome;
    logic [63:0] seq;
    void'($urandom(seed));
    create_v = 0; teardown_v = 0; launch_v = 0; launch_advance = 0; launch_bound = 0; sm_fail_stop = '0; cur_key = '0;
    repeat (4) @(posedge clk);
    @(negedge clk); rst = 1'b0;
    // no launch before create
    do_launch(1, 64'd100, 8, outcome, seq);
    if (outcome != 3) begin errors++; $display("  launch accepted before create (outcome %0d)", outcome); end
    do_create();
    // sequence numbers
    check_launch(1, 64'd1000, 0, "op 1 advance");
    check_launch(0, 64'd0, 1, "op 1 follow-up");
    check_launch(0, 64'd0, 1, "op 1 follow-up 2");
    check_launch(1, 64'd5, 0, "op 2 advance");
    for (int i = 0; i < TB_N_LAUNCH; i++) begin
      int adv;
      adv = $urandom % 2;
      check_launch(adv, 64'($urandom % 5000), adv ? 0 : 1, "random op");
    end
    // rejected
    check_launch(1, Q_MAX - RESERVE + 64'd1, 2, "reject");
    // rekey
    check_launch(1, Q_MAX - RESERVE - 64'd10, 0, "rekey op");
    check_launch(0, 64'd0, 1, "follow-up after the rekey");
    check_launch(1, 64'd7, 0, "op after the rekey");
    // second rekey, 3 blocks are left
    check_launch(1, 64'd4, 0, "second rekey");
    // fail-stop of an SM
    @(negedge clk); sm_fail_stop[N-1] = 1'b1; @(negedge clk); sm_fail_stop[N-1] = 1'b0;
    #(`TB_SETTLE);
    if (!fail_stop) begin errors++; $display("  SM fail-stop not latched"); end
    do_launch(1, 64'd1, 10, outcome, seq);
    if (outcome != 3) begin errors++; $display("  launch accepted under the fail-stop"); end
    do_launch(0, 64'd0, 10, outcome, seq);
    if (outcome != 3) begin errors++; $display("  launch without advance accepted under the fail-stop"); end
    do_teardown();
    do_launch(0, 64'd0, 6, outcome, seq);
    if (outcome != 3) begin errors++; $display("  launch accepted after the teardown"); end
    // create again: the sequence starts at 1
    do_create();
    check_launch(1, 64'd3, 0, "re-created op 1");
    if (m_seq != 64'd1) begin errors++; $display("  model seq %0d after re-create", m_seq); end
    check_launch(0, 64'd0, 1, "re-created follow-up");
    // last sequence number
    dut.seq_q = {64{1'b1}};
    do_launch(1, 64'd1, 10, outcome, seq);
    if (outcome != 3 || !fail_stop) begin errors++; $display("  SEQ wrap: outcome %0d fail_stop %0d (exp 3 / 1)", outcome, fail_stop); end
    do_teardown();
    do_create();
    check_launch(1, 64'd3, 0, "after the SEQ wrap");
    do_teardown();
    repeat (10) @(negedge clk);
    if (errors == 0)
      $display("[PASS] %s : N_SM=%0d, %0d creates, %0d teardowns, %0d ADVANCE launches, %0d launches without advance, %0d rejects, %0d rekeys, %0d DRBG keys; sequence / budget / fail-stop / zeroize exact",
               `VEC_DIR, N, n_create, n_teardown, n_launch, n_no_advance, n_reject, n_rekey, n_keys);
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
