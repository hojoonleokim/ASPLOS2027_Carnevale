// Context controller, one per GPU.
//   create     a 128-bit key from the CTR_DRBG is broadcast until every SM holds it
//   launch     with launch_advance = 1: reserves launch_bound AES blocks and increments the 64-bit sequence number grid_seq
//   rekey      before a launch that does not fit in the Q_MAX blocks of the key: drain, flush, new key;
//              the sequence number continues
//   reject     the bound does not fit under any key
//   teardown   drain, then all keys, data and counters are cleared
//   fail_stop  after the last value of a stream counter or of the sequence number, until the teardown
// Each key is charged PREFETCH_RESERVE blocks for the blocks that a flush may discard.
module csprng_context_ctrl #(
  parameter int          N_SM             = 132,
  parameter logic [63:0] Q_MAX            = 64'd4294967296,
  parameter logic [63:0] PREFETCH_RESERVE = 64'(N_SM) * 64'd172   // per SM: 4 x 32 in the FIFOs, 4 x 11 in flight
)(
  input  logic              clk,
  input  logic              rst,
  // commands
  input  logic              create_v,
  input  logic              teardown_v,
  output logic              cmd_ready,
  // launches
  input  logic              launch_v,
  input  logic              launch_advance,
  input  logic [63:0]       launch_bound,
  output logic              launch_ready,
  output logic              launch_reject,
  output logic [63:0]       grid_seq,
  // CTR_DRBG
  output logic              drbg_req,
  input  logic              drbg_valid,
  input  logic [127:0]      drbg_key,
  // SMs
  output logic              bcast_v,
  output logic [127:0]      bcast_key,
  input  logic [N_SM-1:0]   sm_key_valid,
  output logic              sm_drain,
  input  logic [N_SM-1:0]   sm_drained,
  output logic              sm_flush,
  input  logic [N_SM-1:0]   sm_flushed,
  output logic              sm_zeroize,
  input  logic [N_SM-1:0]   sm_fail_stop,
  // status
  output logic              ctx_valid,
  output logic              fail_stop,
  output logic [3:0]        state_dbg
);
  typedef enum logic [3:0] {S_IDLE, S_KEYREQ, S_INSTALL, S_READY, S_DRAIN, S_FLUSH, S_TD_DRAIN, S_ZEROIZE} state_t;
  state_t       st_q;
  logic [63:0]  seq_q, used_q;
  logic [127:0] bcast_q;
  logic         fail_q, rekey_pend_q;      // rekey_pend: a launch waits for the new key

  logic         all_key_valid, all_drained, all_flushed;
  logic [64:0]  used_plus_bound, bound_plus_reserve;
  logic         fits_ever, fits_now, seq_wrap, adv_launch;

  assign all_key_valid      = &sm_key_valid;
  assign all_drained        = &sm_drained;
  assign all_flushed        = &sm_flushed;
  assign used_plus_bound    = {1'b0, used_q} + {1'b0, launch_bound};
  assign bound_plus_reserve = {1'b0, launch_bound} + {1'b0, PREFETCH_RESERVE};
  assign fits_ever          = (bound_plus_reserve <= {1'b0, Q_MAX});
  assign fits_now           = (used_plus_bound <= {1'b0, Q_MAX});
  assign seq_wrap           = &seq_q;
  assign adv_launch         = launch_v & launch_advance;

  // outputs
  always_comb begin
    cmd_ready = (st_q == S_IDLE) | (st_q == S_READY);
    launch_ready = 1'b0; launch_reject = 1'b0; grid_seq = seq_q;
    drbg_req = (st_q == S_KEYREQ);
    bcast_v  = (st_q == S_INSTALL);
    bcast_key = bcast_q;
    sm_drain = (st_q == S_DRAIN) | (st_q == S_FLUSH) | (st_q == S_TD_DRAIN) |
               (rekey_pend_q & ((st_q == S_KEYREQ) | (st_q == S_INSTALL)));
    sm_flush = (st_q == S_FLUSH);
    sm_zeroize = (st_q == S_ZEROIZE);
    ctx_valid = (st_q == S_READY);
    fail_stop = fail_q;
    state_dbg = st_q;
    if (st_q == S_READY && launch_v && !fail_q) begin
      if (!launch_advance) begin
        launch_ready = 1'b1;
      end else if (!fits_ever) begin
        launch_ready = 1'b1; launch_reject = 1'b1;
      end else if (fits_now && !seq_wrap) begin
        launch_ready = 1'b1; grid_seq = seq_q + 64'd1;
      end
    end
  end

  // state
  always_ff @(posedge clk) begin
    if (rst) begin
      st_q <= S_IDLE; seq_q <= '0; used_q <= '0; bcast_q <= '0; fail_q <= 1'b0; rekey_pend_q <= 1'b0;
    end else begin
      if (|sm_fail_stop && st_q != S_IDLE) fail_q <= 1'b1;
      case (st_q)
        S_IDLE: begin
          if (create_v) st_q <= S_KEYREQ;
        end
        S_KEYREQ: begin
          if (drbg_valid) begin bcast_q <= drbg_key; st_q <= S_INSTALL; end
        end
        S_INSTALL: begin
          if (all_key_valid) begin
            bcast_q <= '0;
            used_q  <= PREFETCH_RESERVE;
            st_q    <= S_READY;
          end
        end
        S_READY: begin
          rekey_pend_q <= 1'b0;
          if (teardown_v) begin
            st_q <= S_TD_DRAIN;
          end else if (adv_launch && !fail_q) begin
            if (!fits_ever) begin
              ;                                     // rejected
            end else if (seq_wrap) begin
              fail_q <= 1'b1;                       // sequence number exhausted
            end else if (!fits_now) begin
              rekey_pend_q <= 1'b1; st_q <= S_DRAIN;
            end else begin
              used_q <= used_plus_bound[63:0];
              seq_q  <= seq_q + 64'd1;
            end
          end
        end
        S_DRAIN: begin
          if (all_drained) st_q <= S_FLUSH;
        end
        S_FLUSH: begin
          if (all_flushed) st_q <= S_KEYREQ;
        end
        S_TD_DRAIN: begin
          if (all_drained) st_q <= S_ZEROIZE;
        end
        S_ZEROIZE: begin
          seq_q <= '0; used_q <= '0; bcast_q <= '0; fail_q <= 1'b0; rekey_pend_q <= 1'b0;
          st_q <= S_IDLE;
        end
        default: st_q <= S_IDLE;
      endcase
    end
  end

`ifndef SYNTHESIS
  initial begin
    if (PREFETCH_RESERVE >= Q_MAX) $fatal(1, "csprng_context_ctrl: PREFETCH_RESERVE must be < Q_MAX");
  end
`endif
endmodule
