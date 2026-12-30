// CTR_DRBG with AES-128 and no derivation function (SP 800-90A Rev. 1, 10.2.1) around one iterative AES core.
//   cmd_op           0 INSTANTIATE and 1 RESEED take the entropy es_data, 2 GENERATE returns cmd_nblocks blocks
//   addl_*           personalization string or additional input, given together with the command; addl_valid = 0: none
//   cmd_error        the command was dropped: not instantiated, reseed required, more than 4096 blocks, or cmd_op = 3
//   reseed_required  reseed_counter > 2^RESEED_INTERVAL_LOG2
// An AES block takes 12 cycles.
module ctr_drbg_central #(
  parameter int SBOX_IMPL           = 1,
  parameter int RESEED_INTERVAL_LOG2 = 32
)(
  input  logic         clk,
  input  logic         rst,
  // command
  input  logic         cmd_valid,
  output logic         cmd_ready,
  input  logic [1:0]   cmd_op,
  input  logic [15:0]  cmd_nblocks,
  // entropy
  input  logic [255:0] es_data,
  input  logic         es_valid,
  output logic         es_ready,
  // personalization string or additional input
  input  logic [255:0] addl_data,
  input  logic         addl_valid,
  // output
  output logic         out_valid,
  input  logic         out_ready,
  output logic [127:0] out_block,
  output logic         out_last,
  // status
  output logic         instantiated,
  output logic         busy,
  output logic         reseed_required,
  output logic [47:0]  reseed_counter,
  output logic         cmd_error
);
  localparam logic [1:0] OP_INST = 2'd0, OP_RESEED = 2'd1, OP_GEN = 2'd2;
  localparam int MAX_BLOCKS_PER_REQUEST = 4096;

  initial begin
    if (RESEED_INTERVAL_LOG2 < 0 || RESEED_INTERVAL_LOG2 > 47)
      $fatal(1, "ctr_drbg_central: RESEED_INTERVAL_LOG2 must be in 0..47");
  end

  typedef enum logic [3:0] {
    S_IDLE, S_ES, S_UPD1, S_UPD1_W, S_UPD2, S_UPD2_W, S_SEED_FIN,
    S_GEN, S_GEN_W, S_GEN_OUT, S_GEN_FIN
  } st_t;

  st_t          st_q, upd_next_q;
  logic [127:0] k_q, v_q, temp_hi_q;
  logic [255:0] pd_q, addl_q;
  logic         inst_q;
  logic [47:0]  rc_q;
  logic [1:0]   op_q;
  logic [15:0]  nblk_q, nout_q;
  logic         out_valid_q, out_last_q, error_q;
  logic [127:0] out_block_q;

  // AES core
  logic         aes_start, aes_busy, aes_done;
  logic [127:0] aes_dout, v_inc;

  assign v_inc = v_q + 128'd1;

  aes128_iter #(.SBOX_IMPL(SBOX_IMPL)) u_aes (
    .clk(clk), .rst(rst), .start(aes_start), .key(k_q), .din(v_inc),
    .busy(aes_busy), .done(aes_done), .dout(aes_dout));

  assign aes_start = ~aes_busy & ((st_q == S_UPD1) || (st_q == S_UPD2) ||
                                  ((st_q == S_GEN) && (nout_q != nblk_q)));

  // status
  assign cmd_ready       = (st_q == S_IDLE);
  assign es_ready        = (st_q == S_ES);
  assign busy            = (st_q != S_IDLE);
  assign instantiated    = inst_q;
  assign reseed_counter  = rc_q;
  assign reseed_required = inst_q & ({1'b0, rc_q} > (49'd1 << RESEED_INTERVAL_LOG2));
  assign out_valid       = out_valid_q;
  assign out_block       = out_block_q;
  assign out_last        = out_last_q;
  assign cmd_error       = error_q;

  always_ff @(posedge clk) begin
    if (rst) begin
      st_q <= S_IDLE; upd_next_q <= S_IDLE;
      k_q <= '0; v_q <= '0; temp_hi_q <= '0; pd_q <= '0; addl_q <= '0;
      inst_q <= 1'b0; rc_q <= '0; op_q <= '0; nblk_q <= '0; nout_q <= '0;
      out_valid_q <= 1'b0; out_last_q <= 1'b0; out_block_q <= '0; error_q <= 1'b0;
    end else begin
      error_q <= 1'b0;
      unique case (st_q)
        S_IDLE: begin
          if (cmd_valid) begin
            op_q     <= cmd_op;
            nblk_q   <= cmd_nblocks;
            nout_q   <= '0;
            addl_q   <= addl_valid ? addl_data : 256'd0;
            unique case (cmd_op)
              OP_INST: st_q <= S_ES;
              OP_RESEED: begin
                if (inst_q) st_q <= S_ES;
                else error_q <= 1'b1;
              end
              OP_GEN: begin
                if (inst_q && !reseed_required &&
                    (cmd_nblocks <= MAX_BLOCKS_PER_REQUEST)) begin
                  if (addl_valid) begin
                    pd_q       <= addl_data;
                    upd_next_q <= S_GEN;
                    st_q       <= S_UPD1;
                  end else begin
                    st_q <= S_GEN;
                  end
                end else begin
                  error_q <= 1'b1;
                end
              end
              default: error_q <= 1'b1;
            endcase
          end
        end
        S_ES: begin
          if (es_valid) begin
            pd_q <= es_data ^ addl_q;
            if (op_q == OP_INST) begin
              k_q <= '0;
              v_q <= '0;
            end
            upd_next_q <= S_SEED_FIN;
            st_q       <= S_UPD1;
          end
        end
        // update with pd_q: two AES blocks
        S_UPD1: begin
          v_q  <= v_inc;
          st_q <= S_UPD1_W;
        end
        S_UPD1_W: begin
          if (aes_done) begin
            temp_hi_q <= aes_dout;
            st_q      <= S_UPD2;
          end
        end
        S_UPD2: begin
          v_q  <= v_inc;
          st_q <= S_UPD2_W;
        end
        S_UPD2_W: begin
          if (aes_done) begin
            k_q  <= temp_hi_q ^ pd_q[255:128];
            v_q  <= aes_dout  ^ pd_q[127:0];
            st_q <= upd_next_q;
          end
        end
        S_SEED_FIN: begin
          rc_q   <= 48'd1;
          inst_q <= 1'b1;
          st_q   <= S_IDLE;
        end
        // nblk_q output blocks, then an update
        S_GEN: begin
          if (nout_q == nblk_q) begin
            pd_q       <= addl_q;           // 0 without additional input
            upd_next_q <= S_GEN_FIN;
            st_q       <= S_UPD1;
          end else begin
            v_q  <= v_inc;
            st_q <= S_GEN_W;
          end
        end
        S_GEN_W: begin
          if (aes_done) begin
            out_block_q <= aes_dout;
            out_valid_q <= 1'b1;
            out_last_q  <= (nout_q + 16'd1 == nblk_q);
            st_q        <= S_GEN_OUT;
          end
        end
        S_GEN_OUT: begin
          if (out_ready) begin
            out_valid_q <= 1'b0;
            out_last_q  <= 1'b0;
            nout_q      <= nout_q + 16'd1;
            st_q        <= S_GEN;
          end
        end
        S_GEN_FIN: begin
          rc_q <= rc_q + 48'd1;
          st_q <= S_IDLE;
        end
        default: st_q <= S_IDLE;
      endcase
    end
  end
endmodule
