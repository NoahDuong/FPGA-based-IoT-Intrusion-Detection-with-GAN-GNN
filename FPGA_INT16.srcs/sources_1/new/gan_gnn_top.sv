//------------------------------------------------------------------------------
// File: gan_gnn_top.sv
// Description: Top-level RTL Accelerator for Quantized INT16 GAN-GNN Inference.
//              Orchestrates: Input X[32x74] -> GraphEncoder -> Decoder
//              -> Discriminator -> AnomalyScore -> is_attack.
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module gan_gnn_top
    import gan_gnn_pkg::*;
(
    input  logic                                        clk,
    input  logic                                        rst_n,
    input  logic                                        start,
    output logic                                        busy,
    output logic                                        done,

    input  logic signed [SCORE_W-1:0]                   threshold_cfg,

    // Input X[32x74] write port
    input  logic                                        x_we,
    input  logic [$clog2(INPUT_SIZE)-1:0]               x_waddr,
    input  logic signed [DATA_W-1:0]                    x_wdata,

    // Inference outputs
    output logic signed [SCORE_W-1:0]                   final_score,
    output logic                                        is_attack,

    // Debug inspection ports for Testbench verification
    input  logic [$clog2(N_NODES*GCN1_OUT_DIM)-1:0]     dbg_h1_addr,
    output logic signed [DATA_W-1:0]                    dbg_h1_data,
    input  logic [$clog2(N_NODES*GCN2_OUT_DIM)-1:0]     dbg_h2_addr,
    output logic signed [DATA_W-1:0]                    dbg_h2_data,
    input  logic [$clog2(LATENT_DIM)-1:0]               dbg_z_addr,
    output logic signed [DATA_W-1:0]                    dbg_z_data,
    input  logic [$clog2(DEC_OUT_DIM)-1:0]              dbg_recon_addr,
    output logic signed [DATA_W-1:0]                    dbg_recon_data,
    output logic signed [DATA_W-1:0]                    dbg_d_logits,
    output logic [47:0]                                 dbg_rec_sum_sq,
    output logic [39:0]                                 dbg_cdist_sum_sq,
    output logic [15:0]                                 dbg_d_score_q16
);

    // Input X[32x74] BRAM
    (* ram_style = "block" *) logic signed [DATA_W-1:0] x_ram [0:INPUT_SIZE-1];

    logic [$clog2(INPUT_SIZE)-1:0] x_rd_addr;
    logic signed [DATA_W-1:0]      x_rd_data;

    always_ff @(posedge clk) begin
        if (x_we) begin
            x_ram[x_waddr] <= x_wdata;
        end
        x_rd_data <= x_ram[x_rd_addr];
    end

    // Top-level FSM states
    typedef enum logic [2:0] {
        TOP_IDLE  = 3'd0,
        TOP_ENC   = 3'd1,
        TOP_DEC   = 3'd2,
        TOP_DISC  = 3'd3,
        TOP_SCORE = 3'd4,
        TOP_DONE  = 3'd5
    } top_state_t;

    top_state_t state;

    // Sub-module handshakes & address buses
    logic enc_start, enc_done;
    logic dec_start, dec_done;
    logic disc_start, disc_done;
    logic score_start, score_done;

    logic [$clog2(INPUT_SIZE)-1:0]  enc_x_rd_addr;
    logic [$clog2(INPUT_SIZE)-1:0]  score_x_rd_addr;

    logic [$clog2(LATENT_DIM)-1:0]  z_rd_addr;
    logic signed [DATA_W-1:0]       z_rd_data;
    logic [$clog2(LATENT_DIM)-1:0]  dec_z_rd_addr;
    logic [$clog2(LATENT_DIM)-1:0]  disc_z_rd_addr;
    logic [$clog2(LATENT_DIM)-1:0]  score_z_rd_addr;

    logic [$clog2(DEC_OUT_DIM)-1:0] recon_rd_addr;
    logic signed [DATA_W-1:0]       recon_rd_data;
    logic [$clog2(DEC_OUT_DIM)-1:0] score_recon_rd_addr;

    logic signed [DATA_W-1:0]       d_logits;

    // Address multiplexers based on active FSM stage
    always_comb begin
        x_rd_addr     = (state == TOP_SCORE) ? score_x_rd_addr     : enc_x_rd_addr;
        recon_rd_addr = (state == TOP_SCORE) ? score_recon_rd_addr : dbg_recon_addr;

        case (state)
            TOP_DEC:   z_rd_addr = dec_z_rd_addr;
            TOP_DISC:  z_rd_addr = disc_z_rd_addr;
            TOP_SCORE: z_rd_addr = score_z_rd_addr;
            default:   z_rd_addr = dbg_z_addr;
        endcase
    end

    assign dbg_z_data     = z_rd_data;
    assign dbg_recon_data = recon_rd_data;
    assign dbg_d_logits   = d_logits;
    assign busy           = (state != TOP_IDLE);

    // 1. Graph Encoder Instance
    graph_encoder u_graph_encoder (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (enc_start),
        .done       (enc_done),
        .x_rd_addr  (enc_x_rd_addr),
        .x_rd_data  (x_rd_data),
        .z_rd_addr  (z_rd_addr),
        .z_rd_data  (z_rd_data),
        .dbg_h1_addr(dbg_h1_addr),
        .dbg_h1_data(dbg_h1_data),
        .dbg_h2_addr(dbg_h2_addr),
        .dbg_h2_data(dbg_h2_data)
    );

    // 2. Sequence Decoder Instance
    decoder u_decoder (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (dec_start),
        .done         (dec_done),
        .z_rd_addr    (dec_z_rd_addr),
        .z_rd_data    (z_rd_data),
        .recon_rd_addr(recon_rd_addr),
        .recon_rd_data(recon_rd_data)
    );

    // 3. Latent Discriminator Instance
    discriminator u_discriminator (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (disc_start),
        .done        (disc_done),
        .z_rd_addr   (disc_z_rd_addr),
        .z_rd_data   (z_rd_data),
        .d_logits_out(d_logits)
    );

    // 4. Anomaly Score & Decision Instance
    anomaly_score u_anomaly_score (
        .clk             (clk),
        .rst_n           (rst_n),
        .start           (score_start),
        .done            (score_done),
        .threshold_cfg   (threshold_cfg),
        .x_rd_addr       (score_x_rd_addr),
        .x_rd_data       (x_rd_data),
        .recon_rd_addr   (score_recon_rd_addr),
        .recon_rd_data   (recon_rd_data),
        .z_rd_addr       (score_z_rd_addr),
        .z_rd_data       (z_rd_data),
        .d_logits_in     (d_logits),
        .final_score_out (final_score),
        .is_attack_out   (is_attack),
        .dbg_rec_sum_sq  (dbg_rec_sum_sq),
        .dbg_cdist_sum_sq(dbg_cdist_sum_sq),
        .dbg_d_score_q16 (dbg_d_score_q16)
    );

    // Master Sequencer FSM
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state       <= TOP_IDLE;
            done        <= 1'b0;
            enc_start   <= 1'b0;
            dec_start   <= 1'b0;
            disc_start  <= 1'b0;
            score_start <= 1'b0;
        end else begin
            done        <= 1'b0;
            enc_start   <= 1'b0;
            dec_start   <= 1'b0;
            disc_start  <= 1'b0;
            score_start <= 1'b0;

            case (state)
                TOP_IDLE: begin
                    if (start) begin
                        enc_start <= 1'b1;
                        state     <= TOP_ENC;
                    end
                end

                TOP_ENC: begin
                    if (enc_done) begin
                        dec_start <= 1'b1;
                        state     <= TOP_DEC;
                    end
                end

                TOP_DEC: begin
                    if (dec_done) begin
                        disc_start <= 1'b1;
                        state      <= TOP_DISC;
                    end
                end

                TOP_DISC: begin
                    if (disc_done) begin
                        score_start <= 1'b1;
                        state       <= TOP_SCORE;
                    end
                end

                TOP_SCORE: begin
                    if (score_done) begin
                        state <= TOP_DONE;
                    end
                end

                TOP_DONE: begin
                    done  <= 1'b1;
                    state <= TOP_IDLE;
                end

                default: state <= TOP_IDLE;
            endcase
        end
    end

endmodule