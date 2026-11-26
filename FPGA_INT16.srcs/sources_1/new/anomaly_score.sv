`timescale 1ns / 1ps

module anomaly_score
    import gan_gnn_pkg::*;
(
    input  logic                                clk,
    input  logic                                rst_n,
    input  logic                                start,
    output logic                                done,

    input  logic signed [SCORE_W-1:0]           threshold_cfg,

    // Read interfaces for X, X_recon, and Z
    output logic [$clog2(INPUT_SIZE)-1:0]       x_rd_addr,
    input  logic signed [DATA_W-1:0]            x_rd_data,

    output logic [$clog2(DEC_OUT_DIM)-1:0]      recon_rd_addr,
    input  logic signed [DATA_W-1:0]            recon_rd_data,

    output logic [$clog2(LATENT_DIM)-1:0]       z_rd_addr,
    input  logic signed [DATA_W-1:0]            z_rd_data,

    input  logic signed [DATA_W-1:0]            d_logits_in,

    // Final decision outputs
    output logic signed [SCORE_W-1:0]           final_score_out,
    output logic                                is_attack_out,

    // Debug outputs for Testbench inspection
    output logic [47:0]                         dbg_rec_sum_sq,
    output logic [39:0]                         dbg_cdist_sum_sq,
    output logic [15:0]                         dbg_d_score_q16
);

    (* rom_style = "distributed" *) logic signed [DATA_W-1:0] centroid_rom [0:LATENT_DIM-1];
    (* rom_style = "distributed" *) logic        [15:0]       sigmoid_lut  [0:255];

    initial begin
        $readmemh("centroid_q16.mem", centroid_rom);
        $readmemh("sigmoid_lut.mem",  sigmoid_lut);
    end

    typedef enum logic [2:0] {
        ST_IDLE       = 3'd0,
        ST_REC_ACC    = 3'd1,
        ST_CDIST_ACC  = 3'd2,
        ST_DISC_LUT   = 3'd3,
        ST_NORM_SUM   = 3'd4,
        ST_COMPARE    = 3'd5,
        ST_DONE       = 3'd6
    } state_t;

    state_t state;

    int unsigned idx_k;
    logic [47:0] sum_rec_sq;
    logic [39:0] sum_cdist_sq;
    logic [15:0] d_score_q16;

    // Difference & square signals
    logic signed [16:0]       diff_x;
    logic        [33:0]       sq_x;

    logic signed [DATA_W-1:0] centroid_curr;
    logic signed [16:0]       diff_z;
    logic        [33:0]       sq_z;

    assign centroid_curr = (idx_k > 0 && idx_k <= LATENT_DIM) ? centroid_rom[idx_k - 1] : 16'sd0;

    assign diff_x = $signed({x_rd_data[15], x_rd_data}) - $signed({recon_rd_data[15], recon_rd_data});
    assign sq_x   = 34'($signed(diff_x) * $signed(diff_x));

    assign diff_z = $signed({z_rd_data[15], z_rd_data}) - $signed({centroid_curr[15], centroid_curr});
    assign sq_z   = 34'($signed(diff_z) * $signed(diff_z));

    // Sigmoid LUT index mapping: d_logits in [-32768, 32767] -> [0, 255]
    logic [16:0] shifted_logits;
    logic [7:0]  lut_idx;
    assign shifted_logits = 17'($signed(d_logits_in) + 17'sd32768);
    assign lut_idx        = shifted_logits[15:8];

    // Address generation
    always_comb begin
        x_rd_addr     = '0;
        recon_rd_addr = '0;
        z_rd_addr     = '0;

        if (state == ST_REC_ACC && idx_k < INPUT_SIZE) begin
            x_rd_addr     = ($clog2(INPUT_SIZE))'(idx_k);
            recon_rd_addr = ($clog2(DEC_OUT_DIM))'(idx_k);
        end else if (state == ST_CDIST_ACC && idx_k < LATENT_DIM) begin
            z_rd_addr     = ($clog2(LATENT_DIM))'(idx_k);
        end
    end

    // Robust normalization & weighted sum wires (Q16.16)
    // Explicit full-width extension prevents intermediate multiplication overflow
    logic signed [48:0] delta_rec;
    logic signed [40:0] delta_cdist;
    logic signed [16:0] delta_disc;

    logic signed [80:0] prod_rec;
    logic signed [72:0] prod_cdist;
    logic signed [48:0] prod_disc;

    logic signed [SCORE_W-1:0] term_rec_q16;
    logic signed [SCORE_W-1:0] term_cdist_q16;
    logic signed [SCORE_W-1:0] term_disc_q16;

    always_comb begin
        delta_rec   = $signed({1'b0, sum_rec_sq})   - MEDIAN_REC_RAW;
        delta_cdist = $signed({1'b0, sum_cdist_sq}) - MEDIAN_CDIST_RAW;
        delta_disc  = $signed({1'b0, d_score_q16})  - MEDIAN_DISC_RAW;

        if (delta_rec > 49'sd0) begin
            prod_rec     = ($signed({32'd0, delta_rec}) * $signed({49'd0, W_INV_SCALE_REC_M})) >>> W_INV_SCALE_REC_SHIFT;
            term_rec_q16 = prod_rec[SCORE_W-1:0];
        end else begin
            prod_rec     = '0;
            term_rec_q16 = '0;
        end

        if (delta_cdist > 41'sd0) begin
            prod_cdist     = ($signed({32'd0, delta_cdist}) * $signed({41'd0, W_INV_SCALE_CDIST_M})) >>> W_INV_SCALE_CDIST_SHIFT;
            term_cdist_q16 = prod_cdist[SCORE_W-1:0];
        end else begin
            prod_cdist     = '0;
            term_cdist_q16 = '0;
        end

        if (delta_disc > 17'sd0) begin
            prod_disc     = ($signed({32'd0, delta_disc}) * $signed({17'd0, W_INV_SCALE_DISC_M})) >>> W_INV_SCALE_DISC_SHIFT;
            term_disc_q16 = prod_disc[SCORE_W-1:0];
        end else begin
            prod_disc     = '0;
            term_disc_q16 = '0;
        end
    end

    assign dbg_rec_sum_sq   = sum_rec_sq;
    assign dbg_cdist_sum_sq = sum_cdist_sq;
    assign dbg_d_score_q16  = d_score_q16;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            done            <= 1'b0;
            idx_k           <= 0;
            sum_rec_sq      <= '0;
            sum_cdist_sq    <= '0;
            d_score_q16     <= '0;
            final_score_out <= '0;
            is_attack_out   <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        idx_k        <= 0;
                        sum_rec_sq   <= '0;
                        sum_cdist_sq <= '0;
                        state        <= ST_REC_ACC;
                    end
                end

                // Step 1: Reconstruction Squared Error sum over 2368 elements
                ST_REC_ACC: begin
                    if (idx_k > 0) begin
                        sum_rec_sq <= sum_rec_sq + 48'(sq_x);
                    end

                    if (idx_k == INPUT_SIZE) begin
                        idx_k <= 0;
                        state <= ST_CDIST_ACC;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                // Step 2: Latent Centroid Squared Distance sum over 32 elements
                ST_CDIST_ACC: begin
                    if (idx_k > 0) begin
                        sum_cdist_sq <= sum_cdist_sq + 40'(sq_z);
                    end

                    if (idx_k == LATENT_DIM) begin
                        state <= ST_DISC_LUT;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                // Step 3: Lookup 1.0 - Sigmoid(d_logits)
                ST_DISC_LUT: begin
                    d_score_q16 <= sigmoid_lut[lut_idx];
                    state       <= ST_NORM_SUM;
                end

                // Step 4: Register weighted sum in Q16.16
                ST_NORM_SUM: begin
                    final_score_out <= term_rec_q16 + term_cdist_q16 + term_disc_q16;
                    state           <= ST_COMPARE;
                end

                // Step 5: Threshold comparison
                ST_COMPARE: begin
                    is_attack_out <= (final_score_out > threshold_cfg);
                    state         <= ST_DONE;
                end

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule