`timescale 1ns / 1ps

package gan_gnn_pkg;

    // Bit-width definitions
    parameter int DATA_W  = 16; // Signed INT16 for weights, activations, adj
    parameter int ACC_W   = 32; // Signed INT32 for accumulators and biases
    parameter int SCORE_W = 32; // Signed Q16.16 for anomaly score and threshold

    // Network dimensions (Fixed Graph CIC-IoMT 74 features, 32 timesteps)
    parameter int SEQ_LEN      = 32;
    parameter int NUM_FEATURES = 74;
    parameter int INPUT_SIZE   = SEQ_LEN * NUM_FEATURES; // 2368

    parameter int N_NODES      = 74;
    parameter int GCN1_IN_DIM  = 32;
    parameter int GCN1_OUT_DIM = 96;
    parameter int GCN2_IN_DIM  = 96;
    parameter int GCN2_OUT_DIM = 96;
    parameter int LATENT_DIM   = 32;

    parameter int DEC_H1_DIM   = 192;
    parameter int DEC_OUT_DIM  = 2368;

    parameter int DISC_H1_DIM  = 96;
    parameter int DISC_H2_DIM  = 48;
    parameter int DISC_OUT_DIM = 1;

    // Per-layer requantization descriptor: out = ((acc + bias) * m0 + round) >>> shift
    typedef struct packed {
        logic [15:0] m0;
        logic [5:0]  shift;
    } layer_scale_t;

`ifdef USE_EXPORTED_PARAMS
    `include "gan_gnn_params.svh"
`else
    // Default fallback Q4.12 scaling factors (overwritten by gan_gnn_params.svh)
    parameter layer_scale_t SCALE_GCN1_AGG = '{m0: 16'd1,     shift: 6'd15};
    parameter layer_scale_t SCALE_GCN1_LIN = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_GCN2_AGG = '{m0: 16'd1,     shift: 6'd15};
    parameter layer_scale_t SCALE_GCN2_LIN = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_POOL     = '{m0: 16'd28339, shift: 6'd21}; // ~1/74
    parameter layer_scale_t SCALE_LATENT   = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_DEC1     = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_DEC2     = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_DISC1    = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_DISC2    = '{m0: 16'd1,     shift: 6'd12};
    parameter layer_scale_t SCALE_DISC3    = '{m0: 16'd1,     shift: 6'd12};

    // Anomaly score calibration defaults (Q16.16 output format)
    parameter logic signed [48:0] MEDIAN_REC_RAW          = 49'sd0;
    parameter logic        [31:0] W_INV_SCALE_REC_M       = 32'd1;
    parameter logic        [5:0]  W_INV_SCALE_REC_SHIFT   = 6'd16;

    parameter logic signed [40:0] MEDIAN_CDIST_RAW        = 41'sd0;
    parameter logic        [31:0] W_INV_SCALE_CDIST_M     = 32'd1;
    parameter logic        [5:0]  W_INV_SCALE_CDIST_SHIFT = 6'd16;

    parameter logic signed [16:0] MEDIAN_DISC_RAW         = 17'sd0;
    parameter logic        [31:0] W_INV_SCALE_DISC_M      = 32'd1;
    parameter logic        [5:0]  W_INV_SCALE_DISC_SHIFT  = 6'd16;

    // Threshold Q0.990 = 2.232819 (146330 in Q16.16)
    parameter logic signed [SCORE_W-1:0] DEFAULT_THRESHOLD_Q16_16 = 32'sd146330;
`endif

    //--------------------------------------------------------------------------
    // Bit-exact INT32 -> INT16 requantization with round-half-up and saturation
    //--------------------------------------------------------------------------
    function automatic logic signed [DATA_W-1:0] requantize_int16(
        input logic signed [ACC_W-1:0] acc,
        input layer_scale_t            sc
    );
        logic signed [48:0] mult_res;
        logic signed [48:0] round_const;
        logic signed [48:0] shifted;
        begin
            mult_res    = acc * $signed({1'b0, sc.m0});
            round_const = (sc.shift > 6'd0) ? (49'sd1 <<< (sc.shift - 6'd1)) : 49'sd0;
            shifted     = (mult_res + round_const) >>> sc.shift;

            if (shifted > 49'sd32767)
                requantize_int16 = 16'sd32767;
            else if (shifted < -49'sd32768)
                requantize_int16 = -16'sd32768;
            else
                requantize_int16 = shifted[15:0];
        end
    endfunction

    //--------------------------------------------------------------------------
    // Bit-exact LeakyReLU (alpha = 0.2 ~= 6554 / 32768)
    //--------------------------------------------------------------------------
    function automatic logic signed [DATA_W-1:0] leaky_relu_int16(
        input logic signed [DATA_W-1:0] x
    );
        logic signed [31:0] prod;
        begin
            if (x < 16'sd0) begin
                prod = ($signed(32'(x)) * 32'sd6554 + 32'sd16384) >>> 15;
                leaky_relu_int16 = prod[15:0];
            end else begin
                leaky_relu_int16 = x;
            end
        end
    endfunction

endpackage