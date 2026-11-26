//------------------------------------------------------------------------------
// File: decoder.sv
// Description: Sequence Decoder MLP:
//              Z[32] -> Linear(32->192) + ReLU -> Linear(192->2368, Dense) -> X_recon
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module decoder
    import gan_gnn_pkg::*;
(
    input  logic                                    clk,
    input  logic                                    rst_n,
    input  logic                                    start,
    output logic                                    done,

    // Read interface to Latent Z[32]
    output logic [$clog2(LATENT_DIM)-1:0]           z_rd_addr,
    input  logic signed [DATA_W-1:0]                z_rd_data,

    // Read interface for reconstructed X_recon[2368]
    input  logic [$clog2(DEC_OUT_DIM)-1:0]          recon_rd_addr,
    output logic signed [DATA_W-1:0]                recon_rd_data
);

    localparam int WDC1_DEPTH = DEC_H1_DIM * LATENT_DIM;   // 6,144
    localparam int WDC2_DEPTH = DEC_OUT_DIM * DEC_H1_DIM;  // 454,656 (Dense)

    (* rom_style = "block" *)       logic signed [DATA_W-1:0] wdc1_rom [0:WDC1_DEPTH-1];
    (* rom_style = "distributed" *) logic signed [ACC_W-1:0]  bdc1_rom [0:DEC_H1_DIM-1];

    (* rom_style = "block" *)       logic signed [DATA_W-1:0] wdc2_rom [0:WDC2_DEPTH-1];
    (* rom_style = "block" *)       logic signed [ACC_W-1:0]  bdc2_rom [0:DEC_OUT_DIM-1];

    (* ram_style = "distributed" *) logic signed [DATA_W-1:0] h1_ram    [0:DEC_H1_DIM-1];
    (* ram_style = "block" *)       logic signed [DATA_W-1:0] recon_ram [0:DEC_OUT_DIM-1];

    initial begin
        $readmemh("wdc1_q16.mem", wdc1_rom);
        $readmemh("bdc1_q32.mem", bdc1_rom);
        $readmemh("wdc2_q16.mem", wdc2_rom);
        $readmemh("bdc2_q32.mem", bdc2_rom);
    end

    // Synchronous BRAM read registers
    logic [$clog2(WDC1_DEPTH)-1:0] wdc1_addr;
    logic signed [DATA_W-1:0]      wdc1_rdata;

    logic [$clog2(WDC2_DEPTH)-1:0] wdc2_addr;
    logic signed [DATA_W-1:0]      wdc2_rdata;

    logic [$clog2(DEC_OUT_DIM)-1:0] bdc2_addr;
    logic signed [ACC_W-1:0]        bdc2_rdata;

    always_ff @(posedge clk) begin
        wdc1_rdata    <= wdc1_rom[wdc1_addr];
        wdc2_rdata    <= wdc2_rom[wdc2_addr];
        bdc2_rdata    <= bdc2_rom[bdc2_addr];
        recon_rd_data <= recon_ram[recon_rd_addr];
    end

    typedef enum logic [2:0] {
        ST_IDLE     = 3'd0,
        ST_L1_MAC   = 3'd1,
        ST_L1_WRITE = 3'd2,
        ST_L2_MAC   = 3'd3,
        ST_L2_WRITE = 3'd4,
        ST_DONE     = 3'd5
    } state_t;

    state_t state;

    int unsigned idx_o;
    int unsigned idx_k;
    logic signed [ACC_W-1:0]  acc;
    logic signed [DATA_W-1:0] req_val;

    always_comb begin
        z_rd_addr = '0;
        wdc1_addr = '0;
        wdc2_addr = '0;
        bdc2_addr = ($clog2(DEC_OUT_DIM))'(idx_o);

        if (state == ST_L1_MAC && idx_k < LATENT_DIM) begin
            z_rd_addr = ($clog2(LATENT_DIM))'(idx_k);
            wdc1_addr = ($clog2(WDC1_DEPTH))'(idx_o * LATENT_DIM + idx_k);
        end else if (state == ST_L2_MAC && idx_k < DEC_H1_DIM) begin
            wdc2_addr = ($clog2(WDC2_DEPTH))'(idx_o * DEC_H1_DIM + idx_k);
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            done  <= 1'b0;
            idx_o <= 0;
            idx_k <= 0;
            acc   <= '0;
        end else begin
            done <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        idx_o <= 0;
                        idx_k <= 0;
                        acc   <= '0;
                        state <= ST_L1_MAC;
                    end
                end

                // Layer 1: Linear(32 -> 192) + ReLU
                ST_L1_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(z_rd_data) * ACC_W'(wdc1_rdata));
                    end

                    if (idx_k == LATENT_DIM) begin
                        state <= ST_L1_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_L1_WRITE: begin
                    req_val = requantize_int16(acc + bdc1_rom[idx_o], SCALE_DEC1);
                    h1_ram[idx_o] <= (req_val < 16'sd0) ? 16'sd0 : req_val;
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_o == DEC_H1_DIM - 1) begin
                        idx_o <= 0;
                        state <= ST_L2_MAC;
                    end else begin
                        idx_o <= idx_o + 1;
                        state <= ST_L1_MAC;
                    end
                end

                // Layer 2: Dense Linear(192 -> 2368), Linear activation
                ST_L2_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(h1_ram[idx_k - 1]) * ACC_W'(wdc2_rdata));
                    end

                    if (idx_k == DEC_H1_DIM) begin
                        state <= ST_L2_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_L2_WRITE: begin
                    recon_ram[idx_o] <= requantize_int16(acc + bdc2_rdata, SCALE_DEC2);
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_o == DEC_OUT_DIM - 1) begin
                        state <= ST_DONE;
                    end else begin
                        idx_o <= idx_o + 1;
                        state <= ST_L2_MAC;
                    end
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