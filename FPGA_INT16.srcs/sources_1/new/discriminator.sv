//------------------------------------------------------------------------------
// File: discriminator.sv
// Description: Latent Discriminator MLP:
//              Z[32] -> Linear(32->96) + LeakyReLU(0.2)
//                    -> Linear(96->48) + LeakyReLU(0.2)
//                    -> Linear(48->1)  -> d_logits (Q4.12)
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module discriminator
    import gan_gnn_pkg::*;
(
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            start,
    output logic                            done,

    // Read interface to Latent Z[32]
    output logic [$clog2(LATENT_DIM)-1:0]   z_rd_addr,
    input  logic signed [DATA_W-1:0]        z_rd_data,

    // Output logits (aligned to Q4.12 via SCALE_DISC3)
    output logic signed [DATA_W-1:0]        d_logits_out
);

    localparam int WD1_DEPTH = DISC_H1_DIM * LATENT_DIM;  // 3,072
    localparam int WD2_DEPTH = DISC_H2_DIM * DISC_H1_DIM; // 4,608
    localparam int WD3_DEPTH = DISC_OUT_DIM * DISC_H2_DIM;// 48

    (* rom_style = "block" *)       logic signed [DATA_W-1:0] wd1_rom [0:WD1_DEPTH-1];
    (* rom_style = "distributed" *) logic signed [ACC_W-1:0]  bd1_rom [0:DISC_H1_DIM-1];

    (* rom_style = "block" *)       logic signed [DATA_W-1:0] wd2_rom [0:WD2_DEPTH-1];
    (* rom_style = "distributed" *) logic signed [ACC_W-1:0]  bd2_rom [0:DISC_H2_DIM-1];

    (* rom_style = "distributed" *) logic signed [DATA_W-1:0] wd3_rom [0:WD3_DEPTH-1];
    (* rom_style = "distributed" *) logic signed [ACC_W-1:0]  bd3_rom [0:DISC_OUT_DIM-1];

    (* ram_style = "distributed" *) logic signed [DATA_W-1:0] dh1_ram [0:DISC_H1_DIM-1];
    (* ram_style = "distributed" *) logic signed [DATA_W-1:0] dh2_ram [0:DISC_H2_DIM-1];

    initial begin
        $readmemh("wd1_q16.mem", wd1_rom);
        $readmemh("bd1_q32.mem", bd1_rom);
        $readmemh("wd2_q16.mem", wd2_rom);
        $readmemh("bd2_q32.mem", bd2_rom);
        $readmemh("wd3_q16.mem", wd3_rom);
        $readmemh("bd3_q32.mem", bd3_rom);
    end

    logic [$clog2(WD1_DEPTH)-1:0] wd1_addr;
    logic signed [DATA_W-1:0]     wd1_rdata;

    logic [$clog2(WD2_DEPTH)-1:0] wd2_addr;
    logic signed [DATA_W-1:0]     wd2_rdata;

    always_ff @(posedge clk) begin
        wd1_rdata <= wd1_rom[wd1_addr];
        wd2_rdata <= wd2_rom[wd2_addr];
    end

    typedef enum logic [2:0] {
        ST_IDLE     = 3'd0,
        ST_L1_MAC   = 3'd1,
        ST_L1_WRITE = 3'd2,
        ST_L2_MAC   = 3'd3,
        ST_L2_WRITE = 3'd4,
        ST_L3_MAC   = 3'd5,
        ST_L3_WRITE = 3'd6,
        ST_DONE     = 3'd7
    } state_t;

    state_t state;

    int unsigned idx_o;
    int unsigned idx_k;
    logic signed [ACC_W-1:0] acc;

    always_comb begin
        z_rd_addr = '0;
        wd1_addr  = '0;
        wd2_addr  = '0;

        if (state == ST_L1_MAC && idx_k < LATENT_DIM) begin
            z_rd_addr = ($clog2(LATENT_DIM))'(idx_k);
            wd1_addr  = ($clog2(WD1_DEPTH))'(idx_o * LATENT_DIM + idx_k);
        end else if (state == ST_L2_MAC && idx_k < DISC_H1_DIM) begin
            wd2_addr  = ($clog2(WD2_DEPTH))'(idx_o * DISC_H1_DIM + idx_k);
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            done         <= 1'b0;
            d_logits_out <= '0;
            idx_o        <= 0;
            idx_k        <= 0;
            acc          <= '0;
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

                // Layer 1: Linear(32 -> 96) + LeakyReLU(0.2)
                ST_L1_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(z_rd_data) * ACC_W'(wd1_rdata));
                    end

                    if (idx_k == LATENT_DIM) begin
                        state <= ST_L1_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_L1_WRITE: begin
                    dh1_ram[idx_o] <= leaky_relu_int16(requantize_int16(acc + bd1_rom[idx_o], SCALE_DISC1));
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_o == DISC_H1_DIM - 1) begin
                        idx_o <= 0;
                        state <= ST_L2_MAC;
                    end else begin
                        idx_o <= idx_o + 1;
                        state <= ST_L1_MAC;
                    end
                end

                // Layer 2: Linear(96 -> 48) + LeakyReLU(0.2)
                ST_L2_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(dh1_ram[idx_k - 1]) * ACC_W'(wd2_rdata));
                    end

                    if (idx_k == DISC_H1_DIM) begin
                        state <= ST_L2_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_L2_WRITE: begin
                    dh2_ram[idx_o] <= leaky_relu_int16(requantize_int16(acc + bd2_rom[idx_o], SCALE_DISC2));
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_o == DISC_H2_DIM - 1) begin
                        idx_o <= 0;
                        state <= ST_L3_MAC;
                    end else begin
                        idx_o <= idx_o + 1;
                        state <= ST_L2_MAC;
                    end
                end

                // Layer 3: Linear(48 -> 1)
                ST_L3_MAC: begin
                    if (idx_k < DISC_H2_DIM) begin
                        acc   <= acc + (ACC_W'(dh2_ram[idx_k]) * ACC_W'(wd3_rom[idx_k]));
                        idx_k <= idx_k + 1;
                    end else begin
                        state <= ST_L3_WRITE;
                    end
                end

                ST_L3_WRITE: begin
                    d_logits_out <= requantize_int16(acc + bd3_rom[0], SCALE_DISC3);
                    state        <= ST_DONE;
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