`timescale 1ns / 1ps

module graph_encoder
    import gan_gnn_pkg::*;
(
    input  logic                                        clk,
    input  logic                                        rst_n,
    input  logic                                        start,
    output logic                                        done,

    // Read interface to Input X[32x74] buffer
    output logic [$clog2(INPUT_SIZE)-1:0]               x_rd_addr,
    input  logic signed [DATA_W-1:0]                    x_rd_data,

    // Read interface for Latent Z[32]
    input  logic [$clog2(LATENT_DIM)-1:0]               z_rd_addr,
    output logic signed [DATA_W-1:0]                    z_rd_data,

    // Debug readback ports for Testbench layer-by-layer verification
    input  logic [$clog2(N_NODES*GCN1_OUT_DIM)-1:0]     dbg_h1_addr,
    output logic signed [DATA_W-1:0]                    dbg_h1_data,
    input  logic [$clog2(N_NODES*GCN2_OUT_DIM)-1:0]     dbg_h2_addr,
    output logic signed [DATA_W-1:0]                    dbg_h2_data
);

    // Latent Linear weights & biases
    (* rom_style = "block" *)       logic signed [DATA_W-1:0] wl_rom [0:LATENT_DIM*GCN2_OUT_DIM-1];
    (* rom_style = "distributed" *) logic signed [ACC_W-1:0]  bl_rom [0:LATENT_DIM-1];

    initial begin
        $readmemh("wl_q16.mem", wl_rom);
        $readmemh("bl_q32.mem", bl_rom);
    end

    // Internal buffers for Pooled embedding [96] and Latent Z [32]
    (* ram_style = "distributed" *) logic signed [DATA_W-1:0] pool_ram [0:GCN2_OUT_DIM-1];
    (* ram_style = "distributed" *) logic signed [DATA_W-1:0] z_ram    [0:LATENT_DIM-1];

    always_ff @(posedge clk) begin
        z_rd_data <= z_ram[z_rd_addr];
    end 
    // Sub-module control & interconnect signals
    logic gcn1_start, gcn1_done;
    logic gcn2_start, gcn2_done;

    logic [$clog2(N_NODES*GCN1_IN_DIM)-1:0]  gcn1_in_addr;
    logic [$clog2(N_NODES*GCN1_OUT_DIM)-1:0] gcn1_out_addr;
    logic signed [DATA_W-1:0]                gcn1_out_data;

    logic [$clog2(N_NODES*GCN2_IN_DIM)-1:0]  gcn2_in_addr;
    logic [$clog2(N_NODES*GCN2_OUT_DIM)-1:0] gcn2_out_addr;
    logic signed [DATA_W-1:0]                gcn2_out_data;

    // Zero-overhead matrix transpose: gcn1_in_addr = node_j * 32 + time_t -> x_addr = time_t * 74 + node_j
    int unsigned tr_node_j;
    int unsigned tr_time_t;
    always_comb begin
        tr_node_j = int'(gcn1_in_addr) / SEQ_LEN;
        tr_time_t = int'(gcn1_in_addr) % SEQ_LEN;
        x_rd_addr = ($clog2(INPUT_SIZE))'(tr_time_t * NUM_FEATURES + tr_node_j);
    end

    // GCN1 Instance
    gcn_layer #(
        .N_NODES  (N_NODES),
        .IN_DIM   (GCN1_IN_DIM),
        .OUT_DIM  (GCN1_OUT_DIM),
        .ADJ_FILE ("adj_q16.mem"),
        .WGT_FILE ("wg1_q16.mem"),
        .BIAS_FILE("bg1_q32.mem")
    ) u_gcn1 (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (gcn1_start),
        .done       (gcn1_done),
        .agg_scale  (SCALE_GCN1_AGG),
        .lin_scale  (SCALE_GCN1_LIN),
        .in_rd_addr (gcn1_in_addr),
        .in_rd_data (x_rd_data),
        .out_rd_addr(gcn1_out_addr),
        .out_rd_data(gcn1_out_data)
    );

    // GCN2 Instance
    gcn_layer #(
        .N_NODES  (N_NODES),
        .IN_DIM   (GCN2_IN_DIM),
        .OUT_DIM  (GCN2_OUT_DIM),
        .ADJ_FILE ("adj_q16.mem"),
        .WGT_FILE ("wg2_q16.mem"),
        .BIAS_FILE("bg2_q32.mem")
    ) u_gcn2 (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (gcn2_start),
        .done       (gcn2_done),
        .agg_scale  (SCALE_GCN2_AGG),
        .lin_scale  (SCALE_GCN2_LIN),
        .in_rd_addr (gcn2_in_addr),
        .in_rd_data (gcn1_out_data),
        .out_rd_addr(gcn2_out_addr),
        .out_rd_data(gcn2_out_data)
    );

    assign dbg_h1_data = gcn1_out_data;
    assign dbg_h2_data = gcn2_out_data;

    // Encoder FSM
    typedef enum logic [2:0] {
        ST_IDLE       = 3'd0,
        ST_RUN_GCN1   = 3'd1,
        ST_RUN_GCN2   = 3'd2,
        ST_POOL_MAC   = 3'd3,
        ST_POOL_WRITE = 3'd4,
        ST_LAT_MAC    = 3'd5,
        ST_LAT_WRITE  = 3'd6,
        ST_DONE       = 3'd7
    } state_t;

    state_t state;

    int unsigned idx_o; // Feature channel 0..95
    int unsigned idx_k; // Reduction index
    int unsigned idx_z; // Latent index 0..31

    logic signed [ACC_W-1:0]  acc;
    logic [$clog2(LATENT_DIM*GCN2_OUT_DIM)-1:0] wl_addr;
    logic signed [DATA_W-1:0] wl_rdata;

    always_ff @(posedge clk) begin
        wl_rdata <= wl_rom[wl_addr];
    end

    // Read address muxing for H1, H2, and Wl
    always_comb begin
        gcn1_out_addr = (state == ST_RUN_GCN2) ? gcn2_in_addr : dbg_h1_addr;

        if (state == ST_POOL_MAC && idx_k < N_NODES)
            gcn2_out_addr = ($clog2(N_NODES*GCN2_OUT_DIM))'(idx_k * GCN2_OUT_DIM + idx_o);
        else
            gcn2_out_addr = dbg_h2_addr;

        if (state == ST_LAT_MAC && idx_k < GCN2_OUT_DIM)
            wl_addr = ($clog2(LATENT_DIM*GCN2_OUT_DIM))'(idx_z * GCN2_OUT_DIM + idx_k);
        else
            wl_addr = '0;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state      <= ST_IDLE;
            done       <= 1'b0;
            gcn1_start <= 1'b0;
            gcn2_start <= 1'b0;
            idx_o      <= 0;
            idx_k      <= 0;
            idx_z      <= 0;
            acc        <= '0;
        end else begin
            done       <= 1'b0;
            gcn1_start <= 1'b0;
            gcn2_start <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        gcn1_start <= 1'b1;
                        state      <= ST_RUN_GCN1;
                    end
                end

                ST_RUN_GCN1: begin
                    if (gcn1_done) begin
                        gcn2_start <= 1'b1;
                        state      <= ST_RUN_GCN2;
                    end
                end

                ST_RUN_GCN2: begin
                    if (gcn2_done) begin
                        idx_o <= 0;
                        idx_k <= 0;
                        acc   <= '0;
                        state <= ST_POOL_MAC;
                    end
                end

                // Mean Pooling over 74 nodes
                ST_POOL_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + ACC_W'(gcn2_out_data);
                    end

                    if (idx_k == N_NODES) begin
                        state <= ST_POOL_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_POOL_WRITE: begin
                    pool_ram[idx_o] <= requantize_int16(acc, SCALE_POOL);
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_o == GCN2_OUT_DIM - 1) begin
                        idx_z <= 0;
                        state <= ST_LAT_MAC;
                    end else begin
                        idx_o <= idx_o + 1;
                        state <= ST_POOL_MAC;
                    end
                end

                // Latent Linear Projection (96 -> 32, Linear activation)
                ST_LAT_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(pool_ram[idx_k - 1]) * ACC_W'(wl_rdata));
                    end

                    if (idx_k == GCN2_OUT_DIM) begin
                        state <= ST_LAT_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_LAT_WRITE: begin
                    z_ram[idx_z] <= requantize_int16(acc + bl_rom[idx_z], SCALE_LATENT);
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_z == LATENT_DIM - 1) begin
                        state <= ST_DONE;
                    end else begin
                        idx_z <= idx_z + 1;
                        state <= ST_LAT_MAC;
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