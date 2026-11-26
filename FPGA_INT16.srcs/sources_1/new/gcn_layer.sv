//------------------------------------------------------------------------------
// File: gcn_layer.sv
// Description: Parameterized Graph Convolutional Layer:
//              Phase 1 (AGG): agg[i][t] = requant(sum_j adj[i][j] * in_feat[j][t])
//              Phase 2 (LIN): out[i][o] = ReLU(requant(bias[o] + sum_t agg[i][t] * W[o][t]))
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module gcn_layer
    import gan_gnn_pkg::*;
#(
    parameter int    N_NODES   = 74,
    parameter int    IN_DIM    = 32,
    parameter int    OUT_DIM   = 96,
    parameter string ADJ_FILE  = "adj_q16.mem",
    parameter string WGT_FILE  = "wg1_q16.mem",
    parameter string BIAS_FILE = "bg1_q32.mem"
)(
    input  logic                                    clk,
    input  logic                                    rst_n,
    input  logic                                    start,
    output logic                                    done,

    input  layer_scale_t                            agg_scale,
    input  layer_scale_t                            lin_scale,

    // Read interface to upstream feature buffer [N_NODES * IN_DIM]
    output logic [$clog2(N_NODES*IN_DIM)-1:0]       in_rd_addr,
    input  logic signed [DATA_W-1:0]                in_rd_data,

    // Read interface from downstream consumer [N_NODES * OUT_DIM]
    input  logic [$clog2(N_NODES*OUT_DIM)-1:0]      out_rd_addr,
    output logic signed [DATA_W-1:0]                out_rd_data
);

    localparam int ADJ_DEPTH  = N_NODES * N_NODES;
    localparam int WGT_DEPTH  = OUT_DIM * IN_DIM;
    localparam int AGG_DEPTH  = N_NODES * IN_DIM;
    localparam int OUT_DEPTH  = N_NODES * OUT_DIM;

    // On-chip Memories
    (* rom_style = "block" *) logic signed [DATA_W-1:0] adj_rom  [0:ADJ_DEPTH-1];
    (* rom_style = "block" *) logic signed [DATA_W-1:0] wgt_rom  [0:WGT_DEPTH-1];
    (* rom_style = "distributed" *) logic signed [ACC_W-1:0] bias_rom [0:OUT_DIM-1];

    (* ram_style = "block" *) logic signed [DATA_W-1:0] agg_ram  [0:AGG_DEPTH-1];
    (* ram_style = "block" *) logic signed [DATA_W-1:0] out_ram  [0:OUT_DEPTH-1];

    initial begin
        $readmemh(ADJ_FILE,  adj_rom);
        $readmemh(WGT_FILE,  wgt_rom);
        $readmemh(BIAS_FILE, bias_rom);
    end

    // Synchronous read registers for ROMs and intermediate RAM
    logic [$clog2(ADJ_DEPTH)-1:0] adj_addr;
    logic signed [DATA_W-1:0]     adj_rdata;

    logic [$clog2(WGT_DEPTH)-1:0] wgt_addr;
    logic signed [DATA_W-1:0]     wgt_rdata;

    logic [$clog2(AGG_DEPTH)-1:0] agg_rd_addr;
    logic signed [DATA_W-1:0]     agg_rdata;

    always_ff @(posedge clk) begin
        adj_rdata   <= adj_rom[adj_addr];
        wgt_rdata   <= wgt_rom[wgt_addr];
        agg_rdata   <= agg_ram[agg_rd_addr];
        out_rd_data <= out_ram[out_rd_addr];
    end

    // FSM states
    typedef enum logic [2:0] {
        ST_IDLE      = 3'd0,
        ST_AGG_MAC   = 3'd1,
        ST_AGG_WRITE = 3'd2,
        ST_LIN_MAC   = 3'd3,
        ST_LIN_WRITE = 3'd4,
        ST_DONE      = 3'd5
    } state_t;

    state_t state;

    // Loop indices
    int unsigned idx_i; // Node index: 0 .. N_NODES-1
    int unsigned idx_t; // Input feature index: 0 .. IN_DIM-1
    int unsigned idx_o; // Output feature index: 0 .. OUT_DIM-1
    int unsigned idx_k; // Inner reduction index (includes +1 cycle BRAM read latency)

    logic signed [ACC_W-1:0] acc;
    logic signed [ACC_W-1:0] acc_with_bias;
    logic signed [DATA_W-1:0] req_val;
    logic signed [DATA_W-1:0] relu_val;

    // Address generation for pipelined BRAM reads
    always_comb begin
        in_rd_addr  = '0;
        adj_addr    = '0;
        wgt_addr    = '0;
        agg_rd_addr = '0;

        if (state == ST_AGG_MAC && idx_k < N_NODES) begin
            adj_addr   = ($clog2(ADJ_DEPTH))'(idx_i * N_NODES + idx_k);
            in_rd_addr = ($clog2(AGG_DEPTH))'(idx_k * IN_DIM + idx_t);
        end else if (state == ST_LIN_MAC && idx_k < IN_DIM) begin
            agg_rd_addr = ($clog2(AGG_DEPTH))'(idx_i * IN_DIM + idx_k);
            wgt_addr    = ($clog2(WGT_DEPTH))'(idx_o * IN_DIM + idx_k);
        end
    end

    // Combinational requantization & ReLU for writeback states
    always_comb begin
        acc_with_bias = acc + bias_rom[idx_o];
        if (state == ST_AGG_WRITE) begin
            req_val  = requantize_int16(acc, agg_scale);
            relu_val = req_val;
        end else begin
            req_val  = requantize_int16(acc_with_bias, lin_scale);
            relu_val = (req_val < 16'sd0) ? 16'sd0 : req_val;
        end
    end

    // Sequential Control & Datapath FSM
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            done  <= 1'b0;
            idx_i <= 0;
            idx_t <= 0;
            idx_o <= 0;
            idx_k <= 0;
            acc   <= '0;
        end else begin
            done <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        idx_i <= 0;
                        idx_t <= 0;
                        idx_k <= 0;
                        acc   <= '0;
                        state <= ST_AGG_MAC;
                    end
                end

                // Phase 1: Graph Aggregation (agg = adj @ in_feat)
                ST_AGG_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(adj_rdata) * ACC_W'(in_rd_data));
                    end

                    if (idx_k == N_NODES) begin
                        state <= ST_AGG_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_AGG_WRITE: begin
                    agg_ram[idx_i * IN_DIM + idx_t] <= req_val;
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_t == IN_DIM - 1) begin
                        idx_t <= 0;
                        if (idx_i == N_NODES - 1) begin
                            idx_i <= 0;
                            idx_o <= 0;
                            state <= ST_LIN_MAC;
                        end else begin
                            idx_i <= idx_i + 1;
                            state <= ST_AGG_MAC;
                        end
                    end else begin
                        idx_t <= idx_t + 1;
                        state <= ST_AGG_MAC;
                    end
                end

                // Phase 2: Node-wise Linear + Bias + ReLU
                ST_LIN_MAC: begin
                    if (idx_k > 0) begin
                        acc <= acc + (ACC_W'(agg_rdata) * ACC_W'(wgt_rdata));
                    end

                    if (idx_k == IN_DIM) begin
                        state <= ST_LIN_WRITE;
                    end else begin
                        idx_k <= idx_k + 1;
                    end
                end

                ST_LIN_WRITE: begin
                    out_ram[idx_i * OUT_DIM + idx_o] <= relu_val;
                    acc   <= '0;
                    idx_k <= 0;

                    if (idx_o == OUT_DIM - 1) begin
                        idx_o <= 0;
                        if (idx_i == N_NODES - 1) begin
                            state <= ST_DONE;
                        end else begin
                            idx_i <= idx_i + 1;
                            state <= ST_LIN_MAC;
                        end
                    end else begin
                        idx_o <= idx_o + 1;
                        state <= ST_LIN_MAC;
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