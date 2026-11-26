`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/14/2026 02:29:44 PM
// Design Name: 
// Module Name: tb_gan_gnn_top
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module tb_gan_gnn_top;

    import gan_gnn_pkg::*;

    localparam real CLK_PERIOD = 10.0; // 100 MHz

    logic                                    clk;
    logic                                    rst_n;
    logic                                    start;
    logic                                    busy;
    logic                                    done;
    logic signed [SCORE_W-1:0]               threshold_cfg;

    logic                                    x_we;
    logic [$clog2(INPUT_SIZE)-1:0]           x_waddr;
    logic signed [DATA_W-1:0]                x_wdata;

    logic signed [SCORE_W-1:0]               final_score;
    logic                                    is_attack;

    logic [$clog2(N_NODES*GCN1_OUT_DIM)-1:0] dbg_h1_addr;
    logic signed [DATA_W-1:0]                dbg_h1_data;
    logic [$clog2(N_NODES*GCN2_OUT_DIM)-1:0] dbg_h2_addr;
    logic signed [DATA_W-1:0]                dbg_h2_data;
    logic [$clog2(LATENT_DIM)-1:0]           dbg_z_addr;
    logic signed [DATA_W-1:0]                dbg_z_data;
    logic [$clog2(DEC_OUT_DIM)-1:0]          dbg_recon_addr;
    logic signed [DATA_W-1:0]                dbg_recon_data;
    logic signed [DATA_W-1:0]                dbg_d_logits;
    logic [47:0]                             dbg_rec_sum_sq;
    logic [39:0]                             dbg_cdist_sum_sq;
    logic [15:0]                             dbg_d_score_q16;

    // Clock generation
    initial clk = 1'b0;
    always #(CLK_PERIOD / 2.0) clk = ~clk;

    // DUT instantiation
    gan_gnn_top dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .start           (start),
        .busy            (busy),
        .done            (done),
        .threshold_cfg   (threshold_cfg),
        .x_we            (x_we),
        .x_waddr         (x_waddr),
        .x_wdata         (x_wdata),
        .final_score     (final_score),
        .is_attack       (is_attack),
        .dbg_h1_addr     (dbg_h1_addr),
        .dbg_h1_data     (dbg_h1_data),
        .dbg_h2_addr     (dbg_h2_addr),
        .dbg_h2_data     (dbg_h2_data),
        .dbg_z_addr      (dbg_z_addr),
        .dbg_z_data      (dbg_z_data),
        .dbg_recon_addr  (dbg_recon_addr),
        .dbg_recon_data  (dbg_recon_data),
        .dbg_d_logits    (dbg_d_logits),
        .dbg_rec_sum_sq  (dbg_rec_sum_sq),
        .dbg_cdist_sum_sq(dbg_cdist_sum_sq),
        .dbg_d_score_q16 (dbg_d_score_q16)
    );

    // SystemVerilog Assertions (SVA)
    property p_no_unknown_on_done;
        @(posedge clk) disable iff (!rst_n)
        done |-> (!$isunknown(final_score) && !$isunknown(is_attack));
    endproperty
    assert property (p_no_unknown_on_done)
        else $fatal(1, "[SVA ERROR] X/Z detected on outputs when done=1!");

    property p_busy_when_active;
        @(posedge clk) disable iff (!rst_n)
        start |=> busy;
    endproperty
    assert property (p_busy_when_active)
        else $error("[SVA ERROR] busy did not assert after start!");

    // Golden reference buffers
    logic signed [DATA_W-1:0] gold_x     [0:INPUT_SIZE-1];
    logic signed [DATA_W-1:0] gold_h1    [0:N_NODES*GCN1_OUT_DIM-1];
    logic signed [DATA_W-1:0] gold_h2    [0:N_NODES*GCN2_OUT_DIM-1];
    logic signed [DATA_W-1:0] gold_z     [0:LATENT_DIM-1];
    logic signed [DATA_W-1:0] gold_recon [0:DEC_OUT_DIM-1];
    logic        [31:0]       gold_meta  [0:2]; // [0]: d_logits, [1]: final_score, [2]: is_attack

    // Task to run and verify one complete inference sample
    task automatic run_and_verify_sample(
        input string tag,
        input string x_file,
        input string h1_file,
        input string h2_file,
        input string z_file,
        input string rec_file,
        input string meta_file
    );
        int unsigned i;
        int unsigned err_h1, err_h2, err_z, err_rec;
        int unsigned cycle_cnt;
        logic signed [DATA_W-1:0] exp_d_logits;
        logic signed [SCORE_W-1:0] exp_score;
        logic exp_attack;
    begin
        $display("\n======================================================================");
        $display("[TEST] Running Sample: %s", tag);
        $display("======================================================================");

        $readmemh(x_file,    gold_x);
        $readmemh(h1_file,   gold_h1);
        $readmemh(h2_file,   gold_h2);
        $readmemh(z_file,    gold_z);
        $readmemh(rec_file,  gold_recon);
        $readmemh(meta_file, gold_meta);

        // 1. Load Input X[32x74] into DUT
        for (i = 0; i < INPUT_SIZE; i++) begin
            @(posedge clk);
            x_we    <= 1'b1;
            x_waddr <= ($clog2(INPUT_SIZE))'(i);
            x_wdata <= gold_x[i];
        end
        @(posedge clk);
        x_we <= 1'b0;

        // 2. Pulse start and wait for done with watchdog
        @(posedge clk);
        start <= 1'b1;
        @(posedge clk);
        start <= 1'b0;

        cycle_cnt = 0;
        while (!done) begin
            @(posedge clk);
            cycle_cnt++;
            if (cycle_cnt > 3000000) begin
                $fatal(1, "[TIMEOUT] Sample %s exceeded 3,000,000 cycles!", tag);
            end
        end
        $display("[INFO] Inference completed in %0d clock cycles (%.2f ms @ 100MHz)",
                 cycle_cnt, real'(cycle_cnt) * 0.00001);

        // 3. Layer-by-layer Bit-Exact Verification
        err_h1 = 0;
        for (i = 0; i < N_NODES * GCN1_OUT_DIM; i++) begin
            dbg_h1_addr <= ($clog2(N_NODES*GCN1_OUT_DIM))'(i);
            @(posedge clk);
            @(posedge clk); // 1-cycle BRAM read latency
            if (dbg_h1_data !== gold_h1[i]) begin
                if (err_h1 < 5)
                    $display("  [MISMATCH GCN1] idx=%0d: RTL=%0d, Golden=%0d", i, dbg_h1_data, gold_h1[i]);
                err_h1++;
            end
        end
        $display("[CHECK 1/6] GCN1 Output H1      : %s (Errors = %0d / %0d)",
                 (err_h1 == 0) ? "PASS" : "FAIL", err_h1, N_NODES * GCN1_OUT_DIM);

        err_h2 = 0;
        for (i = 0; i < N_NODES * GCN2_OUT_DIM; i++) begin
            dbg_h2_addr <= ($clog2(N_NODES*GCN2_OUT_DIM))'(i);
            @(posedge clk);
            @(posedge clk);
            if (dbg_h2_data !== gold_h2[i]) begin
                if (err_h2 < 5)
                    $display("  [MISMATCH GCN2] idx=%0d: RTL=%0d, Golden=%0d", i, dbg_h2_data, gold_h2[i]);
                err_h2++;
            end
        end
        $display("[CHECK 2/6] GCN2 Output H2      : %s (Errors = %0d / %0d)",
                 (err_h2 == 0) ? "PASS" : "FAIL", err_h2, N_NODES * GCN2_OUT_DIM);

        err_z = 0;
        for (i = 0; i < LATENT_DIM; i++) begin
            dbg_z_addr <= ($clog2(LATENT_DIM))'(i);
            @(posedge clk);
            @(posedge clk);
            if (dbg_z_data !== gold_z[i]) begin
                $display("  [MISMATCH Z] idx=%0d: RTL=%0d, Golden=%0d", i, dbg_z_data, gold_z[i]);
                err_z++;
            end
        end
        $display("[CHECK 3/6] Latent Vector Z     : %s (Errors = %0d / %0d)",
                 (err_z == 0) ? "PASS" : "FAIL", err_z, LATENT_DIM);

        err_rec = 0;
        for (i = 0; i < DEC_OUT_DIM; i++) begin
            dbg_recon_addr <= ($clog2(DEC_OUT_DIM))'(i);
            @(posedge clk);
            @(posedge clk);
            if (dbg_recon_data !== gold_recon[i]) begin
                if (err_rec < 5)
                    $display("  [MISMATCH RECON] idx=%0d: RTL=%0d, Golden=%0d", i, dbg_recon_data, gold_recon[i]);
                err_rec++;
            end
        end
        $display("[CHECK 4/6] Decoder X_recon     : %s (Errors = %0d / %0d)",
                 (err_rec == 0) ? "PASS" : "FAIL", err_rec, DEC_OUT_DIM);

        exp_d_logits = signed'(gold_meta[0][15:0]);
        exp_score    = signed'(gold_meta[1]);
        exp_attack   = gold_meta[2][0];

        $display("[CHECK 5/6] Discriminator Logit : %s (RTL=%0d, Golden=%0d)",
                 (dbg_d_logits === exp_d_logits) ? "PASS" : "FAIL", dbg_d_logits, exp_d_logits);

        $display("[CHECK 6/6] Anomaly Score & Flag: %s (RTL Score=%.6f [%0d], Golden=%.6f [%0d] | is_attack RTL=%0b, Golden=%0b)",
                 ((final_score === exp_score) && (is_attack === exp_attack)) ? "PASS" : "FAIL",
                 real'(final_score) / 65536.0, final_score,
                 real'(exp_score)   / 65536.0, exp_score,
                 is_attack, exp_attack);

        if (err_h1 != 0 || err_h2 != 0 || err_z != 0 || err_rec != 0 ||
            dbg_d_logits !== exp_d_logits || final_score !== exp_score || is_attack !== exp_attack) begin
            $fatal(1, "[FAIL] Verification failed on sample %s!", tag);
        end
    end
    endtask

    // Main test sequence
    initial begin
        rst_n          = 1'b0;
        start          = 1'b0;
        x_we           = 1'b0;
        x_waddr        = '0;
        x_wdata        = '0;
        threshold_cfg  = DEFAULT_THRESHOLD_Q16_16;
        dbg_h1_addr    = '0;
        dbg_h2_addr    = '0;
        dbg_z_addr     = '0;
        dbg_recon_addr = '0;

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        run_and_verify_sample(
            "Benign Sample",
            "test_x_s0_benign.hex",
            "golden_h1_s0_benign.hex",
            "golden_h2_s0_benign.hex",
            "golden_z_s0_benign.hex",
            "golden_rec_s0_benign.hex",
            "golden_meta_s0_benign.hex"
        );

        run_and_verify_sample(
            "Attack Sample",
            "test_x_s1_attack.hex",
            "golden_h1_s1_attack.hex",
            "golden_h2_s1_attack.hex",
            "golden_z_s1_attack.hex",
            "golden_rec_s1_attack.hex",
            "golden_meta_s1_attack.hex"
        );

        $display("\n======================================================================");
        $display("[ALL PASSED] 100%% Bit-Exact Match across all GAN-GNN layers!");
        $display("======================================================================");
        $finish;
    end

endmodule
