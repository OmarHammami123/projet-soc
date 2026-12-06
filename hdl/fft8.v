`timescale 1ns/1ps
`default_nettype none
// =============================================================================
// fft8.v — FFT 8 points, radix-2 à décimation temporelle (DIT), virgule fixe
// Mini-Projet 5 — FPGA virtuel audio : FFT + classification
// Équipe : Omar Hammami, Elyes Fandouli
//
//  * Entrées  : 8 échantillons complexes signés Q1.15 (IW = 16 bits), en parallèle
//  * Pipeline : 3 étages papillons + 1 étage module  -> latence 4 cycles
//  * Débit    : 1 trame de 8 points par cycle d'horloge
//  * Croissance : +1 bit par étage (pas de mise à l'échelle) -> pas de débordement
//                 sorties X[k] sur IW+3 = 19 bits signés  (X = somme brute, sans 1/N)
//  * Twiddles : W8^0 = 1, W8^2 = -j (câblés, sans multiplieur)
//               W8^1, W8^3 = c(±1 - j) avec c = round(cos(pi/4)·2^15) = 23170
//               -> 4 multiplications réelles par c par trame (2 twiddles complexes) (arrondi au plus proche)
//  * Module   : |X| ≈ max(|re|,|im|) + 3/8·min(|re|,|im|)  (alpha-max + beta-min,
//               erreur max ≈ 6,8 %), sur IW+4 = 20 bits non signés
// =============================================================================
module fft8 #(
    parameter integer IW = 16
)(
    input  wire                clk,
    input  wire                rst,          // reset synchrone (bits de validité)
    input  wire                in_valid,
    input  wire [8*IW-1:0]     in_re,        // x[n] partie réelle,  n = 0..7 (LSB = x[0])
    input  wire [8*IW-1:0]     in_im,        // x[n] partie imaginaire
    output wire                out_valid,
    output wire [8*(IW+3)-1:0] out_re,       // X[k] partie réelle, k = 0..7 (ordre naturel)
    output wire [8*(IW+3)-1:0] out_im,       // X[k] partie imaginaire
    output wire [8*(IW+4)-1:0] out_mag       // |X[k]| approché
);
    localparam integer W1 = IW + 1;   // après étage 1
    localparam integer W2 = IW + 2;   // après étage 2
    localparam integer W3 = IW + 3;   // après étage 3 (sorties)
    localparam integer WM = IW + 4;   // module
    localparam integer WP = W2 + 1 + 17; // largeur produit (somme W2+1 bits × constante 17 bits)
    localparam signed [16:0] C = 17'sd23170;

    // ---------------------------------------------------------------- dépaquetage
    wire signed [IW-1:0] x_re [0:7];
    wire signed [IW-1:0] x_im [0:7];
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : g_unpack
            assign x_re[g] = in_re[g*IW +: IW];
            assign x_im[g] = in_im[g*IW +: IW];
        end
    endgenerate

    // ---------------------------------------------------------------- validité
    reg [3:0] vpipe;
    always @(posedge clk) begin
        if (rst) vpipe <= 4'b0;
        else     vpipe <= {vpipe[2:0], in_valid};
    end
    assign out_valid = vpipe[3];

    // =========================================================================
    // Étage 1 : papillons de portée 1 sur l'entrée en ordre bit-inversé
    //           (x0,x4) (x2,x6) (x1,x5) (x3,x7) — twiddle W2^0 = 1
    // =========================================================================
    reg signed [W1-1:0] s1_re [0:7];
    reg signed [W1-1:0] s1_im [0:7];
    always @(posedge clk) begin
        s1_re[0] <= W1'(x_re[0]) + W1'(x_re[4]);  s1_im[0] <= W1'(x_im[0]) + W1'(x_im[4]);
        s1_re[1] <= W1'(x_re[0]) - W1'(x_re[4]);  s1_im[1] <= W1'(x_im[0]) - W1'(x_im[4]);
        s1_re[2] <= W1'(x_re[2]) + W1'(x_re[6]);  s1_im[2] <= W1'(x_im[2]) + W1'(x_im[6]);
        s1_re[3] <= W1'(x_re[2]) - W1'(x_re[6]);  s1_im[3] <= W1'(x_im[2]) - W1'(x_im[6]);
        s1_re[4] <= W1'(x_re[1]) + W1'(x_re[5]);  s1_im[4] <= W1'(x_im[1]) + W1'(x_im[5]);
        s1_re[5] <= W1'(x_re[1]) - W1'(x_re[5]);  s1_im[5] <= W1'(x_im[1]) - W1'(x_im[5]);
        s1_re[6] <= W1'(x_re[3]) + W1'(x_re[7]);  s1_im[6] <= W1'(x_im[3]) + W1'(x_im[7]);
        s1_re[7] <= W1'(x_re[3]) - W1'(x_re[7]);  s1_im[7] <= W1'(x_im[3]) - W1'(x_im[7]);
    end

    // =========================================================================
    // Étage 2 : papillons de portée 2 — twiddles W4^0 = 1, W4^1 = -j
    //           (-j)·(a + jb) = b - ja   -> simple permutation + négation
    // =========================================================================
    reg signed [W2-1:0] s2_re [0:7];
    reg signed [W2-1:0] s2_im [0:7];
    integer b;
    always @(posedge clk) begin
        for (b = 0; b < 8; b = b + 4) begin
            s2_re[b+0] <= W2'(s1_re[b+0]) + W2'(s1_re[b+2]);
            s2_im[b+0] <= W2'(s1_im[b+0]) + W2'(s1_im[b+2]);
            s2_re[b+2] <= W2'(s1_re[b+0]) - W2'(s1_re[b+2]);
            s2_im[b+2] <= W2'(s1_im[b+0]) - W2'(s1_im[b+2]);
            s2_re[b+1] <= W2'(s1_re[b+1]) + W2'(s1_im[b+3]);
            s2_im[b+1] <= W2'(s1_im[b+1]) - W2'(s1_re[b+3]);
            s2_re[b+3] <= W2'(s1_re[b+1]) - W2'(s1_im[b+3]);
            s2_im[b+3] <= W2'(s1_im[b+1]) + W2'(s1_re[b+3]);
        end
    end

    // =========================================================================
    // Étage 3 : papillons de portée 4 — twiddles W8^k, k = 0..3
    //   t0 = s2[4]
    //   t1 = W8^1·s2[5] = c·(re+im) + j·c·(im-re)
    //   t2 = W8^2·s2[6] = im - j·re
    //   t3 = W8^3·s2[7] = c·(im-re) - j·c·(re+im)
    //   X[k] = s2[k] + t_k ,  X[k+4] = s2[k] - t_k
    // =========================================================================
    // multiplication par c = cos(pi/4) en Q1.15, arrondi au plus proche
    function automatic signed [W2:0] mulc(input signed [W2:0] v);
        reg signed [WP-1:0] p;
        begin
            p    = WP'(v) * WP'(C) + WP'(17'sd16384);
            mulc = (W2+1)'(p >>> 15);
        end
    endfunction

    // saturation W3+1 -> W3 (garde-fou : ne s'active qu'aux extrêmes + arrondi)
    function automatic signed [W3-1:0] sat(input signed [W3:0] v);
        begin
            if      (v >  $signed({2'b00, {(W3-1){1'b1}}})) sat = {1'b0, {(W3-1){1'b1}}};
            else if (v <  $signed({2'b11, {(W3-1){1'b0}}})) sat = {1'b1, {(W3-1){1'b0}}};
            else                                           sat = v[W3-1:0];
        end
    endfunction

    wire signed [W2:0] sum5  = (W2+1)'(s2_re[5]) + (W2+1)'(s2_im[5]);
    wire signed [W2:0] dif5  = (W2+1)'(s2_im[5]) - (W2+1)'(s2_re[5]);
    wire signed [W2:0] sum7  = (W2+1)'(s2_re[7]) + (W2+1)'(s2_im[7]);
    wire signed [W2:0] dif7  = (W2+1)'(s2_im[7]) - (W2+1)'(s2_re[7]);

    wire signed [W2:0] t_re [0:3];
    wire signed [W2:0] t_im [0:3];
    assign t_re[0] = (W2+1)'(s2_re[4]);   assign t_im[0] = (W2+1)'(s2_im[4]);
    assign t_re[1] = mulc(sum5);          assign t_im[1] = mulc(dif5);
    assign t_re[2] = (W2+1)'(s2_im[6]);   assign t_im[2] = -(W2+1)'(s2_re[6]);
    assign t_re[3] = mulc(dif7);          assign t_im[3] = -mulc(sum7);

    reg signed [W3-1:0] s3_re [0:7];
    reg signed [W3-1:0] s3_im [0:7];
    integer k;
    always @(posedge clk) begin
        for (k = 0; k < 4; k = k + 1) begin
            s3_re[k]   <= sat((W3+1)'(s2_re[k]) + (W3+1)'(t_re[k]));
            s3_im[k]   <= sat((W3+1)'(s2_im[k]) + (W3+1)'(t_im[k]));
            s3_re[k+4] <= sat((W3+1)'(s2_re[k]) - (W3+1)'(t_re[k]));
            s3_im[k+4] <= sat((W3+1)'(s2_im[k]) - (W3+1)'(t_im[k]));
        end
    end

    // =========================================================================
    // Étage 4 : module approché alpha-max + beta-min, sorties registrées
    // =========================================================================
    reg signed [W3-1:0] q_re  [0:7];
    reg signed [W3-1:0] q_im  [0:7];
    reg        [WM-1:0] q_mag [0:7];

    function automatic [WM-1:0] mag_approx(input signed [W3-1:0] re, input signed [W3-1:0] im);
        reg [W3-1:0] ar, ai, mx, mn;
        reg [W3-1:0] mn2, mn3;
        begin
            ar = re[W3-1] ? W3'(-re) : W3'(re);   // |re| (tient sur W3 bits non signés)
            ai = im[W3-1] ? W3'(-im) : W3'(im);
            mx = (ar > ai) ? ar : ai;
            mn = (ar > ai) ? ai : ar;
            mn2 = mn >> 2;
            mn3 = mn >> 3;
            mag_approx = WM'(mx) + WM'(mn2) + WM'(mn3);
        end
    endfunction

    integer m;
    always @(posedge clk) begin
        for (m = 0; m < 8; m = m + 1) begin
            q_re[m]  <= s3_re[m];
            q_im[m]  <= s3_im[m];
            q_mag[m] <= mag_approx(s3_re[m], s3_im[m]);
        end
    end

    // ---------------------------------------------------------------- empaquetage
    generate
        for (g = 0; g < 8; g = g + 1) begin : g_pack
            assign out_re [g*W3 +: W3] = q_re[g];
            assign out_im [g*W3 +: W3] = q_im[g];
            assign out_mag[g*WM +: WM] = q_mag[g];
        end
    endgenerate

endmodule

`default_nettype wire
