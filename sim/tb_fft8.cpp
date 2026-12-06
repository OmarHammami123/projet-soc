// =============================================================================
// tb_fft8.cpp — banc de test Verilator pour fft8.v ("FPGA virtuel")
// Mini-Projet 5 — Équipe : Omar Hammami, Elyes Fandouli
//
// Usage : ./obj_dir/Vfft8 <entrees.txt> <sorties.txt> [trace.vcd]
//   entrees.txt : une trame par ligne, 16 entiers signés : re0..re7 im0..im7
//   sorties.txt : une trame par ligne, 24 entiers : Re0..Re7 Im0..Im7 Mag0..Mag7
//   trace.vcd   : (optionnel) chronogramme complet de la simulation
//
// Une trame est présentée à chaque front d'horloge (débit 1 trame/cycle) ;
// les sorties sont capturées quand out_valid = 1 (latence 4 cycles).
// =============================================================================
#include "Vfft8.h"
#include "verilated.h"
#include "verilated_vcd_c.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>

// Requis par verilated.cpp sous Windows (MinGW n'accepte pas les symboles "faibles")
double sc_time_stamp() { return 0; }

static constexpr int IW = 16;
static constexpr int OW = IW + 3;  // largeur sortie re/im (signée)
static constexpr int MW = IW + 4;  // largeur module (non signée)

// écrit `width` bits de `val` à partir du bit `lsb` dans un bus large Verilator
template <typename W>
static void set_bits(W& w, int lsb, int width, int64_t val) {
    for (int i = 0; i < width; ++i) {
        int bit = lsb + i;
        uint32_t mask = 1u << (bit & 31);
        if ((val >> i) & 1) w[bit >> 5] |= mask;
        else                w[bit >> 5] &= ~mask;
    }
}

template <typename W>
static int64_t get_bits(const W& w, int lsb, int width, bool is_signed) {
    int64_t v = 0;
    for (int i = 0; i < width; ++i) {
        int bit = lsb + i;
        if ((w[bit >> 5] >> (bit & 31)) & 1u) v |= (int64_t)1 << i;
    }
    if (is_signed && ((v >> (width - 1)) & 1)) v -= (int64_t)1 << width;
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " in.txt out.txt [trace.vcd]\n";
        return 1;
    }
    // ---------------------------------------------------------------- lecture
    std::vector<std::vector<int64_t>> frames;
    {
        std::ifstream fin(argv[1]);
        if (!fin) { std::cerr << "impossible d'ouvrir " << argv[1] << "\n"; return 1; }
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::vector<int64_t> f(16);
            for (int i = 0; i < 16; ++i) ss >> f[i];
            frames.push_back(f);
        }
    }

    auto ctx = std::make_unique<VerilatedContext>();
    ctx->commandArgs(argc, argv);
    auto top = std::make_unique<Vfft8>(ctx.get());

    std::unique_ptr<VerilatedVcdC> tfp;
    if (argc >= 4) {
        ctx->traceEverOn(true);
        tfp = std::make_unique<VerilatedVcdC>();
        top->trace(tfp.get(), 99);
        tfp->open(argv[3]);
    }

    uint64_t t = 0;
    auto tick = [&]() {
        top->clk = 0; top->eval(); if (tfp) tfp->dump(t); ++t;
        top->clk = 1; top->eval(); if (tfp) tfp->dump(t); ++t;
    };

    // ---------------------------------------------------------------- reset
    top->rst = 1; top->in_valid = 0;
    tick(); tick();
    top->rst = 0;

    std::ofstream fout(argv[2]);
    size_t sent = 0, recv = 0;
    auto t0 = std::chrono::steady_clock::now();
    uint64_t cycles = 0;
    while (recv < frames.size()) {
        if (sent < frames.size()) {
            const auto& f = frames[sent++];
            for (int n = 0; n < 8; ++n) {
                set_bits(top->in_re, n * IW, IW, f[n]);
                set_bits(top->in_im, n * IW, IW, f[8 + n]);
            }
            top->in_valid = 1;
        } else {
            top->in_valid = 0;
        }
        tick(); ++cycles;
        if (top->out_valid) {
            for (int k = 0; k < 8; ++k) fout << get_bits(top->out_re, k * OW, OW, true) << ' ';
            for (int k = 0; k < 8; ++k) fout << get_bits(top->out_im, k * OW, OW, true) << ' ';
            for (int k = 0; k < 8; ++k) fout << get_bits(top->out_mag, k * MW, MW, false) << (k < 7 ? ' ' : '\n');
            ++recv;
        }
        if (cycles > frames.size() + 100) { std::cerr << "timeout\n"; return 2; }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "[tb_fft8] %zu trames, %llu cycles, latence 4 cycles, %.3f s (%.0f trames/s simulées)\n",
                 frames.size(), (unsigned long long)cycles, sec, frames.size() / (sec > 0 ? sec : 1e-9));

    if (tfp) tfp->close();
    top->final();
    return 0;
}
