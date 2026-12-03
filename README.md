# Mini-Projet 5 — FPGA virtuel audio : FFT 8 points (HDL) + classification

Pipeline : audio (8 kHz) → trames de 8 échantillons (Hann, Q1.15) → **FFT 8 points Verilog simulée par Verilator** → |X[k]| → 12 caractéristiques → **SVM / KNN**.

## Arborescence
```
mini_projet5/
├── hdl/fft8.v                  FFT 8 pts radix-2 DIT, pipeline 4 étages, 1 trame/cycle
├── sim/tb_fft8.cpp             banc de test Verilator (fichier texte in -> out, VCD optionnel)
├── sim/fft8.mk                 make -f fft8.mk [lint|test|clean]
├── sim/fft8_trace.vcd          chronogramme des premiers cycles (GTKWave)
├── python/fftlib.py            modèle bit-exact, pont Verilator, dataset, features
├── notebook/MP5_FFT_Classification.ipynb   notebook exécuté (résultats inclus)
├── build_notebook.py           régénère le notebook
├── figures/                    figures du rapport
└── results/                    tableaux CSV des résultats
```

## Lancer
```bash
# 1) Simulateur (Linux, macOS, ou Windows via WSL/MSYS2) — Verilator >= 5
cd sim && make -f fft8.mk && make -f fft8.mk test   # lint -Wall propre ; test = FFT d une impulsion

# 2) Python
pip install numpy scikit-learn matplotlib pandas jupyter
cd notebook && jupyter notebook MP5_FFT_Classification.ipynb
```
Sans Verilator, le notebook utilise automatiquement le modèle Python **bit-exact** de `fft8.v`
(la section 2 vérifie l'égalité bit à bit Verilator == modèle sur 20 008 trames).

## Résultats principaux
| Mesure | Valeur |
|---|---|
| Verilator vs modèle bit-exact | identiques (écart 0) sur 20 008 trames |
| Précision vs numpy (float) | SQNR 99,2 dB, erreur max 3,2 LSB |
| Module approché α-max+β-min | erreur −2,8 % … +6,8 % |
| Débit simulé | ~150–280 k trames/s (150 000 trames en ~1,2 s) |
| SVM RBF (C=100, γ=0,1) — test | 95,3 % (F1 macro 0,954) |
| KNN (k=1) — test | 93,3 % (F1 macro 0,933) |
| CV répétée 5×5 : HDL / float 8 pts / float 4 pts (SVM) | 96,1 % / 96,3 % / 94,1 % |
