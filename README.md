# Mini-Projet 5 — FPGA virtuel audio : FFT 8 points (HDL) + classification (IA)

**Équipe :** Omar Hammami, Elyes Fandouli
**Cours :** SoC / FPGA — décembre 2026
**Dépôt :** https://github.com/OmarHammami123/projet-soc

Pipeline : audio (8 kHz) → trames de 8 échantillons (Hann, Q1.15) → **FFT 8 points en Verilog, simulée par Verilator** → |X[k]| → 12 caractéristiques → **SVM / KNN** (5 classes de sons).

## Résultats principaux

| Mesure | Valeur |
|---|---|
| Verilator vs modèle Python bit-exact | identiques (écart 0) sur 20 008 trames |
| Précision vs numpy (flottant) | SQNR 99,2 dB, erreur max 3,2 LSB |
| Latence / débit du circuit | 4 cycles / 1 trame par cycle |
| Multiplications | 4 multiplications réelles par c = 23170 (W₈¹ et W₈³), toutes à l'étage 3 |
| SVM RBF (C = 100, γ = 0,1), test | 95,3 % (F1 macro 0,954) |
| KNN (k = 1), test | 93,3 % (F1 macro 0,933) |
| CV répétée 5×5, SVM : HDL / flottant 8 pts / flottant 4 pts | 96,1 % / 96,3 % / 94,1 % |

## Contenu

```
hdl/fft8.v                    FFT 8 pts radix-2 DIT, pipeline 4 étages, 1 trame/cycle
sim/tb_fft8.cpp               banc de test Verilator (fichiers texte in -> out, trace VCD complète)
sim/fft8.mk                   make -f fft8.mk [lint | test | wave | clean]
sim/demo_in.txt               16 trames de démonstration (impulsions, sinus 1/2/3 kHz, continu, 4 kHz, aléatoires)
sim/demo.vcd, sim/demo.gtkw   chronogramme de la démo + configuration GTKWave (signaux rangés par étage)
python/fftlib.py              modèle bit-exact, pont Verilator, dataset, caractéristiques
notebook/MP5_FFT_Classification.ipynb   expérience complète, exécutée avec Verilator (résultats inclus)
figures/, results/            figures et tableaux CSV produits par le notebook
lancer_simulation.bat         Windows : compile, teste, ouvre GTKWave (double-clic)
lancer_notebook.bat           Windows : installe les paquets et démarre le notebook (double-clic)
build_notebook.py             régénère le notebook
```

## Lancer

### Windows (MSYS2 UCRT64)
1. Installer MSYS2, puis dans « MSYS2 UCRT64 » :
   `pacman -S mingw-w64-ucrt-x86_64-verilator mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-gtkwave make`
2. Double-clic sur `lancer_simulation.bat` : compilation, test d'impulsion, chronogramme dans GTKWave.
3. Double-clic sur `lancer_notebook.bat`, puis ouvrir `http://localhost:8888/notebooks/MP5_FFT_Classification.ipynb?token=mp5` et « Run All ».

Sous Windows, `fft8.mk` compile en `-O2` et en liens statiques (contournement GCC 16 / libstdc++) : `Vfft8.exe` tourne sans DLL.

### Linux / WSL
```bash
sudo apt install verilator make g++ gtkwave
cd sim && make -f fft8.mk && make -f fft8.mk test && make -f fft8.mk wave
pip install numpy scikit-learn matplotlib pandas notebook
jupyter notebook notebook/MP5_FFT_Classification.ipynb
```

Sans Verilator, le notebook utilise automatiquement le modèle Python bit-exact `fft8_fixed()`
(la section 2 du notebook vérifie l'égalité bit à bit avec Verilator).

### Résultat attendu de `make -f fft8.mk test`
```
16384 16384 16384 16384 16384 16384 16384 16384 0 0 0 0 0 0 0 0 16384 ...
16384 11585 0 -11585 -16384 -11585 0 11585 0 -11585 -16384 -11585 0 11585 16384 11585 16384 15929 ...
```
(impulsion en x[0] -> spectre plat ; impulsion en x[1] -> X[k] = 16384·W₈ᵏ)
