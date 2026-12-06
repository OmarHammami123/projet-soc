"""
fftlib.py — Mini-Projet 5 : FPGA virtuel audio (FFT 8 points HDL + classification)
Équipe : Omar Hammami, Elyes Fandouli

Contenu
  * fft8_fixed()       : modèle de référence Python *bit-exact* du module fft8.v
  * run_verilator()    : envoie des trames au simulateur Verilator et relit les sorties
  * hdl_fft()          : FFT "matérielle" (Verilator si dispo, sinon modèle bit-exact)
  * make_dataset()     : génération de clips audio synthétiques (5 classes)
  * frames_from_clip() : découpage en trames de 8 échantillons + fenêtre + quantification Q1.15
  * features()         : extraction de caractéristiques spectrales depuis les modules |X[k]|
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

N = 8            # points de FFT
IW = 16          # largeur d'entrée (Q1.15)
OW = IW + 3      # largeur sortie re/im
FS = 8000        # fréquence d'échantillonnage (Hz) -> bins à 0, 1, 2, 3, 4 kHz
C = 23170        # round(cos(pi/4) * 2^15)

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"
SIM_BIN = SIM_DIR / "obj_dir" / ("Vfft8.exe" if os.name == "nt" else "Vfft8")

CLASSES = ["voyelle", "sifflet", "alarme", "bruit_blanc", "grondement"]


# =============================================================================
# 1. Modèle bit-exact du matériel
# =============================================================================
def _mulc(v: np.ndarray) -> np.ndarray:
    """v * cos(pi/4) en Q1.15, arrondi au plus proche (identique à mulc() en HDL)."""
    return (v * C + 16384) >> 15          # >> sur int64 numpy = décalage arithmétique


def _sat(v: np.ndarray, w: int = OW) -> np.ndarray:
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    return np.clip(v, lo, hi)


def _mag_approx(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    ar, ai = np.abs(re), np.abs(im)
    mx, mn = np.maximum(ar, ai), np.minimum(ar, ai)
    return mx + (mn >> 2) + (mn >> 3)


def fft8_fixed(x_re: np.ndarray, x_im: np.ndarray | None = None):
    """Modèle bit-exact de fft8.v.  x_re, x_im : (n_trames, 8) entiers Q1.15.
    Retourne (X_re, X_im, mag) : (n_trames, 8) int64."""
    xr = np.asarray(x_re, dtype=np.int64)
    xi = np.zeros_like(xr) if x_im is None else np.asarray(x_im, dtype=np.int64)
    # étage 1 (ordre bit-inversé 0 4 2 6 1 5 3 7)
    pairs = [(0, 4), (2, 6), (1, 5), (3, 7)]
    s1r, s1i = np.empty_like(xr), np.empty_like(xi)
    for j, (a, b) in enumerate(pairs):
        s1r[:, 2 * j], s1i[:, 2 * j] = xr[:, a] + xr[:, b], xi[:, a] + xi[:, b]
        s1r[:, 2 * j + 1], s1i[:, 2 * j + 1] = xr[:, a] - xr[:, b], xi[:, a] - xi[:, b]
    # étage 2
    s2r, s2i = np.empty_like(xr), np.empty_like(xi)
    for b in (0, 4):
        s2r[:, b], s2i[:, b] = s1r[:, b] + s1r[:, b + 2], s1i[:, b] + s1i[:, b + 2]
        s2r[:, b + 2], s2i[:, b + 2] = s1r[:, b] - s1r[:, b + 2], s1i[:, b] - s1i[:, b + 2]
        s2r[:, b + 1], s2i[:, b + 1] = s1r[:, b + 1] + s1i[:, b + 3], s1i[:, b + 1] - s1r[:, b + 3]
        s2r[:, b + 3], s2i[:, b + 3] = s1r[:, b + 1] - s1i[:, b + 3], s1i[:, b + 1] + s1r[:, b + 3]
    # étage 3
    tr = np.stack([s2r[:, 4], _mulc(s2r[:, 5] + s2i[:, 5]), s2i[:, 6], _mulc(s2i[:, 7] - s2r[:, 7])], 1)
    ti = np.stack([s2i[:, 4], _mulc(s2i[:, 5] - s2r[:, 5]), -s2r[:, 6], -_mulc(s2r[:, 7] + s2i[:, 7])], 1)
    Xr = _sat(np.concatenate([s2r[:, :4] + tr, s2r[:, :4] - tr], 1))
    Xi = _sat(np.concatenate([s2i[:, :4] + ti, s2i[:, :4] - ti], 1))
    return Xr, Xi, _mag_approx(Xr, Xi)


# =============================================================================
# 2. Pont Python <-> Verilator
# =============================================================================
def verilator_available() -> bool:
    return SIM_BIN.exists() or shutil.which("verilator") is not None


def build_verilator(verbose: bool = True) -> bool:
    """Compile le simulateur (make -f fft8.mk dans sim/). Retourne True si le binaire existe."""
    if SIM_BIN.exists():
        return True
    if shutil.which("verilator") is None:
        if verbose:
            print("Verilator introuvable : le modèle bit-exact Python sera utilisé.")
        return False
    r = subprocess.run(["make", "-C", str(SIM_DIR), "-f", "fft8.mk"], capture_output=True, text=True)
    if verbose:
        print(r.stdout[-1500:], r.stderr[-1500:])
    return SIM_BIN.exists()


def run_verilator(x_re: np.ndarray, x_im: np.ndarray | None = None, vcd: str | None = None):
    """Simule fft8.v sur toutes les trames. Retourne (X_re, X_im, mag, log)."""
    xr = np.asarray(x_re, dtype=np.int64)
    xi = np.zeros_like(xr) if x_im is None else np.asarray(x_im, dtype=np.int64)
    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.txt", Path(td) / "out.txt"
        np.savetxt(fin, np.hstack([xr, xi]), fmt="%d")
        cmd = [str(SIM_BIN), str(fin), str(fout)] + ([vcd] if vcd else [])
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = np.loadtxt(fout, dtype=np.int64, ndmin=2)
    return out[:, :8], out[:, 8:16], out[:, 16:24], r.stderr.strip()


def hdl_fft(x_re, x_im=None, prefer_verilator: bool = True):
    """FFT matérielle : Verilator si le binaire existe, sinon modèle bit-exact."""
    if prefer_verilator and SIM_BIN.exists():
        Xr, Xi, M, _ = run_verilator(x_re, x_im)
        return Xr, Xi, M, "verilator"
    Xr, Xi, M = fft8_fixed(x_re, x_im)
    return Xr, Xi, M, "modele_bit_exact"


# =============================================================================
# 3. Données audio synthétiques
# =============================================================================
def _lowpass(x: np.ndarray, alpha: float) -> np.ndarray:
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc += alpha * (v - acc)
        y[i] = acc
    return y


def _resonator(x: np.ndarray, f: float, bw: float, fs: int = FS) -> np.ndarray:
    """Résonateur du 2e ordre (formant)."""
    r = np.exp(-np.pi * bw / fs)
    a1, a2 = -2 * r * np.cos(2 * np.pi * f / fs), r * r
    y = np.zeros_like(x)
    for n in range(len(x)):
        y[n] = x[n] - a1 * (y[n - 1] if n > 0 else 0) - a2 * (y[n - 2] if n > 1 else 0)
    return y


def gen_clip(label: str, rng: np.random.Generator, dur: float = 0.25, snr_db: float | None = None):
    """Génère un clip audio (float, crête 0.9) de la classe `label` + bruit blanc au SNR donné."""
    n = int(dur * FS)
    t = np.arange(n) / FS
    if label == "voyelle":                       # train d'impulsions glottiques + 2 formants
        f0 = rng.uniform(100, 250)
        pulses = np.zeros(n)
        pulses[(np.arange(0, n, FS / f0)).astype(int)] = 1.0
        f1, f2 = rng.uniform(400, 1000), rng.uniform(1000, 2500)
        x = _resonator(pulses, f1, 90) + 0.6 * _resonator(pulses, f2, 120)
    elif label == "sifflet":                     # sinus aigu avec vibrato
        f = rng.uniform(1800, 3800)
        vib = rng.uniform(20, 80) * np.sin(2 * np.pi * rng.uniform(4, 8) * t)
        x = np.sin(2 * np.pi * np.cumsum(f + vib) / FS)
    elif label == "alarme":                      # signal carré ~1 kHz, bips on/off
        f = rng.uniform(600, 1600)
        sq = np.sign(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)))
        gate = (np.sin(2 * np.pi * rng.uniform(6, 12) * t) > 0).astype(float)
        x = sq * gate
    elif label == "bruit_blanc":
        x = rng.standard_normal(n)
    elif label == "grondement":                  # moteur : harmoniques graves + bruit passe-bas
        f = rng.uniform(40, 200)
        x = sum(np.sin(2 * np.pi * h * f * t + rng.uniform(0, 6.28)) / h for h in range(1, 6))
        x = x + 2.0 * _lowpass(rng.standard_normal(n), 0.08) / 0.2
    else:
        raise ValueError(label)
    x = x / (np.max(np.abs(x)) + 1e-12)
    if snr_db is not None:
        p = np.mean(x ** 2)
        x = x + rng.standard_normal(n) * np.sqrt(p / 10 ** (snr_db / 10))
    # niveau d'enregistrement aléatoire, crête entre 0.2 et 0.9 (pas d'écrêtage Q1.15)
    return x / (np.max(np.abs(x)) + 1e-12) * rng.uniform(0.2, 0.9)


def make_dataset(n_per_class: int = 120, seed: int = 0, snr_range=(-5, 20)):
    """Retourne (clips list[np.ndarray], y np.ndarray[int], snr np.ndarray)."""
    rng = np.random.default_rng(seed)
    clips, y, snrs = [], [], []
    for ci, lab in enumerate(CLASSES):
        for _ in range(n_per_class):
            snr = rng.uniform(*snr_range)
            clips.append(gen_clip(lab, rng, snr_db=snr))
            y.append(ci)
            snrs.append(snr)
    return clips, np.array(y), np.array(snrs)


# =============================================================================
# 4. Trames -> FFT -> caractéristiques
# =============================================================================
HANN8 = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)   # Hann périodique


def quantize_q15(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int64)


def frames_from_clip(x: np.ndarray, window: bool = True) -> np.ndarray:
    """Découpe en trames de 8 échantillons (sans recouvrement) et quantifie en Q1.15."""
    nf = len(x) // N
    fr = x[: nf * N].reshape(nf, N)
    if window:
        fr = fr * HANN8
    return quantize_q15(fr)


def features(mag: np.ndarray) -> np.ndarray:
    """Caractéristiques d'un clip à partir des modules |X[k]| de ses trames (n_trames, 8).
    Entrée réelle => seuls les bins 0..4 sont indépendants (0, 1, 2, 3, 4 kHz).
      - spectre moyen normalisé (5)       : forme spectrale, invariante au gain
      - écart-type normalisé par bin (5)  : variabilité spectrale trame à trame
      - modulation d'énergie (1)          : std/moyenne de l'énergie par trame (bips, impulsions)
      - centroïde spectral (1)            : en kHz
    """
    m = mag[:, :5].astype(float)
    tot = m.sum(1, keepdims=True) + 1e-9
    p = m / tot                                # spectre normalisé par trame
    mean_p = p.mean(0)
    std_p = p.std(0)
    e = tot[:, 0]
    mod = e.std() / (e.mean() + 1e-9)
    centroid = (mean_p * np.arange(5)).sum()
    return np.concatenate([mean_p, std_p, [mod, centroid]])


FEATURE_NAMES = ([f"moy_bin{k}_{k}kHz" for k in range(5)]
                 + [f"std_bin{k}_{k}kHz" for k in range(5)]
                 + ["modulation_energie", "centroide_kHz"])
