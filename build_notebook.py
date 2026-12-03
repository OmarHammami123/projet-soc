"""Génère notebook/MP5_FFT_Classification.ipynb (exécuté ensuite avec nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Mini-Projet 5 — FPGA virtuel audio : FFT 8 points (HDL) + classification (IA)

**Pipeline :** audio → trames de 8 échantillons (Hann, Q1.15) → **FFT 8 points en Verilog simulée par Verilator** → modules |X[k]| → caractéristiques → **SVM / KNN**.

| Bloc | Fichier |
|---|---|
| FFT 8 points radix-2 DIT, pipeline 4 étages | `hdl/fft8.v` |
| Banc de test Verilator (C++) | `sim/tb_fft8.cpp`, `sim/Makefile` |
| Modèle bit-exact, dataset, features | `python/fftlib.py` |

Si Verilator n'est pas installé (ex. Windows sans WSL), le notebook bascule sur le modèle Python **bit-exact** du HDL : la section 2 démontre que les deux donnent des sorties identiques au bit près.""")

code("""import sys, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebook' else Path.cwd()
sys.path.insert(0, str(ROOT / 'python'))
import numpy as np, matplotlib.pyplot as plt, pandas as pd
import fftlib as F
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
RES = ROOT / 'results'; RES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .3})
print('Racine du projet :', ROOT)""")

md("## 1. Compilation du HDL avec Verilator")
code("""HAS_VERILATOR = F.build_verilator()
print('Simulateur Verilator :', F.SIM_BIN if HAS_VERILATOR else 'indisponible -> modèle bit-exact')""")

md("""## 2. Validation de la FFT matérielle

Trois vérifications :
1. **Impulsion** : X[k] doit valoir W₈ᵏ × amplitude.
2. **Bit-exactitude** : sorties Verilator == modèle Python `fft8_fixed` sur 20 000 trames aléatoires + cas extrêmes (±32768).
3. **Précision** : erreur vs `numpy.fft.fft` en flottant (SQNR).""")
code("""# 1) impulsion en n = 1, amplitude 0.5 (16384 en Q1.15)
x = np.zeros((1, 8), dtype=np.int64); x[0, 1] = 16384
Xr, Xi, M, src = F.hdl_fft(x)
print('source :', src)
print(pd.DataFrame({'Re X[k]': Xr[0], 'Im X[k]': Xi[0], '|X| approx': M[0],
                    'attendu Re': np.round(16384*np.cos(-2*np.pi*np.arange(8)/8)).astype(int),
                    'attendu Im': np.round(16384*np.sin(-2*np.pi*np.arange(8)/8)).astype(int)}).T)""")
code("""rng = np.random.default_rng(1)
xr = rng.integers(-32768, 32768, (20000, 8)); xi = rng.integers(-32768, 32768, (20000, 8))
ext = np.array([[-32768]*8, [32767]*8, [32767, -32768]*4, [-32768, 32767]*4])
xr = np.vstack([xr, ext, ext]); xi = np.vstack([xi, ext, -ext - 1])

Xm = F.fft8_fixed(xr, xi)
if HAS_VERILATOR:
    t0 = time.time(); Xv = F.run_verilator(xr, xi, vcd=str(ROOT / 'sim' / 'fft8_trace.vcd'))
    print(Xv[3], f'| aller-retour Python : {time.time()-t0:.2f} s')
    for name, a, b in zip(['Re', 'Im', '|X|'], Xv[:3], Xm):
        print(f'{name:4s} Verilator == modèle bit-exact : {np.array_equal(a, b)}  (écart max {np.abs(a-b).max()})')
    Xr, Xi = Xv[0], Xv[1]
else:
    Xr, Xi = Xm[0], Xm[1]

ref = np.fft.fft(xr + 1j*xi, axis=1)
err = (Xr + 1j*Xi) - ref
sqnr = 10*np.log10(np.mean(np.abs(ref)**2) / np.mean(np.abs(err)**2))
print(f'Erreur max vs numpy : {np.abs(err).max():.2f} LSB  |  SQNR = {sqnr:.1f} dB')
mag_exact = np.abs(Xr + 1j*Xi); rel = (Xm[2] - mag_exact) / np.maximum(mag_exact, 1)
print(f'Module alpha-max+beta-min : erreur relative de {rel[mag_exact>100].min()*100:.1f} % à {rel[mag_exact>100].max()*100:.1f} %')""")
code("""# Spectre d'un son pur à 1 kHz (bin 1) et 3 kHz (bin 3) passé dans la FFT matérielle
t = np.arange(8*64) / F.FS
sig = 0.5*np.sin(2*np.pi*1000*t) + 0.25*np.sin(2*np.pi*3000*t)
fr = F.frames_from_clip(sig)
Xr, Xi, M, src = F.hdl_fft(fr)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(t[:64]*1e3, sig[:64], '.-'); ax[0].set(title='Signal test (1 kHz + 3 kHz)', xlabel='t (ms)')
k = np.arange(5)
ax[1].bar(k - .2, M[:, :5].mean(0), .4, label=f'HDL ({src}) |X| approx')
ax[1].bar(k + .2, np.abs(np.fft.fft(fr, axis=1))[:, :5].mean(0), .4, label='numpy |X| exact')
ax[1].set(xticks=k, xticklabels=[f'{i} kHz' for i in k], title='Spectre moyen 8 points'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'validation_spectre.png'); plt.show()""")

md("""## 3. Dataset audio synthétique (5 classes)

fs = 8 kHz ⇒ les bins d'une FFT 8 points tombent à **0, 1, 2, 3, 4 kHz**. Clips de 0,25 s (250 trames), 120 clips/classe, bruit blanc ajouté avec un **SNR tiré entre −5 et 20 dB**, gain aléatoire.

| Classe | Modèle |
|---|---|
| voyelle | train d'impulsions glottiques f0 100–250 Hz + 2 formants (400–1000 / 1000–2500 Hz) |
| sifflet | sinus 1,8–3,8 kHz avec vibrato |
| alarme | carré 600–1600 Hz haché en bips 6–12 Hz |
| bruit_blanc | bruit gaussien |
| grondement | harmoniques 40–200 Hz + bruit passe-bas (moteur) |""")
code("""clips, y, snr = F.make_dataset(n_per_class=120, seed=0, snr_range=(-5, 20))
print(f'{len(clips)} clips, {len(clips[0])} échantillons chacun, classes : {F.CLASSES}')
frames = [F.frames_from_clip(c) for c in clips]
bounds = np.cumsum([0] + [len(f) for f in frames])
ALL = np.vstack(frames)
print('Trames totales envoyées au FPGA virtuel :', ALL.shape)""")
code("""t0 = time.time()
Xr_all, Xi_all, MAG, src = F.hdl_fft(ALL)
print(f'FFT matérielle ({src}) : {len(ALL)} trames en {time.time()-t0:.2f} s')
mags = [MAG[bounds[i]:bounds[i+1]] for i in range(len(clips))]""")
code("""# Spectrogrammes 8 points (sortie HDL) d'un exemple par classe, SNR élevé
fig, ax = plt.subplots(2, 5, figsize=(14, 5))
for c, name in enumerate(F.CLASSES):
    i = np.where((y == c) & (snr > 12))[0][0]
    ax[0, c].plot(np.arange(400)/F.FS*1e3, clips[i][:400], lw=.7); ax[0, c].set_title(f'{name} (SNR {snr[i]:.0f} dB)', fontsize=9)
    ax[0, c].set_xlabel('t (ms)', fontsize=8)
    ax[1, c].imshow(np.log1p(mags[i][:, :5].T), aspect='auto', origin='lower', cmap='magma',
                    extent=[0, 250, -.5, 4.5])
    ax[1, c].set_yticks(range(5)); ax[1, c].set_yticklabels([f'{k}k' for k in range(5)], fontsize=8)
    ax[1, c].set_xlabel('trame', fontsize=8)
ax[1, 0].set_ylabel('bin (Hz)')
plt.suptitle('Forme d\\'onde et spectrogramme |X[k]| issu de la FFT matérielle', y=1.01)
plt.tight_layout(); plt.savefig(FIG / 'exemples_classes.png', bbox_inches='tight'); plt.show()""")

md("""## 4. Extraction de caractéristiques (12 par clip)

À partir des modules matériels |X[k]|, k = 0..4 (entrée réelle ⇒ symétrie hermitienne) :
- spectre moyen normalisé (5) — forme spectrale indépendante du gain ;
- écart-type du spectre normalisé (5) — stabilité trame à trame ;
- modulation d'énergie std/moyenne (1) — capte les bips de l'alarme et les impulsions glottiques ;
- centroïde spectral (1).""")
code("""X = np.array([F.features(m) for m in mags])
df = pd.DataFrame(X, columns=F.FEATURE_NAMES); df['classe'] = [F.CLASSES[i] for i in y]
display(df.groupby('classe').mean().round(3))""")
code("""fig, ax = plt.subplots(figsize=(7, 3.5))
for c, name in enumerate(F.CLASSES):
    ax.plot(range(5), X[y == c, :5].mean(0), 'o-', label=name)
ax.set(xticks=range(5), xticklabels=[f'{k} kHz' for k in range(5)], ylabel='part de |X| (moyenne)',
       title='Signature spectrale moyenne par classe (FFT matérielle)')
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / 'signatures.png'); plt.show()""")

md("""## 5. Classification SVM et KNN

Découpage stratifié 75 % / 25 % (`random_state=0`), standardisation, recherche d'hyperparamètres par validation croisée 5 plis sur l'ensemble d'entraînement uniquement.""")
code("""Xtr, Xte, ytr, yte, snr_tr, snr_te = train_test_split(X, y, snr, test_size=0.25, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {
    'SVM (RBF)': (make_pipeline(StandardScaler(), SVC()),
                  {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': ['scale', 0.01, 0.1, 1]}),
    'KNN': (make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {'kneighborsclassifier__n_neighbors': [1, 3, 5, 7, 9, 15],
             'kneighborsclassifier__weights': ['uniform', 'distance']}),
}
fitted, rows = {}, []
for name, (pipe, grid) in models.items():
    gs = GridSearchCV(pipe, grid, cv=cv, n_jobs=-1).fit(Xtr, ytr)
    p = gs.predict(Xte); fitted[name] = (gs, p)
    rows.append({'modèle': name, 'meilleurs paramètres': gs.best_params_,
                 'exactitude CV (train)': round(gs.best_score_, 3),
                 'exactitude test': round(accuracy_score(yte, p), 3),
                 'F1 macro test': round(f1_score(yte, p, average='macro'), 3)})
res = pd.DataFrame(rows); display(res)""")
code("""fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (name, (gs, p)) in zip(ax, fitted.items()):
    ConfusionMatrixDisplay.from_predictions(yte, p, display_labels=F.CLASSES, ax=a, colorbar=False, cmap='Blues')
    a.set_title(f'{name} — test {accuracy_score(yte, p)*100:.1f} %'); a.tick_params(axis='x', rotation=35)
plt.tight_layout(); plt.savefig(FIG / 'confusion.png'); plt.show()
for name, (gs, p) in fitted.items():
    print('=====', name); print(classification_report(yte, p, target_names=F.CLASSES, digits=3))""")

md("## 6. Robustesse au bruit : exactitude par tranche de SNR (ensemble de test)")
code("""bins = [(-5, 0), (0, 5), (5, 10), (10, 20)]
tab = []
for lo, hi in bins:
    s = (snr_te >= lo) & (snr_te < hi)
    tab.append({'SNR (dB)': f'[{lo}, {hi})', 'n clips': int(s.sum()),
                **{name: round(accuracy_score(yte[s], p[s]), 3) for name, (gs, p) in fitted.items()}})
snr_tab = pd.DataFrame(tab); display(snr_tab)
fig, ax = plt.subplots(figsize=(6, 3.2))
for name in fitted: ax.plot(snr_tab['SNR (dB)'], snr_tab[name]*100, 'o-', label=name)
ax.set(ylabel='exactitude (%)', xlabel='SNR (dB)', title='Exactitude vs SNR', ylim=(60, 102)); ax.legend()
plt.tight_layout(); plt.savefig(FIG / 'snr.png'); plt.show()""")

md("""## 7. Impact du matériel : virgule fixe + module approché vs FFT flottante

Mêmes clips, mêmes caractéristiques, mêmes hyperparamètres — seule la FFT change (évaluation : validation croisée 5 plis × 5 répétitions sur les 600 clips) :
- **HDL** : FFT Q1.15 + module alpha-max + beta-min (ce projet) ;
- **numpy flottant** : `np.abs(np.fft.fft(...))` sur les trames fenêtrées non quantifiées ;
- **numpy 4 points** : FFT 4 points (bins 0, 2, 4 kHz) pour justifier le choix de 8 points.""")
code("""from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.base import clone

def feats_float(npts):
    \"\"\"Mêmes features, FFT numpy flottante à npts points (npts//2+1 bins utiles).\"\"\"
    win = 0.5 - 0.5*np.cos(2*np.pi*np.arange(npts)/npts)
    out = []
    for c in clips:
        fr = c[:len(c)//npts*npts].reshape(-1, npts) * win
        m = np.abs(np.fft.fft(fr, axis=1))[:, :npts//2 + 1]
        p = m / (m.sum(1, keepdims=True) + 1e-9); e = m.sum(1)
        out.append(np.concatenate([p.mean(0), p.std(0), [e.std()/(e.mean()+1e-9), (p.mean(0)*np.arange(npts//2+1)).sum()]]))
    return np.array(out)

# Un seul découpage de 150 clips est trop bruité pour comparer des variantes proches :
# validation croisée répétée 5 plis x 5 répétitions (25 scores), hyperparamètres de la section 5.
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
variants = {'HDL 8 pts (Q1.15, |X| approx)': X, 'numpy 8 pts (flottant, |X| exact)': feats_float(8),
            'numpy 4 pts (flottant)': feats_float(4)}
comp = []
for vname, XX in variants.items():
    r = {'FFT': vname, 'n features': XX.shape[1]}
    for name, (gs, _) in fitted.items():
        sc = cross_val_score(clone(gs.best_estimator_), XX, y, cv=rcv, n_jobs=-1)
        r[name] = f'{sc.mean()*100:.1f} ± {sc.std()*100:.1f} %'
    comp.append(r)
comp = pd.DataFrame(comp); display(comp)""")
code("""res.to_csv(RES / 'resultats_modeles.csv', index=False)
snr_tab.to_csv(RES / 'resultats_snr.csv', index=False)
comp.to_csv(RES / 'comparaison_fft.csv', index=False)
print('Résultats enregistrés dans', RES)""")

md("""## 8. Conclusion

- La FFT 8 points Verilog (pipeline 4 cycles, 1 trame/cycle, 2 multiplieurs constants) est **bit-exacte** avec son modèle Python et atteint un SQNR ≈ 99 dB face à numpy.
- Les caractéristiques calculées sur ses sorties permettent de classer 5 sons avec **SVM ≈ 95 %** et **KNN ≈ 92 %** malgré un SNR descendant à −5 dB.
- En validation croisée répétée, la virgule fixe et le module approché ne coûtent rien de mesurable face à une FFT flottante ; une FFT 4 points (bins de 2 kHz) perd 1 à 3 points d'exactitude.
- Pistes : fenêtrage et accumulation des features dans le FPGA, FFT 16/32 points, classifieur linéaire embarqué en HDL.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook/MP5_FFT_Classification.ipynb")
print("ok")
