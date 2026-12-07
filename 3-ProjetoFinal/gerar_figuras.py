"""Gera as figuras da apresentação a partir de resultados/metricas_completas.csv.
Uso: python gerar_figuras.py [csv] [pasta_audios_para_espectrograma]"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AQUI = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "resultados", "metricas_completas.csv")
FIG = os.path.join(AQUI, "figuras")
os.makedirs(FIG, exist_ok=True)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(CSV)


def rotulo(a):
    if a == "original_resampled.wav":
        return "original"
    if a == "original_resampled_vad.wav":
        return "saída do VAD"
    f, p, l = a.replace(".wav", "").split("_")[1:]
    f, p, l = int(f.split("-")[1]), int(p.split("-")[1]), int(l.split("-")[1])
    if (f, p, l) == (200, 32, 25):
        return "referência\n(200/32/25)"
    if f != 200:
        return f"quadro {f}"
    if p != 32:
        return f"P = {p}"
    return f"pitch_lim {l}"


ordem = ["original_resampled.wav", "original_resampled_vad.wav"] + [
    f"synth_frames-{f}_P-32_pitch-025.wav" for f in (100, 200, 400, 800)] + [
    f"synth_frames-200_P-{p:02d}_pitch-025.wav" for p in (8, 16, 64)] + [
    f"synth_frames-200_P-32_pitch-{l:03d}.wav" for l in (5, 50, 100)]
df = df.set_index("arquivo").loc[[o for o in ordem if o in set(df.arquivo)]].reset_index()

# 1) WER por configuração e por ASR
wers = [c for c in df.columns if c.startswith("WER_")]
nomes = {"WER_parakeet": "Parakeet-TDT 0.6B v3", "WER_whisper-small": "Whisper small",
         "WER_whisper-medium": "Whisper medium"}
x = np.arange(len(df))
w = 0.8 / len(wers)
fig, ax = plt.subplots(figsize=(13, 4.8))
for i, c in enumerate(wers):
    v = df[c] * 100
    ax.bar(x + (i - (len(wers) - 1) / 2) * w, v.fillna(0), w * 0.92, color=SERIES[i], label=nomes.get(c, c))
    for xi, vi in zip(x, v):
        if np.isnan(vi):
            ax.text(xi + (i - (len(wers) - 1) / 2) * w, 0.6, "n/d", ha="center", fontsize=7, color=TXT2, rotation=90)
ax.set_xticks(x, [rotulo(a) for a in df.arquivo], fontsize=9)
ax.set_ylabel("WER (%) — 37 palavras")
ax.set_ylim(0, 50)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.set_title("Inteligibilidade por ASR (n/d = não transcrito com esse modelo)", color=TXT, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "wer_por_configuracao.png"), dpi=160)

# 2) Spearman métrica × WER, referência original × saída do VAD
s = df[df.arquivo.str.startswith("synth")]
metr = [("PESQ_NB", "PESQ-NB"), ("STOI", "STOI"), ("ESTOI", "ESTOI"), ("MCD_dB", "MCD"), ("LSD_dB", "LSD"),
        ("segSNR_dB", "segSNR")]
sinal = {"PESQ_NB": -1, "STOI": -1, "ESTOI": -1, "MCD_dB": 1, "LSD_dB": 1, "segSNR_dB": -1}
M = np.zeros((len(metr) * 2 + 3, len(wers)))
linhas = []
k = 0
for suf, nome_ref in (("", "vs original"), ("_vsVAD", "vs saída do VAD")):
    for c, n in metr:
        M[k] = [sinal[c] * spearmanr(s[c + suf], s[w_]).statistic for w_ in wers]
        linhas.append(f"{n} {nome_ref}")
        k += 1
for c, n in (("DNSMOS_OVRL", "DNSMOS OVRL"), ("DNSMOS_SIG", "DNSMOS SIG"), ("DNSMOS_P808", "DNSMOS P.808")):
    M[k] = [-spearmanr(s[c], s[w_]).statistic for w_ in wers]
    linhas.append(f"{n} (sem ref.)")
    k += 1
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])
fig, ax = plt.subplots(figsize=(7.5, 7))
im = ax.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=9, color=TXT)
ax.set_xticks(range(len(wers)), [nomes.get(w_, w_) for w_ in wers], fontsize=9)
ax.set_yticks(range(len(linhas)), linhas, fontsize=9)
ax.axhline(len(metr) - 0.5, color="white", lw=3)
ax.axhline(2 * len(metr) - 0.5, color="white", lw=3)
ax.set_title("Concordância com a WER (Spearman, n = 10 sínteses)\n+1 = a métrica ordena igual à WER",
             color=TXT, fontsize=10, loc="left")
fig.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "spearman_metricas_vs_wer.png"), dpi=160)

# 3) Espectrogramas original / saída do VAD / síntese de referência
if len(sys.argv) > 2:
    import librosa
    import soundfile as sf
    pasta = sys.argv[2]
    arqs = [("original_resampled.wav", "Original (8 kHz)"), ("original_resampled_vad.wav", "Saída do VAD"),
            ("synth_frames-200_P-32_pitch-025.wav", "Síntese LPC (quadro 200, P 32, pitch_lim 25)")]
    fig, axs = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for ax, (a, t) in zip(axs, arqs):
        y, fs = sf.read(os.path.join(pasta, a))
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=80)), ref=np.max)
        ext = [0, len(y) / fs, 0, fs / 2]
        ax.imshow(S, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=-80, vmax=0)
        ax.set_title(t, loc="left", fontsize=10, color=TXT)
        ax.set_ylabel("Hz")
    axs[-1].set_xlabel("tempo (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "espectrogramas.png"), dpi=130)
print("figuras em", FIG)
