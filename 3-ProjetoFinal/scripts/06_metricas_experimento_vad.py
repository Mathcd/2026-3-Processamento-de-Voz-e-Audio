"""Experimento 2: PESQ-NB, STOI e ESTOI de cada áudio contra a gravação do celular (alinhada) como referência.

Saída: 3-ProjetoFinal/experimento_vad/metricas_vs_celular.json. Ambiente: venv do projeto (pesq, pystoi).
"""
import json
from pathlib import Path
import numpy as np, soundfile as sf
from pesq import pesq
from pystoi import stoi

E = Path(__file__).resolve().parents[1] / 'experimento_vad'; fs = 8000
nomes = list(json.load(open(E / 'resumo_vad.json'))['arquivos'])
ref, _ = sf.read(E / 'celular_original.wav')
linhas = []
print(f"{'arquivo (vs celular_original)':34s} {'PESQ-NB':>8s} {'STOI':>6s} {'ESTOI':>6s}")
for k in nomes:
    x, _ = sf.read(E / f'{k}.wav'); n = min(len(x), len(ref))
    xs = x[:n]/max(1e-9, np.max(np.abs(x[:n])))*0.9; rs = ref[:n]/np.max(np.abs(ref[:n]))*0.9   # normaliza o pico
    p = pesq(fs, rs, xs, 'nb'); s = stoi(rs, xs, fs, extended=False); es = stoi(rs, xs, fs, extended=True)
    linhas.append(dict(arquivo=k, pesq_nb=p, stoi=s, estoi=es))
    print(f'{k:34s} {p:8.2f} {s:6.3f} {es:6.3f}')
json.dump(linhas, open(E / 'metricas_vs_celular.json', 'w'), indent=2)
