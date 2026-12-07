"""Experimento 1: transcreve as sínteses com Whisper small e large-v3-turbo (GPU se disponível) e compara com o Parakeet.

Saída: 3-ProjetoFinal/resultados/transcricoes_whisper-*.json e wer_por_asr.json. Ambiente: .venv do repositório (transformers + torch).
"""
import json, os, re, unicodedata, time
import numpy as np, librosa, torch
from transformers import pipeline
from scipy.stats import spearmanr

from sintese_lpc import AUDIOS, PROJ
PASTA = str(AUDIOS / 'sinteses_EC9')
SAIDA = str(PROJ / 'resultados')
REF = ('O lance está no ar. É só você gritar. Bem alto, alto. Mas se prepare, prepare. '
       'Porque nada no mundo é de graça. Você pode até ter medo. Mas ande, caminhe. E só não pare, não pare.')

def normalizar(t):
    t = unicodedata.normalize('NFKD', t.lower()); t = ''.join(c for c in t if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9 ]', ' ', t).split()
def wer(r, h):
    r, h = normalizar(r), normalizar(h); d = np.zeros((len(r)+1, len(h)+1), int)
    d[:,0], d[0,:] = range(len(r)+1), range(len(h)+1)
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return d[-1,-1]/len(r)

parakeet = json.load(open(os.path.join(PASTA, 'transcricoes.json')))
arquivos = list(parakeet)
audios = {a: librosa.load(os.path.join(PASTA, a), sr=16000)[0] for a in arquivos}
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
res = {'parakeet': {a: wer(REF, t) for a, t in parakeet.items()}}
for modelo in ['openai/whisper-small', 'openai/whisper-large-v3-turbo']:
    t0 = time.time()
    asr = pipeline('automatic-speech-recognition', model=modelo, device=dev, dtype=torch.float16 if dev=='cuda' else torch.float32)
    trans = {}
    for a in arquivos:
        x = audios[a] / max(1e-9, np.max(np.abs(audios[a])))   # normaliza o pico (as sínteses passam de ±1)
        out = asr({'raw': x.astype(np.float32), 'sampling_rate': 16000},
                  generate_kwargs={'language': 'portuguese', 'task': 'transcribe'})
        trans[a] = out['text'].strip()
    nome = modelo.split('/')[-1]
    json.dump(trans, open(os.path.join(SAIDA, f'transcricoes_{nome}.json'), 'w'), ensure_ascii=False, indent=2)
    res[nome] = {a: wer(REF, t) for a, t in trans.items()}
    print(f'== {nome} ({time.time()-t0:.0f} s, {dev})')
    for a in arquivos: print(f'  {a:38s} {100*res[nome][a]:5.1f}% | {trans[a]}')
    del asr; torch.cuda.empty_cache()

print('\nWER (%)'.ljust(42), '  '.join(f'{m[:14]:>14s}' for m in res))
for a in arquivos: print(f'{a:40s}', '  '.join(f'{100*res[m][a]:14.1f}' for m in res))
s = [a for a in arquivos if a.startswith('synth')]
ms = list(res)
for i in range(len(ms)):
    for j in range(i+1, len(ms)):
        r, p = spearmanr([res[ms[i]][a] for a in s], [res[ms[j]][a] for a in s])
        print(f'Spearman (10 sínteses) {ms[i]} x {ms[j]}: rho={r:+.2f} (p={p:.2f})')
json.dump(res, open(os.path.join(SAIDA, 'wer_por_asr.json'), 'w'), indent=2)
