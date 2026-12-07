"""Experimento 2: transcreve os áudios com Parakeet, Whisper large-v3-turbo e Whisper small e imprime a WER.

Saída: 3-ProjetoFinal/experimento_vad/transcricoes.json. Ambiente: .venv do repositório.
"""
import os, json, re, unicodedata, numpy as np, librosa, torch
from sintese_lpc import PROJ
OUT = str(PROJ / 'experimento_vad')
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
resumo = json.load(open(f'{OUT}/resumo_vad.json'))
nomes = list(resumo['arquivos'])
caminhos = [f"{OUT}/{resumo['arquivos'][k]}" for k in nomes]
trans = {}
import nemo.collections.asr as nemo_asr
m = nemo_asr.models.ASRModel.from_pretrained(model_name='nvidia/parakeet-tdt-0.6b-v3')
trans['parakeet'] = {k: o.text for k, o in zip(nomes, m.transcribe(caminhos))}
del m; torch.cuda.empty_cache()
from transformers import pipeline
asr = pipeline('automatic-speech-recognition', model='openai/whisper-large-v3-turbo', device='cuda', dtype=torch.float16)
trans['whisper-large-v3-turbo'] = {}
for k, c in zip(nomes, caminhos):
    x = librosa.load(c, sr=16000)[0]; x = x/max(1e-9, np.max(np.abs(x)))
    trans['whisper-large-v3-turbo'][k] = asr({'raw': x.astype(np.float32), 'sampling_rate': 16000},
                                             generate_kwargs={'language': 'portuguese', 'task': 'transcribe'})['text'].strip()
del asr; torch.cuda.empty_cache()
asr = pipeline('automatic-speech-recognition', model='openai/whisper-small', device='cuda', dtype=torch.float16)
trans['whisper-small'] = {}
for k, arq in resumo['arquivos'].items():
    x = librosa.load(f'{OUT}/{arq}', sr=16000)[0]; x = x/max(1e-9, np.max(np.abs(x)))
    trans['whisper-small'][k] = asr({'raw': x.astype(np.float32), 'sampling_rate': 16000},
                                    generate_kwargs={'language': 'portuguese', 'task': 'transcribe'})['text'].strip()
json.dump(trans, open(f'{OUT}/transcricoes.json', 'w'), ensure_ascii=False, indent=2)
print(f"{'arquivo':34s} {'Parakeet':>9s} {'Whisper':>9s}")
for k in nomes:
    print(f"{k:34s} {100*wer(REF, trans['parakeet'][k]):8.1f}% {100*wer(REF, trans['whisper-large-v3-turbo'][k]):8.1f}%")
print()
for k in nomes:
    for mo in trans:
        if wer(REF, trans[mo][k]) > 0: print(f'  [{mo}] {k}: {trans[mo][k]}')
