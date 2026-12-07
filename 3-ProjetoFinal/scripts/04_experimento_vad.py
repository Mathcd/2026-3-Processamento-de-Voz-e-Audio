"""Experimento 2: alinha as gravações simultâneas (celular × microfone do laboratório), aplica o VAD híbrido do EC9 e o Silero VAD,
sintetiza (referência 200/32/25) e salva os áudios, as máscaras e a concordância entre VADs.

Saída: 3-ProjetoFinal/experimento_vad/. Ambiente: .venv do repositório (requer silero-vad).
"""
import os, json, numpy as np, librosa, soundfile as sf, torch
import scipy.signal as signal
from sintese_lpc import AUDIOS, PROJ, zcr, ltp, LevinsonDurbinRecursion
from scipy.signal import correlate as sp_correlate
OUT = str(PROJ / 'experimento_vad'); os.makedirs(OUT, exist_ok=True)
fs = 8000; FRAME = 0.025; P = 32; PITCH_LIM = 25; SEED = 0; MAX_LIM, ZCR_LIM = 0.012, 0.32

def carregar(nome):
    x, _ = librosa.load(AUDIOS / nome, sr=44100)
    x = librosa.resample(x, orig_sr=44100, target_sr=fs)
    return x - np.mean(x)
cel, lab = carregar('matheus_celular.wav'), carregar('matheus.wav')

# --- alinhamento: envoltória (grosso) + refinamento por correlação da envoltória fina
def env(x, w):
    return np.convolve(np.abs(x), np.ones(w)/w, 'same')
ea, eb = env(cel, 80), env(lab, 80)
ea, eb = (ea-ea.mean())/ea.std(), (eb-eb.mean())/eb.std()
c = sp_correlate(eb, ea, 'full', method='fft'); lag = int(np.argmax(c) - (len(ea)-1))   # lab[n] ~ cel[n - lag]
fa, fb = env(cel, 16), env(lab, 16)
fa, fb = (fa-fa.mean())/fa.std(), (fb-fb.mean())/fb.std()
cf = sp_correlate(fb, fa, 'full', method='fft'); centro = len(fa)-1
janela = np.arange(centro+lag-400, centro+lag+401)
lag = int(janela[np.argmax(cf[janela])] - centro)
if lag < 0:   # laboratório começa depois -> corta o início do celular
    cel_al, lab_al = cel[-lag:], lab
else:
    cel_al, lab_al = cel, lab[lag:]
L = min(len(cel_al), len(lab_al)); cel_al, lab_al = cel_al[:L], lab_al[:L]
r_env = np.corrcoef(env(cel_al, 80), env(lab_al, 80))[0,1]
print(f'defasagem: {lag/fs:+.4f} s ({lag} amostras) | duração alinhada {L/fs:.2f} s | correlação das envoltórias {r_env:.3f}')

# --- Silero VAD
from silero_vad import load_silero_vad, get_speech_timestamps
modelo_vad = load_silero_vad()
def silero_segmentos(x):
    return get_speech_timestamps(torch.tensor(x, dtype=torch.float32), modelo_vad, sampling_rate=fs)

# nivelamento: mesmo RMS de fala (trechos marcados como fala pelo Silero em cada gravação)
def rms_fala(x):
    seg = silero_segmentos(x); idx = np.concatenate([np.arange(s['start'], s['end']) for s in seg])
    return np.sqrt(np.mean(x[idx]**2))
lab_al = lab_al * rms_fala(cel_al) / rms_fala(lab_al)
ruido = lambda x: 20*np.log10(np.sqrt(np.mean(x[:int(0.5*fs)]**2))+1e-12)
print(f'nível do trecho inicial (0–0,5 s, sem fala) após nivelar: celular {ruido(cel_al):.1f} dBFS | laboratório {ruido(lab_al):.1f} dBFS')

N = int(FRAME*fs); hop = N//2; nw = int(2*L/N - 1); win = np.hanning(N)
def mascara_hibrida(x):
    m = np.zeros(nw)
    for ii in range(nw):
        f = x[ii*hop:ii*hop+N]*win
        m[ii] = 1 if (np.sum(f**2) > MAX_LIM or zcr(f) > ZCR_LIM) else 0
    return m
def mascara_silero(x):
    m = np.zeros(nw); centros = np.arange(nw)*hop + N/2
    for s in silero_segmentos(x):
        m[(centros >= s['start']) & (centros < s['end'])] = 1
    return m

def sintetizar_com_mascara(x, mask):
    rng = np.random.default_rng(SEED); z = np.zeros(len(x)); z_vad = np.zeros(len(x)); nv = 0
    for ii in range(nw):
        if mask[ii] != 1: continue
        f = x[ii*hop:ii*hop+N]*win
        z_vad[ii*hop:ii*hop+N] += f
        r = np.correlate(f, f, 'full')[N-1:N+P+1]
        if r[0] <= 0: continue
        a = LevinsonDurbinRecursion(r[0:P+2]).solve(); g = np.sum(a*r[0:P+1])**0.5
        e = signal.lfilter(a, 1, f); M, B = ltp(e)
        if M > PITCH_LIM:
            s_ext = np.zeros(3*N); s_ext[0:3*N:int(M)] = 1; nv += 1
        else:
            s_ext = rng.normal(0, 1, 3*N); s_ext = s_ext/np.max(np.abs(s_ext))
        s = signal.lfilter([g, 0], a, s_ext)
        z[ii*hop:ii*hop+N] += s[N:2*N]*win
    return z, z_vad, nv

masks = {}
arquivos = {}
sf.write(f'{OUT}/celular_original.wav', cel_al, fs, subtype='FLOAT'); arquivos['celular_original'] = 'celular_original.wav'
sf.write(f'{OUT}/laboratorio_original.wav', lab_al, fs, subtype='FLOAT'); arquivos['laboratorio_original'] = 'laboratorio_original.wav'
for grav, x in [('celular', cel_al), ('laboratorio', lab_al)]:
    for nome_vad, fm in [('hibrido', mascara_hibrida), ('silero', mascara_silero)]:
        m = fm(x); masks[f'{grav}_{nome_vad}'] = m
        z, z_vad, nv = sintetizar_com_mascara(x, m)
        for tipo, sig in [('vad', z_vad), ('sintese', z)]:
            k = f'{grav}_{nome_vad}_{tipo}'; sf.write(f'{OUT}/{k}.wav', sig, fs, subtype='FLOAT'); arquivos[k] = f'{k}.wav'
        print(f'{grav:12s} {nome_vad:8s}: {100*m.mean():5.1f}% dos frames como fala | {100*nv/max(m.sum(),1):.0f}% dos ativos sintetizados como vozeados')

# concordância das máscaras com o Silero no celular (pseudo-verdade)
ref = masks['celular_silero']
def stats(m):
    tp = np.sum((m==1)&(ref==1)); fp = np.sum((m==1)&(ref==0)); fn = np.sum((m==0)&(ref==1)); tn = np.sum((m==0)&(ref==0))
    return dict(acuracia=(tp+tn)/len(m), precisao=tp/max(tp+fp,1), revocacao=tp/max(tp+fn,1), falsos_positivos=int(fp), falsos_negativos=int(fn))
conc = {k: stats(m) for k, m in masks.items()}
print('\nConcordância de cada VAD com o Silero no celular (referência aproximada):')
for k, v in conc.items(): print(f'  {k:22s} acurácia {v["acuracia"]:.3f} | precisão {v["precisao"]:.3f} | revocação {v["revocacao"]:.3f} | FP {v["falsos_positivos"]} | FN {v["falsos_negativos"]}')
np.savez(f'{OUT}/mascaras_vad.npz', **masks)
json.dump({'defasagem_s': lag/fs, 'concordancia_vs_silero_celular': conc, 'arquivos': arquivos}, open(f'{OUT}/resumo_vad.json','w'), indent=2, ensure_ascii=False)
