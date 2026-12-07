"""Síntese LPC do EC9 (Aula 20) organizada em funções, usada pelos scripts do projeto final.

As funções zcr, LevinsonDurbinRecursion e ltp foram copiadas do notebook do EC9 (código do professor);
analisar/sintetizar reproduzem o pipeline do notebook (VAD híbrido -> LPC -> LTP -> excitação -> G/A(z) -> overlap-add)
com semente fixa para o ruído da excitação.
"""
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import scipy.signal as signal

RAIZ   = Path(__file__).resolve().parents[2]                     # raiz do repositório
AUDIOS = RAIZ / '2-ExerciciosComputacionais' / 'Audios'
PROJ   = RAIZ / '3-ProjetoFinal'

# No notebook, `from pylab import *` substitui o sum embutido pelo numpy.sum (usado em ltp);
# repetimos isso para reproduzir os resultados do notebook bit a bit.
sum = np.sum

MAX_LIM, ZCR_LIM = 0.012, 0.32                                   # limiares do VAD híbrido (EC9)
REFERENCIA = {'frame_dur': 0.025, 'P': 32, 'pitch_lim': 25}
VARIACOES  = {'frame_dur': [0.0125, 0.025, 0.050, 0.100], 'P': [8, 16, 32, 64], 'pitch_lim': [5, 25, 50, 100]}
SEMENTE    = 0
TEXTO_REFERENCIA = ('O lance está no ar. É só você gritar. Bem alto, alto. Mas se prepare, prepare. '
                    'Porque nada no mundo é de graça. Você pode até ter medo. Mas ande, caminhe. '
                    'E só não pare, não pare.')


def carregar_voz(nome, fs=8000):
    """Mesmo carregamento do EC9: lê a 44,1 kHz, reamostra para fs e remove a média."""
    x, _ = librosa.load(AUDIOS / nome, sr=44100)
    x = librosa.resample(x, orig_sr=44100, target_sr=fs)
    return x - np.mean(x)


# ----------------------------------------------------------------- código do professor (EC9)
def zcr(signal):
    # Conta quantas vezes o sinal muda de sinal (positivo/negativo)
    crossings = np.sum(np.abs(np.diff(np.signbit(signal))))
    return crossings / len(signal)


# Levinson Durbin algorithm from https://github.com/sdual/levinson-durbin
class LevinsonDurbinRecursion:
    """
    --------|---------------------
    R_k     | toeplitz_elements[k]
    --------|---------------------
    E_k     | extra_element
    --------|---------------------
    A_k     | solutions[k]
    --------|---------------------
    U_k     | extended_solution[k]
    --------|---------------------------
    V_k     | r_extended_solution[k]
    Reference: http://www.emptyloop.com/technotes/A%20tutorial%20on%20linear%20prediction%20and%20Levinson-Durbin.pdf
    """

    def __init__(self, toeplitz_elements):
        self.toeplitz_elements = toeplitz_elements
        self.lpc_dim = len(toeplitz_elements) - 2

    def solve(self):
        solutions, extra_ele = self.solve_size_one()
        final_solutions, _ = self.solve_recursively(solutions, extra_ele)
        return final_solutions

    def solve_size_one(self):
        solutions = np.array([1.0, - self.toeplitz_elements[1] / self.toeplitz_elements[0]])
        extra_element = self.toeplitz_elements[0] + self.toeplitz_elements[1] * solutions[1]
        return solutions, extra_element

    def solve_recursively(self, initial_solutions, initial_extra_ele):
        extra_element = initial_extra_ele
        solutions = initial_solutions
        for k in range(1, self.lpc_dim):
            lambda_value = self._calculate_lambda(k, solutions, extra_element)
            extended_solution = self._extend_solution(solutions)
            r_extended_solution = extended_solution[::-1]

            solutions = extended_solution + lambda_value * r_extended_solution
            extra_element = self._calculate_extra_element(extra_element, lambda_value)
        return solutions, extra_element

    def _extend_solution(self, previous_solution):
        return np.hstack((previous_solution, np.array([0.0])))

    def _calculate_extra_element(self, previous_extra_ele, lambda_value):
        return (1.0 - lambda_value**2) * previous_extra_ele

    def _calculate_lambda(self, k, solutions, extra_element):
        tmp_value = 0.0
        for j in range(0, k + 1):
            tmp_value += (- solutions[j] * self.toeplitz_elements[k + 1 - j])
        return tmp_value / extra_element


# Função para calcular o Pitch, adaptado do laboratório de codificação multimidia
def ltp(sp):
  n = len(sp)
  #Establish upper and lower pitch search limits
  pmin = 8
  pmax = min(160,n)
  sp2  = sp**2
  E    = np.zeros(pmax)
  for M in range(pmin,pmax):
    e_del = sp[0:n-M]
    e     = sp[M:n]
    e2    = sp2[M:n]
    E[M]  = sum((e_del*e)**2)/sum(e2);

  #Find M, the optimum pitch period
  M = np.argmax(E);
  #Find B, the pitch gain
  e_del = sp[0:n-M];
  e     = sp[M:n];
  e2    = sp2[M:n];
  B     = sum(e_del*e)/sum(e2);
  return M, B


# ----------------------------------------------------------------- pipeline em funções
def analisar(x, fs, frame_dur, P, max_lim=MAX_LIM, zcr_lim=ZCR_LIM):
    """Janelamento (Hanning, 50% de sobreposição), VAD híbrido, LPC (Levinson-Durbin) e pitch (LTP) por frame."""
    frame_size = int(frame_dur*fs)
    hop        = int(frame_size/2)
    n_windows  = int(2*len(x)/frame_size - 1)
    window     = np.hanning(frame_size)

    y_window  = np.zeros([n_windows, frame_size])
    energia   = np.zeros(n_windows)
    zcr_fr    = np.zeros(n_windows)
    audio_aux = np.zeros(n_windows)
    lpc       = np.zeros([n_windows, P+1])
    g_lpc     = np.zeros(n_windows)
    pitch     = np.zeros(n_windows)
    gain      = np.zeros(n_windows)
    z_vad     = np.zeros(len(x))

    for ii in range(n_windows):
        y_window[ii,:] = x[ii*hop:ii*hop+frame_size]*window
        energia[ii]    = np.sum(y_window[ii,:]**2)
        zcr_fr[ii]     = zcr(y_window[ii,:])
        # VAD híbrido: energia acima do limiar, ou ZCR acima do limiar (sons não vozeados)
        if energia[ii] > max_lim or zcr_fr[ii] > zcr_lim:
            audio_aux[ii] = 1
            z_vad[ii*hop:ii*hop+frame_size] += y_window[ii,:]
            # autocorrelação (lags 0..P+1) -> LPC por Levinson-Durbin -> ganho
            r = np.correlate(y_window[ii,:], y_window[ii,:], 'full')[frame_size-1:frame_size+P+1]
            lpc[ii,:] = LevinsonDurbinRecursion(r[0:P+2]).solve()
            g_lpc[ii] = np.sum(lpc[ii,:]*r[0:P+1])**0.5
            # erro de predição -> pitch (M) e ganho (B) pelo LTP
            e = signal.lfilter(lpc[ii,:], 1, y_window[ii,:])
            M, B = ltp(e)
            pitch[ii], gain[ii] = float(M), float(B)

    return {'frame_size': frame_size, 'hop': hop, 'n_windows': n_windows, 'audio_aux': audio_aux,
            'lpc': lpc, 'g_lpc': g_lpc, 'pitch': pitch, 'gain': gain, 'z_vad': z_vad}


def sintetizar(x, fs, frame_dur, P, pitch_lim, seed=SEMENTE):
    """Síntese LPC: excitação (trem de impulsos se pitch > pitch_lim, senão ruído branco) filtrada por G/A(z)."""
    an  = analisar(x, fs, frame_dur, P)
    rng = np.random.default_rng(seed)
    N, hop = an['frame_size'], an['hop']
    window = np.hanning(N)
    z = np.zeros(len(x))
    n_voz = n_surdo = 0

    for ii in range(an['n_windows']):
        if an['audio_aux'][ii] != 1:
            continue
        b, a = an['g_lpc'][ii], an['lpc'][ii,:]
        if an['pitch'][ii] > pitch_lim:                 # vozeado: trem de impulsos espaçados pelo pitch
            s_ext = np.zeros(3*N)
            s_ext[0:3*N:int(an['pitch'][ii])] = 1
            n_voz += 1
        else:                                           # não vozeado: ruído branco gaussiano
            s_ext = rng.normal(0, 1, 3*N)
            s_ext = s_ext/np.max(np.abs(s_ext))
            n_surdo += 1
        s = signal.lfilter([b, 0], a, s_ext)
        z[ii*hop:ii*hop+N] += s[N:2*N]*window           # sobreposição e soma (overlap-add)

    info = {'frames_ativos': n_voz + n_surdo,
            'pct_vozeados': 100*n_voz/max(n_voz + n_surdo, 1)}
    return z, info, an


def nome_arquivo(frame_dur, P, pitch_lim, fs=8000):
    return f'synth_frames-{int(frame_dur*fs)}_P-{P:02d}_pitch-{pitch_lim:03d}.wav'


def configuracoes():
    """Referência + uma variação por vez de cada parâmetro."""
    return [REFERENCIA] + [{**REFERENCIA, k: v} for k, valores in VARIACOES.items()
                           for v in valores if v != REFERENCIA[k]]


# ----------------------------------------------------------------- WER
def normalizar(texto):
    texto = unicodedata.normalize('NFKD', texto.lower())
    texto = ''.join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9 ]', ' ', texto).split()


def wer(referencia, hipotese):
    r, h = normalizar(referencia), normalizar(hipotese)
    d = np.zeros((len(r)+1, len(h)+1), dtype=int)
    d[:, 0], d[0, :] = np.arange(len(r)+1), np.arange(len(h)+1)
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i, j] = min(d[i-1, j]+1, d[i, j-1]+1, d[i-1, j-1] + (r[i-1] != h[j-1]))
    return d[len(r), len(h)]/len(r)
