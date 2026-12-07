"""
metricas.py — Métricas objetivas para avaliar a voz sintetizada por LPC (EC9 / Aula 20).

Projeto final EEI-303 (Tema 3). Consome uma pasta com:
    original_resampled.wav                      (referência: voz original a 8 kHz, média removida)
    original_resampled_vad.wav                  (saída do VAD — ATENÇÃO: no zip de 19/11 é inválido,
                                                 é byte a byte igual a synth_frames-200_P-64_pitch-025.wav)
    synth_frames-{N}_P-{PP}_pitch-{LLL}.wav     (sínteses)
    transcricoes.json                           (opcional: transcrições ASR por arquivo)

Métricas implementadas
  Com referência (intrusivas)
    - snr_segmental     SNR segmental (dB) — forma de onda; esperado ser ruim em vocoder paramétrico
    - lsd               distância log-espectral (dB)
    - mcd               distorção mel-cepstral aproximada (dB) — banco mel + log + DCT (não é o mcep do SPTK)
    - pesq_nb           PESQ narrowband (ITU-T P.862 / P.862.1, MOS-LQO) — requer o pacote `pesq`
    - stoi / estoi      (E)STOI — requer o pacote `pystoi`
    - wer               WER entre a letra (referência textual) e a transcrição ASR, com normalização
  Sem referência (não intrusivas)
    - dnsmos            DNSMOS P.835 (SIG/BAK/OVRL) e P.808 — modelos ONNX da Microsoft, roda offline
                        depois de baixados (requer onnxruntime). UTMOS/NISQA: ver PLANO.md.

Uso rápido
    python metricas.py <pasta_sinteses> [--saida tabela.csv] [--whisper small]

Dependências: numpy, scipy, soundfile, librosa, pandas; opcionais: pesq, pystoi, jiwer, faster-whisper.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import string
import unicodedata
from glob import glob

import numpy as np
import scipy.fft
import scipy.signal as sps
import soundfile as sf

FS_PADRAO = 8000

# Letra cantada/falada em matheus_celular.wav (37 palavras)
LETRA = (
    "O lance está no ar. É só você gritar. Bem alto, alto. "
    "Mas se prepare, prepare, porque nada no mundo é de graça. "
    "Você pode até ter medo. Mas ande, caminhe. E só não pare, não pare."
)

PADRAO_NOME = re.compile(r"synth_frames-(\d+)_P-(\d+)_pitch-(\d+)\.wav$")


# ----------------------------------------------------------------------------
# E/S de áudio
# ----------------------------------------------------------------------------
def carregar(caminho: str, fs: int = FS_PADRAO) -> np.ndarray:
    """Lê um wav mono como float64 e reamostra para `fs` se necessário."""
    x, fs_arq = sf.read(caminho, dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs_arq != fs:
        import librosa

        x = librosa.resample(x, orig_sr=fs_arq, target_sr=fs)
    return x


def alinhar(ref: np.ndarray, deg: np.ndarray, fs: int = FS_PADRAO, max_atraso_s: float = 0.1):
    """
    Estima o atraso de `deg` em relação a `ref` pela correlação cruzada dos envelopes de energia
    (robusto quando a fase da excitação difere, caso da síntese LPC) e devolve os dois sinais
    alinhados e com o mesmo comprimento, mais o atraso em amostras.
    No EC9 o atraso esperado é 0 (mesma grade de quadros e filtro sem atraso), mas a função
    protege contra sínteses geradas por outro código.
    """
    hop = 40  # 5 ms a 8 kHz
    def env(x):
        n = len(x) // hop
        return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))
    e_r, e_d = env(ref), env(deg)
    n = min(len(e_r), len(e_d))
    e_r, e_d = e_r[:n] - e_r[:n].mean(), e_d[:n] - e_d[:n].mean()
    max_lag = int(max_atraso_s * fs / hop)
    c = sps.correlate(e_d, e_r, mode="full")
    lags = np.arange(-n + 1, n)
    m = np.abs(lags) <= max_lag
    atraso = int(lags[m][np.argmax(c[m])]) * hop
    if atraso > 0:
        deg = deg[atraso:]
    elif atraso < 0:
        ref = ref[-atraso:]
    L = min(len(ref), len(deg))
    return ref[:L], deg[:L], atraso


def _quadros(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    k = 1 + (len(x) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(k)[:, None]
    return x[idx]


def quadros_ativos(ref: np.ndarray, n: int, hop: int, limiar_db: float = 40.0) -> np.ndarray:
    """Máscara de quadros da referência com energia a menos de `limiar_db` dB do quadro mais forte."""
    e = np.sum(_quadros(ref, n, hop) ** 2, axis=1) + 1e-20
    e_db = 10 * np.log10(e)
    return e_db > (e_db.max() - limiar_db)


# ----------------------------------------------------------------------------
# Métricas com referência (sinal)
# ----------------------------------------------------------------------------
def snr_segmental(ref, deg, fs=FS_PADRAO, quadro_ms=20.0, lim=(-10.0, 35.0), so_ativos=True):
    """SNR segmental (dB): média, por quadro, de 10log10(||s||²/||s - ŝ||²), limitada a [-10, 35] dB
    (Quackenbush, Barnwell & Clements, 1988). Mede fidelidade de FORMA DE ONDA."""
    n = int(quadro_ms * fs / 1000)
    S, D = _quadros(ref, n, n), _quadros(deg, n, n)
    snr = 10 * np.log10((np.sum(S**2, 1) + 1e-20) / (np.sum((S - D) ** 2, 1) + 1e-20))
    snr = np.clip(snr, *lim)
    if so_ativos:
        snr = snr[quadros_ativos(ref, n, n)]
    return float(np.mean(snr))


def _espectro_potencia(x, n_fft, hop):
    w = np.hanning(n_fft)
    X = np.fft.rfft(_quadros(x, n_fft, hop) * w, axis=1)
    return np.abs(X) ** 2


def lsd(ref, deg, fs=FS_PADRAO, n_fft=256, hop=128, normalizar_nivel=True, so_ativos=True):
    """Distância log-espectral (dB): média sobre quadros de sqrt(mean_f (10log10 P_ref - 10log10 P_deg)²).
    Com normalizar_nivel=True os dois sinais são ajustados para a mesma energia total antes,
    para não penalizar diferença de ganho global (a síntese do EC9 não preserva o nível)."""
    if normalizar_nivel:
        deg = deg * np.sqrt(np.sum(ref**2) / (np.sum(deg**2) + 1e-20))
    eps = 1e-10
    Pr = 10 * np.log10(_espectro_potencia(ref, n_fft, hop) + eps)
    Pd = 10 * np.log10(_espectro_potencia(deg, n_fft, hop) + eps)
    d = np.sqrt(np.mean((Pr - Pd) ** 2, axis=1))
    if so_ativos:
        d = d[quadros_ativos(ref, n_fft, hop)]
    return float(np.mean(d))


def mel_cepstro(x, fs=FS_PADRAO, n_fft=512, win=200, hop=80, n_mels=24, n_ceps=25, piso=1e-8):
    """Coeficientes mel-cepstrais c0..c_{n_ceps-1}: espectro de potência (janela de 25 ms, FFT de 512),
    banco de 24 filtros mel (0–4 kHz), log natural da AMPLITUDE (0,5·log da potência, como no cepstro
    de Kubichek) e DCT-II ortonormal. `piso` evita log(0) em trechos de silêncio digital."""
    import librosa

    S = np.abs(librosa.stft(x, n_fft=n_fft, win_length=win, hop_length=hop, window="hann",
                            center=False)) ** 2
    fb = librosa.filters.mel(sr=fs, n_fft=n_fft, n_mels=n_mels, fmin=0, fmax=fs / 2)
    M = 0.5 * np.log(fb @ S + piso)
    n_ceps = min(n_ceps, n_mels)
    return scipy.fft.dct(M, type=2, axis=0, norm="ortho")[:n_ceps].T  # (quadros, n_ceps)


def mcd(ref, deg, fs=FS_PADRAO, n_ceps=23, usar_dtw=False, so_ativos=True):
    """Distorção mel-cepstral (dB), Kubichek (1993):
        MCD = (10/ln10) * sqrt(2 * sum_{d=1}^{D} (c_d - c'_d)²), média sobre quadros; c0 (energia) excluído.
    Aproximação: mel-cepstro via banco mel + DCT (não mcep/SPTK), então os valores absolutos não são
    diretamente comparáveis com artigos de TTS; servem para comparar configurações entre si.
    No EC9 os sinais já estão alinhados quadro a quadro, então DTW é opcional."""
    hop, n_mels, limiar_db = 80, 24, 40.0
    C_r = mel_cepstro(ref, fs, hop=hop, n_mels=n_mels, n_ceps=n_ceps + 1)
    C_d = mel_cepstro(deg, fs, hop=hop, n_mels=n_mels, n_ceps=n_ceps + 1)
    # quadros ativos da referência pelo c0 (energia log média): até `limiar_db` abaixo do máximo
    c0 = C_r[:, 0]
    ativos_r = c0 > c0.max() - 0.5 * np.log(10 ** (limiar_db / 10)) * np.sqrt(n_mels)
    C_r, C_d = C_r[:, 1:], C_d[:, 1:]
    if usar_dtw:
        import librosa

        _, wp = librosa.sequence.dtw(C_r.T, C_d.T, metric="euclidean")
        wp = wp[::-1]
        C_r, C_d = C_r[wp[:, 0]], C_d[wp[:, 1]]
        ativos = np.ones(len(C_r), bool)
    else:
        n = min(len(C_r), len(C_d))
        C_r, C_d = C_r[:n], C_d[:n]
        ativos = ativos_r[:n] if so_ativos else np.ones(n, bool)
    d = (10 / np.log(10)) * np.sqrt(2 * np.sum((C_r - C_d) ** 2, axis=1))
    return float(np.mean(d[ativos]))


def pesq_nb(ref, deg, fs=FS_PADRAO):
    """PESQ narrowband (ITU-T P.862 com mapeamento P.862.1 → MOS-LQO, faixa ~1,0–4,5).
    Só admite fs = 8 kHz (nb) ou 16 kHz (nb/wb). Devolve NaN se o pacote não existir ou falhar."""
    try:
        from pesq import pesq
    except ImportError:
        return float("nan")
    try:
        return float(pesq(fs, ref.astype(np.float64), deg.astype(np.float64), "nb"))
    except Exception as e:  # ex.: NoUtterancesError
        print(f"[pesq] falhou: {e}")
        return float("nan")


def stoi(ref, deg, fs=FS_PADRAO, estendido=False):
    """STOI (Taal et al., 2011) ou ESTOI (Jensen & Taal, 2016) via pystoi (reamostra para 10 kHz
    internamente e descarta quadros silenciosos da referência). Exige sinais alinhados."""
    try:
        from pystoi import stoi as _stoi
    except ImportError:
        return float("nan")
    return float(_stoi(ref, deg, fs, extended=estendido))


# ----------------------------------------------------------------------------
# Sem referência: DNSMOS (Reddy, Gopal & Cutler, ICASSP 2021) — adaptado de dnsmos_local.py (MIT)
# https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS
# Modelos: DNSMOS/sig_bak_ovr.onnx (P.835: SIG/BAK/OVRL) e DNSMOS/model_v8.onnx (P.808).
# ----------------------------------------------------------------------------
URL_DNSMOS = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/"
_DNSMOS_SESS = {}


def baixar_dnsmos(pasta: str) -> None:
    """Baixa os dois modelos ONNX do DNSMOS (~1,4 MB no total) para `pasta`."""
    import urllib.request

    os.makedirs(pasta, exist_ok=True)
    for f in ("sig_bak_ovr.onnx", "model_v8.onnx"):
        destino = os.path.join(pasta, f)
        if not os.path.exists(destino):
            urllib.request.urlretrieve(URL_DNSMOS + f, destino)


def dnsmos(x: np.ndarray, fs: int = FS_PADRAO, pasta_modelos: str | None = None) -> dict:
    """DNSMOS P.835 (SIG, BAK, OVRL) e P.808 MOS, SEM referência. O modelo trabalha a 16 kHz:
    o sinal de 8 kHz é reamostrado (não há conteúdo acima de 4 kHz, o que por si só reduz as notas —
    compare configurações entre si e com o original a 8 kHz, não com valores absolutos da literatura).
    Janelas de 9,01 s com passo de 1 s, média das janelas. Requer onnxruntime."""
    import librosa
    import onnxruntime as ort

    pasta_modelos = pasta_modelos or os.environ.get("DNSMOS_DIR", os.path.join(os.path.dirname(__file__), "modelos_dnsmos"))
    if pasta_modelos not in _DNSMOS_SESS:
        baixar_dnsmos(pasta_modelos)
        _DNSMOS_SESS[pasta_modelos] = (
            ort.InferenceSession(os.path.join(pasta_modelos, "sig_bak_ovr.onnx")),
            ort.InferenceSession(os.path.join(pasta_modelos, "model_v8.onnx")),
        )
    sess, sess808 = _DNSMOS_SESS[pasta_modelos]
    sr, L = 16000, 9.01
    a = librosa.resample(x, orig_sr=fs, target_sr=sr) if fs != sr else x
    while len(a) < int(L * sr):
        a = np.append(a, a)
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    res = {"DNSMOS_SIG": [], "DNSMOS_BAK": [], "DNSMOS_OVRL": [], "DNSMOS_P808": []}
    for i in range(int(np.floor(len(a) / sr) - L) + 1):
        seg = a[i * sr: int((i + L) * sr)]
        if len(seg) < int(L * sr):
            continue
        mel = librosa.feature.melspectrogram(y=seg[:-160], sr=sr, n_fft=321, hop_length=160, n_mels=120)
        mel = ((librosa.power_to_db(mel, ref=np.max) + 40) / 40).T
        p808 = sess808.run(None, {"input_1": mel[None].astype("float32")})[0][0][0]
        sig, bak, ovr = sess.run(None, {"input_1": seg[None].astype("float32")})[0][0]
        res["DNSMOS_SIG"].append(p_sig(sig))
        res["DNSMOS_BAK"].append(p_bak(bak))
        res["DNSMOS_OVRL"].append(p_ovr(ovr))
        res["DNSMOS_P808"].append(p808)
    return {k: float(np.mean(v)) for k, v in res.items()}


# ----------------------------------------------------------------------------
# WER
# ----------------------------------------------------------------------------
def normalizar_texto(s: str, remover_acentos: bool = False) -> list[str]:
    """Minúsculas, remove pontuação, colapsa espaços. Mantém acentos por padrão (é/e são palavras
    diferentes em português); use remover_acentos=True para uma WER mais tolerante."""
    s = unicodedata.normalize("NFC", s).lower()
    s = s.translate(str.maketrans({c: " " for c in string.punctuation + "“”‘’«»…–—"}))
    if remover_acentos:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return s.split()


def _levenshtein_ops(r: list[str], h: list[str]):
    """Distância de edição em palavras; devolve (S, D, I)."""
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), dtype=int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, S, De, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            S += r[i - 1] != h[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            De += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, De, I


def wer(referencia: str, hipotese: str, remover_acentos: bool = False, detalhado: bool = False):
    """WER = (S + D + I) / N, após normalização de texto."""
    r = normalizar_texto(referencia, remover_acentos)
    h = normalizar_texto(hipotese, remover_acentos)
    S, D, I = _levenshtein_ops(r, h)
    w = (S + D + I) / max(len(r), 1)
    if detalhado:
        return {"wer": w, "S": S, "D": D, "I": I, "N": len(r)}
    return w


# ----------------------------------------------------------------------------
# VAD do EC9 (para regenerar a saída do VAD a partir de original_resampled.wav)
# ----------------------------------------------------------------------------
def vad_ec9(x: np.ndarray, frame_size: int = 200, max_lim: float = 0.012, zcr_lim: float = 0.32):
    """Reproduz o VAD híbrido energia+ZCR do EC9 (janela de Hanning, 50% de sobreposição, overlap-add).
    Devolve (sinal_vad, mascara_por_quadro)."""
    hop = frame_size // 2
    n_win = int(2 * len(x) / frame_size - 1)
    w = np.hanning(frame_size)
    z = np.zeros(len(x))
    ativo = np.zeros(n_win, bool)
    for ii in range(n_win):
        q = x[ii * hop: ii * hop + frame_size] * w
        energia = np.sum(q**2)
        zcr = np.sum(np.abs(np.diff(np.signbit(q)))) / len(q)
        if energia > max_lim or zcr > zcr_lim:
            ativo[ii] = True
            z[ii * hop: ii * hop + frame_size] += q
    return z, ativo


# ----------------------------------------------------------------------------
# ASR (opcional)
# ----------------------------------------------------------------------------
def transcrever_whisper(arquivos: list[str], modelo: str = "small", dispositivo: str = "cpu",
                        compute_type: str = "int8") -> dict[str, str]:
    """Transcreve com faster-whisper (Whisper, Radford et al. 2023), idioma pt, beam 5, sem
    condicionamento no texto anterior e sem filtro VAD interno (para não 'consertar' o sinal)."""
    from faster_whisper import WhisperModel

    m = WhisperModel(modelo, device=dispositivo, compute_type=compute_type)
    saida = {}
    for a in arquivos:
        # passa o sinal já reamostrado para 16 kHz (evita depender do decodificador PyAV)
        x16 = carregar(a, 16000).astype(np.float32)
        segs, _ = m.transcribe(x16, language="pt", beam_size=5, vad_filter=False,
                               condition_on_previous_text=False, temperature=0.0)
        saida[os.path.basename(a)] = " ".join(s.text.strip() for s in segs)
    return saida


def _ler_transcricoes(caminho: str) -> dict[str, dict[str, str]]:
    """Aceita {arquivo: texto} ou {arquivo: {modelo: texto}} ou {modelo: {arquivo: texto}}.
    Devolve {modelo: {arquivo: texto}}."""
    with open(caminho, encoding="utf-8") as f:
        dados = json.load(f)
    if all(isinstance(v, str) for v in dados.values()):
        return {"parakeet": dados}
    chaves_wav = [k for k in dados if k.endswith(".wav")]
    if chaves_wav:  # {arquivo: {modelo: texto}}
        out: dict[str, dict[str, str]] = {}
        for arq, d in dados.items():
            for mod, txt in d.items():
                if isinstance(txt, str):
                    out.setdefault(mod, {})[arq] = txt
        return out
    return {mod: d for mod, d in dados.items() if isinstance(d, dict)}


# ----------------------------------------------------------------------------
# Avaliação da pasta
# ----------------------------------------------------------------------------
def metricas_sinal(ref, deg, fs=FS_PADRAO, max_atraso_s: float = 0.0) -> dict:
    """Todas as métricas de sinal. max_atraso_s=0 (padrão) não desloca os sinais: no EC9 a síntese
    usa a mesma grade de quadros da referência, então o atraso é 0 por construção (testado: a busca
    por envelope chegou a estimar ±40 amostras espúrias em sínteses com excitação de fase diferente).
    Use max_atraso_s>0 só para sínteses geradas por outro código."""
    ref, deg, atraso = alinhar(ref, deg, fs, max_atraso_s)
    clip = int(np.sum(np.abs(deg) >= 0.9999))
    return {
        "atraso_amostras": atraso,
        "amostras_saturadas": clip,
        "nivel_rel_dB": 10 * np.log10(np.sum(deg**2) / np.sum(ref**2)),
        "segSNR_dB": snr_segmental(ref, deg, fs),
        "LSD_dB": lsd(ref, deg, fs),
        "MCD_dB": mcd(ref, deg, fs),
        "PESQ_NB": pesq_nb(ref, deg, fs),
        "STOI": stoi(ref, deg, fs),
        "ESTOI": stoi(ref, deg, fs, estendido=True),
    }


def avaliar_pasta(pasta: str, referencia: str = "original_resampled.wav", transcricoes: str | dict | None = None,
                  texto_ref: str = LETRA, vad_valido: bool | None = None, fs: int = FS_PADRAO,
                  ref_vad: str | None = None, max_atraso_s: float = 0.0,
                  usar_dnsmos: bool = False, pasta_modelos_dnsmos: str | None = None):
    """
    Calcula todas as métricas para cada wav da pasta e devolve um pandas.DataFrame.

    - referencia: arquivo de referência de sinal (padrão: original_resampled.wav).
    - ref_vad: se dado (ex.: 'original_resampled_vad.wav' ou um caminho), calcula também as métricas
      de sinal contra a SAÍDA DO VAD (colunas com sufixo _vsVAD) — isola o erro da síntese do erro do VAD.
    - transcricoes: caminho de transcricoes.json ou dict {modelo: {arquivo: texto}}; gera colunas WER_<modelo>.
    - vad_valido: se False, marca original_resampled_vad.wav como inválido (zip de 19/11).
      Se None, detecta automaticamente comparando com as sínteses (arquivo idêntico a uma síntese ⇒ inválido).
    """
    import pandas as pd

    ref = carregar(os.path.join(pasta, referencia), fs)
    arquivos = sorted(glob(os.path.join(pasta, "*.wav")))
    arquivos = [a for a in arquivos if sf.info(a).samplerate == fs or "synth" in a or "original" in a]

    caminho_vad = os.path.join(pasta, "original_resampled_vad.wav")
    if vad_valido is None and os.path.exists(caminho_vad):
        x_vad = carregar(caminho_vad, fs)
        vad_valido = not any(
            np.array_equal(x_vad, carregar(a, fs)) for a in arquivos if PADRAO_NOME.search(a)
        )

    zref_vad = None
    if ref_vad is not None:
        p = ref_vad if os.path.isabs(ref_vad) else os.path.join(pasta, ref_vad)
        zref_vad = carregar(p, fs)

    if isinstance(transcricoes, str):
        transcricoes = _ler_transcricoes(transcricoes) if os.path.exists(transcricoes) else None
    elif transcricoes is None and os.path.exists(os.path.join(pasta, "transcricoes.json")):
        transcricoes = _ler_transcricoes(os.path.join(pasta, "transcricoes.json"))

    linhas = []
    for a in arquivos:
        nome = os.path.basename(a)
        if nome == "matheus_celular.wav":
            continue
        m = PADRAO_NOME.search(nome)
        linha = {
            "arquivo": nome,
            "frame": int(m.group(1)) if m else None,
            "P": int(m.group(2)) if m else None,
            "pitch_lim": int(m.group(3)) if m else None,
            "valido": not (nome == "original_resampled_vad.wav" and vad_valido is False),
        }
        x = carregar(a, fs)
        linha.update(metricas_sinal(ref, x, fs, max_atraso_s))
        if usar_dnsmos:
            linha.update(dnsmos(x, fs, pasta_modelos_dnsmos))
        if zref_vad is not None:
            for k, v in metricas_sinal(zref_vad, x, fs, max_atraso_s).items():
                if k not in ("amostras_saturadas", "atraso_amostras"):
                    linha[f"{k}_vsVAD"] = v
        if transcricoes:
            for modelo, d in transcricoes.items():
                if nome in d:
                    linha[f"WER_{modelo}"] = wer(texto_ref, d[nome])
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pasta")
    ap.add_argument("--saida", default=None, help="CSV de saída")
    ap.add_argument("--transcricoes", default=None, help="transcricoes.json (padrão: <pasta>/transcricoes.json)")
    ap.add_argument("--ref-vad", default=None, help="wav da saída do VAD para métricas _vsVAD")
    ap.add_argument("--dnsmos", default=None, metavar="PASTA_MODELOS",
                    help="calcula DNSMOS (sem referência); baixa os .onnx para esta pasta se faltarem")
    args = ap.parse_args()
    import pandas as pd

    df = avaliar_pasta(args.pasta, transcricoes=args.transcricoes, ref_vad=args.ref_vad,
                       usar_dnsmos=args.dnsmos is not None, pasta_modelos_dnsmos=args.dnsmos)
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.precision", 3):
        print(df)
    if args.saida:
        df.to_csv(args.saida, index=False)
        print(f"Tabela salva em {args.saida}")


if __name__ == "__main__":
    main()
