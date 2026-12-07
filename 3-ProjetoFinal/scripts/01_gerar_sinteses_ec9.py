"""Experimento 1: gera as sínteses LPC (referência + uma variação por parâmetro) e transcreve com o Parakeet.

Saída: 2-ExerciciosComputacionais/Audios/sinteses_EC9/ (.wav em float, 8 kHz) + transcricoes.json (Parakeet).
Ambiente: .venv do repositório (requer nemo_toolkit[asr] para a transcrição).
Uso:  python 01_gerar_sinteses_ec9.py [--sem-asr]
"""
import argparse, json
import soundfile as sf
from sintese_lpc import AUDIOS, REFERENCIA, carregar_voz, analisar, sintetizar, nome_arquivo, configuracoes

ap = argparse.ArgumentParser(); ap.add_argument('--sem-asr', action='store_true'); args = ap.parse_args()
fs, pasta = 8000, AUDIOS / 'sinteses_EC9'
pasta.mkdir(parents=True, exist_ok=True)
x = carregar_voz('matheus_celular.wav', fs)

for cfg in configuracoes():
    z, info, _ = sintetizar(x, fs, **cfg)
    nome = nome_arquivo(**cfg, fs=fs)
    sf.write(pasta / nome, z, fs, subtype='FLOAT')
    print(f"{nome}: {info['frames_ativos']} frames ativos, {info['pct_vozeados']:.0f}% vozeados")
an_ref = analisar(x, fs, REFERENCIA['frame_dur'], REFERENCIA['P'])
sf.write(pasta / 'original_resampled.wav', x, fs, subtype='FLOAT')
sf.write(pasta / 'original_resampled_vad.wav', an_ref['z_vad'], fs, subtype='FLOAT')

if not args.sem_asr:
    import nemo.collections.asr as nemo_asr
    arquivos = ['original_resampled.wav', 'original_resampled_vad.wav'] + [nome_arquivo(**c, fs=fs) for c in configuracoes()]
    modelo = nemo_asr.models.ASRModel.from_pretrained(model_name='nvidia/parakeet-tdt-0.6b-v3')
    saidas = modelo.transcribe([str(pasta / a) for a in arquivos])
    json.dump({a: s.text for a, s in zip(arquivos, saidas)}, open(pasta / 'transcricoes.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('transcrições salvas em', pasta / 'transcricoes.json')
