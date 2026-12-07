#!/usr/bin/env bash
# Experimento 1: métricas objetivas (PESQ-NB, STOI/ESTOI, MCD, LSD, segSNR, DNSMOS, WER) das sínteses
# contra o original e contra a saída do VAD, seguidas das figuras da v1. Ambiente: venv do projeto.
# DNSMOS: os modelos ONNX (sig_bak_ovr.onnx, model_v8.onnx) e dnsmos_local.py devem estar em $DNSMOS
# (repositório microsoft/DNS-Challenge, pasta DNSMOS). Ex.: DNSMOS=/caminho/dnsmos bash 03_metricas.sh
set -e
cd "$(dirname "$0")/.."
P=../2-ExerciciosComputacionais/Audios/sinteses_EC9
python metricas.py $P --transcricoes $P/transcricoes.json --ref-vad original_resampled_vad.wav \
       ${DNSMOS:+--dnsmos $DNSMOS} --saida resultados/metricas_sinteses_EC9.csv
python gerar_figuras.py resultados/metricas_sinteses_EC9.csv $P
