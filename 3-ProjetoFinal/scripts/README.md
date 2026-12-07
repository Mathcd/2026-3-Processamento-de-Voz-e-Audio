# Scripts do projeto final (Tema 3)

Todos os resultados, figuras e slides do projeto são gerados por estes scripts, com caminhos relativos ao repositório.
A síntese usa ruído com semente fixa: rodar de novo reproduz os mesmos arquivos.

| Ordem | Script | O que faz | Ambiente | Saída |
|---|---|---|---|---|
| — | `sintese_lpc.py` | Módulo comum: carregamento da voz, VAD híbrido, LPC, LTP e síntese do EC9 (funções do professor + pipeline em funções), WER | — | — |
| 1 | `01_gerar_sinteses_ec9.py [--sem-asr]` | Experimento 1: referência + variações (frame, P, pitch_lim); transcrição com Parakeet | ASR | `2-ExerciciosComputacionais/Audios/sinteses_EC9/` |
| 2 | `02_transcrever_whisper.py` | Experimento 1: Whisper small e large-v3-turbo; WER dos 3 ASR e Spearman entre eles | ASR | `resultados/transcricoes_whisper-*.json`, `resultados/wer_por_asr.json` |
| 3 | `03_metricas.sh` | Experimento 1: PESQ-NB, STOI/ESTOI, MCD, LSD, segSNR, DNSMOS, WER (contra o original e contra a saída do VAD) + figuras v1 | métricas | `resultados/metricas_sinteses_EC9.csv`, `figuras/` |
| 4 | `04_experimento_vad.py` | Experimento 2: alinha celular × laboratório, VAD híbrido × Silero, síntese | ASR | `experimento_vad/` |
| 5 | `05_transcrever_experimento_vad.py` | Experimento 2: Parakeet, Whisper turbo e small | ASR | `experimento_vad/transcricoes.json` |
| 6 | `06_metricas_experimento_vad.py` | Experimento 2: PESQ-NB, STOI, ESTOI contra o celular | métricas | `experimento_vad/metricas_vs_celular.json` |
| 7 | `07_figuras_v2.py` | Figuras e tabela dos slides v2 | métricas | `figuras_v2/` |
| 8 | `08_gerar_slides_v1.py` | Rascunho (v1) dos slides | métricas | `slides_rascunho.pptx` |
| 9 | `09_gerar_slides_v2.py` | Slides v2 | métricas | `slides_v2.pptx` |
| 10 | `10_preview_slides.sh [arquivo.pptx]` | PDF + PNG por página (LibreOffice headless + PyMuPDF) | métricas | `<arquivo>_preview/` |

Ambientes:
- **ASR**: o `.venv` da raiz, com `../requirements_asr.txt`.
- **métricas**: um venv separado, com `../requirements_metricas.txt`. O DNSMOS usa os modelos ONNX e o `dnsmos_local.py` do repositório microsoft/DNS-Challenge (pasta `DNSMOS`); informe a pasta em `DNSMOS=...`.

Exemplo (da pasta `3-ProjetoFinal/scripts`):
```bash
../../.venv/bin/python 01_gerar_sinteses_ec9.py
../../.venv/bin/python 02_transcrever_whisper.py
DNSMOS=/caminho/dnsmos PATH=/caminho/venv-metricas/bin:$PATH bash 03_metricas.sh
../../.venv/bin/python 04_experimento_vad.py
../../.venv/bin/python 05_transcrever_experimento_vad.py
/caminho/venv-metricas/bin/python 06_metricas_experimento_vad.py
/caminho/venv-metricas/bin/python 07_figuras_v2.py
/caminho/venv-metricas/bin/python 09_gerar_slides_v2.py
PATH=/caminho/venv-metricas/bin:$PATH bash 10_preview_slides.sh slides_v2.pptx
```
