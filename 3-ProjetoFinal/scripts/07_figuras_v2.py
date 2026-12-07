"""Gera as figuras e a tabela da versão 2 dos slides (figuras_v2/). Ambiente: venv do projeto (pandas, matplotlib).
"""
import json, re, unicodedata, numpy as np, pandas as pd, soundfile as sf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pathlib import Path
BASE = str(Path(__file__).resolve().parents[1]); FIG = f'{BASE}/figuras_v2'; Path(FIG).mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
REF = ('O lance está no ar. É só você gritar. Bem alto, alto. Mas se prepare, prepare. '
       'Porque nada no mundo é de graça. Você pode até ter medo. Mas ande, caminhe. E só não pare, não pare.')

# ---------- tabela do experimento 1 (slide 10)
m = pd.read_csv(f'{BASE}/resultados/metricas_sinteses_EC9.csv')
w = json.load(open(f'{BASE}/resultados/wer_por_asr.json'))
def rotulo(a):
    if a.startswith('original_resampled_vad'): return 'saída do VAD'
    if a.startswith('original'): return 'original'
    f, P, pl = re.findall(r'frames-(\d+)_P-(\d+)_pitch-(\d+)', a)[0]; f, P, pl = int(f), int(P), int(pl)
    if (f, P, pl) == (200, 32, 25): return 'referência (200/32/25)'
    if f != 200: return f'frame {f}'
    if P != 32: return f'P = {P}'
    return f'pitch_lim {pl}'
ordem = ['original', 'saída do VAD', 'referência (200/32/25)', 'frame 100', 'frame 400', 'frame 800',
         'P = 8', 'P = 16', 'P = 64', 'pitch_lim 5', 'pitch_lim 50', 'pitch_lim 100']
linhas = []
for _, r in m.iterrows():
    a = r['arquivo']
    linhas.append({'configuração': rotulo(a), 'WER small (%)': 100*w['whisper-small'][a], 'WER Parakeet (%)': 100*w['parakeet'][a],
                   'WER turbo (%)': 100*w['whisper-large-v3-turbo'][a], 'PESQ-NB': r['PESQ_NB'], 'STOI': r['STOI'], 'DNSMOS OVRL': r['DNSMOS_OVRL']})
tab = pd.DataFrame(linhas).set_index('configuração').loc[ordem]
tab.round(2).to_csv(f'{FIG}/tabela_experimento1.csv'); print(tab.round(2).to_string())

# ---------- WER dos 3 ASR por configuração (slide 12)
s = tab.drop(['original', 'saída do VAD'])
x = np.arange(len(s)); larg = 0.27
fig, ax = plt.subplots(figsize=(13, 5))
for k, (col, cor, nome) in enumerate([('WER small (%)', '#e07b39', 'Whisper small'), ('WER Parakeet (%)', '#3b6fb6', 'Parakeet'), ('WER turbo (%)', '#5aa469', 'Whisper large-v3-turbo')]):
    ax.bar(x + (k-1)*larg, s[col], larg, label=nome, color=cor)
ax.set_xticks(x); ax.set_xticklabels(s.index, rotation=25, ha='right'); ax.set_ylabel('WER (%)')
ax.legend(frameon=False); ax.set_title('Mesmas sínteses, três avaliadores: mesma ordem, valores diferentes')
rhos = [spearmanr(s[a], s[b])[0] for a, b in [('WER small (%)', 'WER Parakeet (%)'), ('WER Parakeet (%)', 'WER turbo (%)'), ('WER small (%)', 'WER turbo (%)')]]
ax.text(0.99, 0.95, f'Spearman entre modelos: {min(rhos):.2f} a {max(rhos):.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=12, color='#555')
fig.tight_layout(); fig.savefig(f'{FIG}/wer_tres_asr.png', dpi=150); plt.close(fig)

# ---------- DNSMOS e STOI x WER (slide 11)
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, col, cor in [(axs[0], 'DNSMOS OVRL', '#c0504d'), (axs[1], 'STOI', '#3b6fb6')]:
    ax.scatter(s[col], s['WER Parakeet (%)'], s=70, color=cor)
    xs, ys = s[col].values, s['WER Parakeet (%)'].values
    xn = (xs - xs.min())/(np.ptp(xs) or 1); yn = (ys - ys.min())/(np.ptp(ys) or 1)
    nomes_ = [n.replace('referência (200/32/25)', 'ref.') for n in s.index]; usados = set()
    for i in range(len(xs)):
        if i in usados: continue
        grupo = [j for j in range(len(xs)) if j not in usados and abs(xn[j]-xn[i]) < 0.35 and abs(yn[j]-yn[i]) < 0.03]
        usados.update(grupo)
        xm, ym = np.mean(xs[grupo]), np.max(ys[grupo])
        ax.annotate(', '.join(nomes_[j] for j in grupo), (xm, ym), textcoords='offset points', xytext=(0, 9), ha='left' if xm < np.mean(xs) else 'center', fontsize=10)
    rho = spearmanr(s[col], s['WER Parakeet (%)'])[0]
    ax.set_xlabel(col + (' (qualidade, sem referência)' if 'DNS' in col else ' (inteligibilidade, com referência)')); ax.set_ylabel('WER Parakeet (%)')
    ax.set_title(f'ρ de Spearman = {rho:+.2f}')
fig.suptitle('Qualidade ≠ inteligibilidade: a "melhor" síntese pelo DNSMOS é a menos inteligível')
fig.tight_layout(); fig.savefig(f'{FIG}/qualidade_vs_inteligibilidade.png', dpi=150); plt.close(fig)

# ---------- máscaras de VAD (slide 14)
E = f'{BASE}/experimento_vad'; fs = 8000
cel, _ = sf.read(f'{E}/celular_original.wav'); lab, _ = sf.read(f'{E}/laboratorio_original.wav')
mk = np.load(f'{E}/mascaras_vad.npz'); N = 200; hop = 100
fig, axs = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
for ax, (grav, x, titulo) in zip(axs, [('celular', cel, 'Celular (pouco ruído)'), ('laboratorio', lab, 'Microfone do laboratório (ruído +17 dB)')]):
    t = np.arange(len(x))/fs; ax.plot(t, x/np.max(np.abs(x)), color='#bbbbbb', lw=0.5)
    for nome, cor, y0 in [('hibrido', '#c0504d', 1.08), ('silero', '#3b6fb6', 1.22)]:
        m_ = mk[f'{grav}_{nome}']; tc = (np.arange(len(m_))*hop + N/2)/fs
        ax.fill_between(tc, y0, y0+0.1, where=m_ > 0, color=cor, step='mid',
                        label=f"{'VAD híbrido (energia + ZCR)' if nome=='hibrido' else 'Silero VAD'}: {100*m_.mean():.0f}% dos frames")
    ax.set_ylim(-1.05, 1.4); ax.set_yticks([]); ax.set_title(titulo, loc='left'); ax.legend(loc='lower right', frameon=False, fontsize=11)
axs[1].set_xlabel('tempo (s)'); fig.tight_layout(); fig.savefig(f'{FIG}/mascaras_vad.png', dpi=150); plt.close(fig)

# ---------- alinhamento colorido da WER (slides 8 e 12)
def norm(t):
    t = unicodedata.normalize('NFKD', t.lower()); t = ''.join(c for c in t if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9 ]', ' ', t).split()
def alinhar(r, h):
    n, k = len(r), len(h); d = np.zeros((n+1, k+1), int); d[:,0] = range(n+1); d[0,:] = range(k+1)
    for i in range(1, n+1):
        for j in range(1, k+1): d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(r[i-1]!=h[j-1]))
    i, j, ops = n, k, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i,j] == d[i-1,j-1] + (r[i-1]!=h[j-1]): ops.append(('C' if r[i-1]==h[j-1] else 'S', r[i-1], h[j-1])); i, j = i-1, j-1
        elif i > 0 and d[i,j] == d[i-1,j]+1: ops.append(('D', r[i-1], '')); i -= 1
        else: ops.append(('I', '', h[j-1])); j -= 1
    return ops[::-1]
cores = {'C': '#333333', 'S': '#d4a017', 'D': '#c0504d', 'I': '#3b6fb6'}
def figura_alinhamento(hipoteses, arquivo, titulo):
    n = len(hipoteses); altura = 0.9 + 1.3*n + 0.4
    fig = plt.figure(figsize=(16, altura)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ypol = lambda pol: 1 - pol/altura          # posição vertical em polegadas a partir do topo
    ax.text(0.01, ypol(0.35), titulo, fontsize=15, weight='bold', va='center')
    for k, (nome, hip) in enumerate(hipoteses):
        ops = alinhar(norm(REF), norm(hip)); werv = 100*sum(o[0] != 'C' for o in ops)/len(norm(REF))
        y0 = 0.9 + 1.3*k
        ax.text(0.01, ypol(y0), f'{nome} — WER {werv:.1f}%', fontsize=13, weight='bold', va='center')
        xx, linha = 0.01, 0
        for op, rw, hw in ops:
            pal = {'C': hw, 'S': hw, 'D': f'[{rw}]', 'I': f'+{hw}'}[op]
            t = ax.text(xx, ypol(y0 + 0.38 + 0.3*linha), pal, fontsize=12, color=cores[op], va='center',
                        weight='normal' if op == 'C' else 'bold', style='italic' if op == 'D' else 'normal')
            fig.canvas.draw(); bb = t.get_window_extent().transformed(ax.transData.inverted())
            if bb.x1 > 0.985:                       # quebra de linha
                linha += 1; xx = 0.01; t.set_position((xx, ypol(y0 + 0.38 + 0.3*linha)))
                fig.canvas.draw(); bb = t.get_window_extent().transformed(ax.transData.inverted())
            xx = bb.x1 + 0.005
    ax.text(0.01, ypol(altura - 0.2), 'amarelo = substituição    vermelho [entre colchetes] = palavra removida    azul (+) = palavra inserida    '
            '(texto normalizado: minúsculas, sem acentos e sem pontuação)', fontsize=10.5, color='#666', va='center')
    fig.savefig(arquivo, dpi=150); plt.close(fig)
tr_p = json.load(open(str(Path(BASE).parent / '2-ExerciciosComputacionais/Audios/sinteses_EC9/transcricoes.json')))
tr_s = json.load(open(f'{BASE}/resultados/transcricoes_whisper-small.json'))
tr_t = json.load(open(f'{BASE}/resultados/transcricoes_whisper-large-v3-turbo.json'))
a800 = 'synth_frames-800_P-32_pitch-025.wav'
figura_alinhamento([('Parakeet', tr_p[a800])], f'{FIG}/alinhamento_wer_exemplo.png', 'Síntese com frame de 800 amostras (100 ms)')
figura_alinhamento([('Whisper small', tr_s[a800]), ('Parakeet', tr_p[a800]), ('Whisper large-v3-turbo', tr_t[a800])],
                   f'{FIG}/alinhamento_tres_asr.png', 'O mesmo áudio (frame de 800 amostras), três avaliadores')
print('figuras ok')
