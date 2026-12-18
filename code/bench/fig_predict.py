"""fig25 — 이득을 설명하는 지표.
왼쪽: 이식 후 측정(설명됨)  /  오른쪽: 이식 전 측정(설명 안 됨)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

for f in ['NanumBarunGothic', 'NanumGothic', 'DejaVu Sans']:
    try:
        plt.rcParams['font.family'] = f
        break
    except Exception:
        pass
plt.rcParams['axes.unicode_minus'] = False
R = '/home/hyuneun/disk_b/🟡facial-prodrome/results/bench'
BLUE, RED, GREY, NAVY = '#0066A5', '#b91c1c', '#9aa3af', '#002852'

LAB = ['LMVD/TAMFN', 'LMVD/TFN', 'MUD3/DepDet', 'MUD3/BLSTM', 'LMVD/BLSTM',
       'LMVD/DepDet', 'MUD3제거/DepDet', 'D-Vlog/BLSTM', 'MUD3제거/BLSTM', 'D-Vlog/DepDet']
GAIN = np.array([8.0, 6.0, 3.4, 2.7, 1.7, 0.8, 0.7, 0.6, -0.1, -2.2])
POST = np.array([0.107, 0.091, -0.004, -0.011, -0.107, -0.170, -0.159, -0.070, -0.415, -0.113])
PRE = np.array([-0.040, 0.011, 0.026, -0.033, -0.002, -0.036, 0.085, -0.229, -0.018, -0.145])


def panel(ax, X, title, ok):
    col = BLUE if ok else GREY
    ax.scatter(X, GAIN, s=150, c=col, edgecolors='k', linewidths=.8, zorder=3)
    order = np.argsort(X)
    for rank, i in enumerate(order):
        dx, dy = (9, 5) if rank % 2 == 0 else (-9, -13)
        ha = 'left' if rank % 2 == 0 else 'right'
        ax.annotate(LAB[i], (X[i], GAIN[i]), textcoords='offset points',
                    xytext=(dx, dy), fontsize=9, ha=ha,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.75))
    b, a = np.polyfit(X, GAIN, 1)
    xs = np.linspace(X.min() - .02, X.max() + .02, 50)
    ax.plot(xs, b * xs + a, '--', color=RED if ok else '#bbb', lw=2, zorder=2)
    r, p = stats.pearsonr(X, GAIN)
    rs, ps = stats.spearmanr(X, GAIN)
    ax.axhline(0, color='#999', lw=1, ls=':')
    ax.axvline(0, color='#999', lw=1, ls=':')
    ax.set_xlabel('coordination 설명력 - 기존 모델 설명력', fontsize=12)
    ax.set_ylabel('붙였을 때 AUC 상승 (%p)', fontsize=12)
    mark = '설명됨' if ok else '설명 안 됨'
    ax.set_title(f'{title}\n상관 {r:+.3f} (p={p:.3f})   순위상관 {rs:+.3f} (p={ps:.3f}) — {mark}',
                 fontsize=13, fontweight='bold', color=NAVY if ok else '#777')
    ax.grid(alpha=.3)
    ax.set_axisbelow(True)
    m = (X.max() - X.min()) * .18
    ax.set_xlim(X.min() - m, X.max() + m)


fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))
panel(axes[0], POST, '붙인 뒤에 재면', True)
panel(axes[1], PRE, '붙이기 전에 재면', False)
fig.suptitle('coordination 이 기존 모델보다 우울을 잘 설명할수록 이득이 크다\n'
             '단, 그 관계는 "붙인 뒤"에만 나타난다',
             fontsize=15, fontweight='bold')
fig.tight_layout()
fig.savefig(f'{R}/fig25_predictor.png', dpi=150)
print('saved fig25')
