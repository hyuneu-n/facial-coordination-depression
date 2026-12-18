"""중복도와 실제 이득의 상관 — '붙이기 전 예측 가능한가'에 답한다."""
import re, sys
import numpy as np
from scipy import stats

# 반복 교차검증에서 측정한 AUC 이득 (%p) — §4-5, §5-1
GAIN_AUC = {
    ('lmvd', 'tamfn'): 8.0, ('lmvd', 'tfn'): 6.0,
    ('lmvd', 'blstm'): 1.7, ('lmvd', 'depdetector'): 0.8,
    ('mud3', 'depdetector'): 3.4, ('mud3', 'blstm'): 2.7,
    ('mud3_aligned', 'depdetector'): 0.7, ('mud3_aligned', 'blstm'): -0.1,
    ('dvlog', 'depdetector'): -2.2, ('dvlog', 'blstm'): 0.6,
}

rows = []
for line in sys.stdin:
    m = re.match(r'RESULT\s+(\S+)\s+(\S+)\s+CCAmean=([\d.nan-]+)\s+CCAtop=([\d.nan-]+)\s+R2=(-?[\d.]+)', line)
    if not m:
        continue
    c, h = m.group(1), m.group(2)
    if (c, h) not in GAIN_AUC:
        continue
    rows.append((c, h, float(m.group(3)), float(m.group(4)), float(m.group(5)), GAIN_AUC[(c, h)]))

if not rows:
    print('측정 결과 없음'); sys.exit(0)

rows.sort(key=lambda r: -r[5])
print(f'{"코퍼스/host":<28}{"CCA평균":>9}{"CCA최대":>9}{"R2":>9}{"AUC이득":>9}')
for c, h, cm, ct, r2, g in rows:
    print(f'{c + "/" + h:<28}{cm:>9.3f}{ct:>9.3f}{r2:>9.3f}{g:>9.1f}')

G = np.array([r[5] for r in rows])
print()
for name, idx in [('CCA평균', 2), ('CCA최대', 3), ('릿지 R2', 4)]:
    X = np.array([r[idx] for r in rows])
    ok = ~np.isnan(X)
    if ok.sum() < 3:
        continue
    r, p = stats.pearsonr(X[ok], G[ok])
    rs, ps = stats.spearmanr(X[ok], G[ok])
    print(f'  {name:<8} vs AUC이득:  Pearson r={r:+.3f} (p={p:.3f})   Spearman ρ={rs:+.3f} (p={ps:.3f})   n={ok.sum()}')
print()
print('  음의 상관이면: 중복이 클수록 이득이 작다 = 가설 지지')
