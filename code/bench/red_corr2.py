"""중복 + 유용성 두 축으로 이득을 설명한다.

모형: 이득 ~ 유용성 x (1 - 중복)
  유용성 = coordination 표현만으로 라벨을 맞히는 정도 (프로브 AUC - 0.5)
  중복   = host 표현과의 공유 구조 (CCA 평균)
"""
import re, sys
import numpy as np
from scipy import stats

GAIN_AUC = {
    ('lmvd', 'tamfn'): 8.0, ('lmvd', 'tfn'): 6.0,
    ('lmvd', 'blstm'): 1.7, ('lmvd', 'depdetector'): 0.8,
    ('mud3', 'depdetector'): 3.4, ('mud3', 'blstm'): 2.7,
    ('mud3_aligned', 'depdetector'): 0.7, ('mud3_aligned', 'blstm'): -0.1,
    ('dvlog', 'depdetector'): -2.2, ('dvlog', 'blstm'): 0.6,
}

pat = re.compile(r'RESULT\s+(\S+)\s+(\S+)\s+CCAmean=([-\d.naN]+)\s+CCAtop=([-\d.naN]+)\s+'
                 r'R2=(-?[\d.]+)\s+probeCoord=([-\d.naN]+)\s+probeHost=([-\d.naN]+)')
rows = {}
for line in sys.stdin:
    m = pat.match(line.strip())
    if not m:
        continue
    c, h = m.group(1), m.group(2)
    if (c, h) not in GAIN_AUC:
        continue
    rows[(c, h)] = (float(m.group(3)), float(m.group(5)),
                    float(m.group(6)), float(m.group(7)), GAIN_AUC[(c, h)])

if len(rows) < 3:
    print(f'측정 부족 (n={len(rows)})'); sys.exit(0)

R = [(c, h) + v for (c, h), v in rows.items()]
R.sort(key=lambda r: -r[6])
print(f'{"코퍼스/host":<28}{"CCA":>8}{"R2":>8}{"coord프로브":>11}{"host프로브":>10}{"유용성":>8}{"예측":>8}{"실제이득":>9}')
for c, h, cca, r2, pc, ph, g in R:
    use = max(0.0, pc - .5)
    pred = use * (1 - cca)
    print(f'{c + "/" + h:<28}{cca:>8.3f}{r2:>8.3f}{pc:>11.3f}{ph:>10.3f}{use:>8.3f}{pred:>8.3f}{g:>9.1f}')

G = np.array([r[6] for r in R])
for name, vec in [
        ('CCA (중복)', np.array([r[2] for r in R])),
        ('coord 프로브 (유용성)', np.array([r[4] for r in R])),
        ('coord−host 프로브 차', np.array([r[4] - r[5] for r in R])),
        ('유용성x(1−중복)', np.array([max(0., r[4] - .5) * (1 - r[2]) for r in R])),
]:
    ok = ~np.isnan(vec)
    if ok.sum() < 3:
        continue
    r, p = stats.pearsonr(vec[ok], G[ok])
    rs, ps = stats.spearmanr(vec[ok], G[ok])
    print(f'  {name:<22} r={r:+.3f} (p={p:.3f})   ρ={rs:+.3f} (p={ps:.3f})   n={ok.sum()}')
