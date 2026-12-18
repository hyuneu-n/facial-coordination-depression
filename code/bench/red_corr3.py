"""예측자 후보들을 실제 이득과 대조한다.
핵심 후보: coord 프로브 − host 프로브
  = coordination 표현이 host 자신의 표현보다 라벨을 얼마나 더 잘 설명하는가
"""
import re, sys
import numpy as np
from scipy import stats

GAIN = {('lmvd','tamfn'):8.0, ('lmvd','tfn'):6.0, ('lmvd','blstm'):1.7,
        ('lmvd','depdetector'):0.8, ('mud3','depdetector'):3.4, ('mud3','blstm'):2.7,
        ('mud3_aligned','depdetector'):0.7, ('mud3_aligned','blstm'):-0.1,
        ('dvlog','depdetector'):-2.2, ('dvlog','blstm'):0.6}

pat = re.compile(r'RESULT\s+(\S+)\s+(\S+)\s+CCAmean=([-\d.]+)\s+CCAtop=([-\d.]+)\s+'
                 r'R2=(-?[\d.]+)\s+probeCoord=([-\d.]+)\s+probeHost=([-\d.]+)')
rows = {}
for line in sys.stdin:
    m = pat.match(line.strip())
    if m and (m.group(1), m.group(2)) in GAIN:
        rows[(m.group(1), m.group(2))] = tuple(float(m.group(i)) for i in (3,5,6,7))

R = [(c,h)+v+(GAIN[(c,h)],) for (c,h),v in rows.items()]
R.sort(key=lambda r: -r[6])
print(f'{"코퍼스/host":<26}{"CCA":>7}{"coord":>8}{"host":>8}{"coord−host":>11}{"이득":>8}')
for c,h,cca,r2,pc,ph,g in R:
    print(f'{c+"/"+h:<26}{cca:>7.3f}{pc:>8.3f}{ph:>8.3f}{pc-ph:>11.3f}{g:>8.1f}')
G = np.array([r[6] for r in R])
print()
for nm, v in [('coord−host 프로브차', np.array([r[4]-r[5] for r in R])),
              ('coord 프로브', np.array([r[4] for r in R])),
              ('CCA (중복)', np.array([r[2] for r in R])),
              ('유용성x(1−중복)', np.array([max(0.,r[4]-.5)*(1-r[2]) for r in R]))]:
    r,p = stats.pearsonr(v,G); rs,ps = stats.spearmanr(v,G)
    star = ' *' if p<0.05 else ''
    print(f'  {nm:<20} r={r:+.3f} (p={p:.4f}){star}   ρ={rs:+.3f} (p={ps:.4f})   n={len(G)}')
