"""보고 기준을 일치시킨다.

문제: 지금까지 표에 쓴 숫자는 '반복별 점수의 평균 차이'인데,
      신뢰구간은 '반복 예측을 합친 것의 차이'에 대한 것이었다. 서로 다른 값이다.
      흔들리는 모델(BLSTM)은 합칠 때 크게 좋아지므로 두 값이 크게 벌어진다.
해결: 두 기준을 **모두 명시적으로** 출력하고, 예측값을 저장해 재분석이 가능하게 한다.
"""
p = 'bench/repeat_cv.py'
s = open(p).read()

s = s.replace("""    P, T = {}, {}
    for nm in names:
        print(f'  >> {nm}', flush=True)
        P[nm], T[nm] = oof(nm, d, g.repeats, g.pca)""",
"""    P, T = {}, {}
    for nm in names:
        print(f'  >> {nm}', flush=True)
        P[nm], T[nm] = oof(nm, d, g.repeats, g.pca)
    if g.out:
        import os
        np.savez_compressed(os.path.splitext(g.out)[0] + '_pred.npz',
                            y=y, **{f'P_{n}': P[n] for n in names})
        print(f'  예측 저장: {os.path.splitext(g.out)[0]}_pred.npz', flush=True)""")

old = """    base = names[0]
    print()
    print(f'기준: {base}')"""
new = """    base = names[0]
    print()
    print(f'기준: {base}')
    print('  [A] 반복별 평균 차이 — 한 번 학습했을 때의 기대 차이')
    print('  [B] 합친 예측의 차이 + 신뢰구간 — 여러 번 학습해 합쳤을 때의 차이')
    print()"""
assert old in s
s = s.replace(old, new)

old2 = """        df, da = boot_diff(y, P[nm].mean(0), P[base].mean(0))
        for k, v in [('F1', df), ('AUC', da)]:
            lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
            line.append(f'[{lo:+.3f},{hi:+.3f}]' + ('*' if (lo > 0 or hi < 0) else ''))
        rows.append(line)"""
new2 = """        ea, eb = P[nm].mean(0), P[base].mean(0)
        ef = f1_score(y, (ea > .5).astype(int), zero_division=0) \\
            - f1_score(y, (eb > .5).astype(int), zero_division=0)
        eu = roc_auc_score(y, ea) - roc_auc_score(y, eb)
        df, da = boot_diff(y, ea, eb)
        cis = []
        for k, v in [('F1', df), ('AUC', da)]:
            lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
            cis.append((lo, hi, '*' if (lo > 0 or hi < 0) else ''))
        rows.append(line)
        print(f'  {nm}')
        print(f'    [A] 반복평균   F1 {line[1]:<22} AUC {line[2]}')
        print(f'    [B] 합친예측   F1 {ef:+.4f} [{cis[0][0]:+.3f},{cis[0][1]:+.3f}]{cis[0][2]:<3}'
              f'  AUC {eu:+.4f} [{cis[1][0]:+.3f},{cis[1][1]:+.3f}]{cis[1][2]}')
        continue"""
assert old2 in s
s = s.replace(old2, new2)

open(p, 'w').write(s)
import ast
ast.parse(s)
print('보고 기준 일치 패치 완료 (syntax ok)')
