"""repeat_cv 에 검증셋 기반 임계값 선택을 추가한다.

각 fold 에서 학습 후, 검증셋 F1 을 최대화하는 임계값을 고르고 그 임계값으로 시험셋을 채점한다.
시험셋을 보지 않으므로 정당하며, 0.5 고정과 나란히 보고한다.
"""
p = 'bench/repeat_cv.py'
s = open(p).read()

old = """def oof(model_name, d, repeats=5, pca=20):
    \"\"\"5겹 x repeats 반복 -> (repeats, N) out-of-fold 예측 확률.\"\"\"
    y = d['y']
    N = len(y)
    out = np.zeros((repeats, N))"""
new = """def best_thr(yv, pv):
    \"\"\"검증셋 F1 을 최대화하는 임계값. 시험셋은 보지 않는다.\"\"\"
    grid = np.unique(np.round(np.clip(pv, .05, .95), 3))
    if len(grid) < 3:
        return 0.5
    scores = [f1_score(yv, (pv > t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def oof(model_name, d, repeats=5, pca=20):
    \"\"\"5겹 x repeats 반복 -> (예측확률, 검증셋으로 고른 임계값) 각각 (repeats, N).\"\"\"
    y = d['y']
    N = len(y)
    out = np.zeros((repeats, N))
    thr = np.full((repeats, N), 0.5)"""
assert old in s, 'oof head'; s = s.replace(old, new)

old = """            p, ite, _, _, _ = fit_eval(model_name, d, tr, va, te, r, covs=c, wfeat=w)
            out[r, ite] = p
        print(f'    반복 {r + 1}/{repeats} 완료', flush=True)
    return out"""
new = """            p, ite, _, _, _, (pv, iva) = fit_eval(model_name, d, tr, va, te, r, covs=c, wfeat=w)
            out[r, ite] = p
            thr[r, ite] = best_thr(y[iva], pv) if pv is not None else 0.5
        print(f'    반복 {r + 1}/{repeats} 완료', flush=True)
    return out, thr"""
assert old in s, 'oof body'; s = s.replace(old, new)

# main 에서 튜플 언패킹 + 두 방식 병기
old = """    P = {}
    for nm in names:
        print(f'  >> {nm}', flush=True)
        P[nm] = oof(nm, d, g.repeats, g.pca)"""
new = """    P, T = {}, {}
    for nm in names:
        print(f'  >> {nm}', flush=True)
        P[nm], T[nm] = oof(nm, d, g.repeats, g.pca)"""
assert old in s, 'main P'; s = s.replace(old, new)

old = """    S = {}
    for nm in names:
        f = [f1_score(y, (p > .5).astype(int), zero_division=0) for p in P[nm]]
        a = [roc_auc_score(y, p) for p in P[nm]]
        S[nm] = (f, a)
        print(f'{nm:<26}{np.mean(f):>10.4f}±{np.std(f):<7.4f}{np.mean(a):>10.4f}±{np.std(a):<7.4f}')"""
new = """    S = {}
    print(f'{"":26}{"F1(임계 0.5)":>18}{"F1(검증셋 임계)":>20}{"AUC":>18}')
    for nm in names:
        f = [f1_score(y, (p > .5).astype(int), zero_division=0) for p in P[nm]]
        ft = [f1_score(y, (p > t).astype(int), zero_division=0)
              for p, t in zip(P[nm], T[nm])]
        a = [roc_auc_score(y, p) for p in P[nm]]
        S[nm] = (f, a, ft)
        print(f'{nm:<26}{np.mean(f):>10.4f}±{np.std(f):<7.4f}'
              f'{np.mean(ft):>12.4f}±{np.std(ft):<7.4f}'
              f'{np.mean(a):>10.4f}±{np.std(a):<7.4f}')"""
assert old in s, 'main score'; s = s.replace(old, new)

old = """        for k, i in [('F1', 0), ('AUC', 1)]:"""
new = """        for k, i in [('F1', 0), ('AUC', 1), ('F1thr', 2)]:"""
assert old in s, 'compare loop'; s = s.replace(old, new)

old = """        print(f'  {nm:<26} F1 {line[1]:<20} AUC {line[2]:<20} CI_F1 {line[3]:<18} CI_AUC {line[4]}')"""
new = """        print(f'  {nm:<24} F1 {line[1]:<19} AUC {line[2]:<19} F1(검증임계) {line[3]:<19}')
        print(f'  {"":24} CI_F1 {line[4]:<17} CI_AUC {line[5]}')"""
assert old in s, 'print'; s = s.replace(old, new)

open(p, 'w').write(s)
import ast; ast.parse(s)
print('repeat_cv 패치 완료 (syntax ok)')
