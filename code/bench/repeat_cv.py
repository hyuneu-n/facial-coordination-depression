"""bench/repeat_cv.py — 반복 층화 교차검증 + 쌍대 신뢰구간.

왜 필요한가:
  공식 분할은 시험셋이 작다(MUD3 66명, E-DAIC 54명). 이 규모에서는 bootstrap
  신뢰구간이 0을 포함해 "유의하다"고 쓸 수 없다.
  전체 표본을 5겹 x R반복으로 돌리면 **모든 표본이 한 번씩 시험에 쓰이므로**
  검정력이 올라간다.

보고하는 것:
  1) 반복 간 대응 검정 — 모델 간 차이가 반복에 걸쳐 일관된가
  2) 표본 bootstrap 신뢰구간 — 다른 사람을 뽑아도 같은 결론인가
  둘 다 보고해야 "일관성"과 "일반화"를 분리해 말할 수 있다.

사용:
  python -m bench.repeat_cv --corpus mud3 --a 'depdetector+full' --b depdetector
"""
import argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, f1_score
from scipy import stats

from bench.data import LOADERS
from bench.run import fit_eval, prep_covs, needs_covs


def best_thr(yv, pv):
    """검증셋 F1 을 최대화하는 임계값. 시험셋은 보지 않는다."""
    grid = np.unique(np.round(np.clip(pv, .05, .95), 3))
    if len(grid) < 3:
        return 0.5
    scores = [f1_score(yv, (pv > t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def _folds(y, r, groups=None):
    """한 반복의 (train, valid, test) 인덱스. groups 가 있으면 같은 그룹을 한 분할에 가둔다."""
    N = len(y)
    if groups is None:
        for tri, tei in StratifiedKFold(5, shuffle=True, random_state=r).split(np.zeros(N), y):
            rng = np.random.RandomState(r)
            tri = tri.copy()
            rng.shuffle(tri)
            k = max(1, int(len(tri) * 0.15))
            yield tri[k:], tri[:k], tei
        return
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=r)
    for pool, tei in outer.split(np.zeros(N), y, groups):
        inner = StratifiedGroupKFold(6, shuffle=True, random_state=r + 1009)
        it, iv = next(inner.split(np.zeros(len(pool)), y[pool], groups[pool]))
        tri, vai = pool[it], pool[iv]
        if any(len(np.unique(y[ix])) != 2 for ix in (tri, vai, tei)):
            raise ValueError('분할에 한 클래스만 들어갔다')
        yield tri, vai, tei


def oof(model_name, d, repeats=5, pca=20, groups=None):
    """5겹 x repeats 반복 -> (예측확률, 검증셋으로 고른 임계값) 각각 (repeats, N)."""
    y = d['y']
    N = len(y)
    out = np.zeros((repeats, N))
    thr = np.full((repeats, N), 0.5)
    for r in range(repeats):
        for tri, vai, tei in _folds(y, r, groups):
            tr = np.zeros(N, bool)
            va = np.zeros(N, bool)
            te = np.zeros(N, bool)
            va[vai] = True
            tr[tri] = True
            te[tei] = True
            c = w = None
            if needs_covs(model_name):
                c, w = prep_covs(d, tr, pca)
            p, ite, _, _, _, (pv, iva) = fit_eval(model_name, d, tr, va, te, r, covs=c, wfeat=w)
            out[r, ite] = p
            thr[r, ite] = best_thr(y[iva], pv) if pv is not None else 0.5
        print(f'    반복 {r + 1}/{repeats} 완료', flush=True)
    return out, thr


def boot_diff(y, pa, pb, n=2000, seed=0):
    """같은 부트스트랩 표본에서 두 모델 차이 -> 쌍대 비교."""
    rng = np.random.RandomState(seed)
    N = len(y)
    df, da = [], []
    for _ in range(n):
        i = rng.randint(0, N, N)
        if len(np.unique(y[i])) < 2:
            continue
        df.append(f1_score(y[i], (pa[i] > .5).astype(int), zero_division=0)
                  - f1_score(y[i], (pb[i] > .5).astype(int), zero_division=0))
        da.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return np.array(df), np.array(da)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--models', required=True,
                    help='쉼표 구분. 첫 번째가 기준(baseline), 나머지를 그것과 비교한다')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--pca', type=int, default=20)
    ap.add_argument('--out', default='')
    ap.add_argument('--group', action='store_true',
                    help='중복 모달리티 그룹을 한 분할에 가둔다(누수 차단)')
    g = ap.parse_args()

    names = [x.strip() for x in g.models.split(',') if x.strip()]
    d = LOADERS[g.corpus]()
    y = d['y']
    groups = None
    if g.group:
        from bench.groups import duplicate_groups
        groups = duplicate_groups(d['Xv'], d['Xa'])
        import numpy as _np
        _u, _c = _np.unique(groups, return_counts=True)
        print(f'  [그룹 분할] 그룹 {len(_u)}개 · 중복 그룹 {(_c > 1).sum()}개 · '
              f'중복 포함 행 {_c[_c > 1].sum()}', flush=True)
    _sp = '그룹' if g.group else '기존'
    print(f'[{g.corpus}] n={len(y)} 우울={int(y.sum())}  |  5겹 x {g.repeats}반복  |  '
          f'모델 {len(names)}개  |  분할 {_sp}', flush=True)

    P, T = {}, {}
    for nm in names:
        print(f'  >> {nm}', flush=True)
        P[nm], T[nm] = oof(nm, d, g.repeats, g.pca, groups)
    if g.out:
        import os
        np.savez_compressed(os.path.splitext(g.out)[0] + '_pred.npz',
                            y=y, **{f'P_{n}': P[n] for n in names})
        print(f'  예측 저장: {os.path.splitext(g.out)[0]}_pred.npz', flush=True)

    # 개별 성적
    print()
    S = {}
    print(f'{"":26}{"F1(임계 0.5)":>18}{"F1(검증셋 임계)":>20}{"AUC":>18}')
    for nm in names:
        f = [f1_score(y, (p > .5).astype(int), zero_division=0) for p in P[nm]]
        ft = [f1_score(y, (p > t).astype(int), zero_division=0)
              for p, t in zip(P[nm], T[nm])]
        a = [roc_auc_score(y, p) for p in P[nm]]
        S[nm] = (f, a, ft)
        print(f'{nm:<26}{np.mean(f):>10.4f}±{np.std(f):<7.4f}'
              f'{np.mean(ft):>12.4f}±{np.std(ft):<7.4f}'
              f'{np.mean(a):>10.4f}±{np.std(a):<7.4f}')

    # 기준 대비 비교
    base = names[0]
    print()
    print(f'기준: {base}')
    print('  [A] 반복별 평균 차이 — 한 번 학습했을 때의 기대 차이')
    print('  [B] 합친 예측의 차이 + 신뢰구간 — 여러 번 학습해 합쳤을 때의 차이')
    print()
    rows = []
    for nm in names[1:]:
        line = [nm]
        for k, i in [('F1', 0), ('AUC', 1), ('F1thr', 2)]:
            x, z = S[nm][i], S[base][i]
            t, pv = stats.ttest_rel(x, z)
            line.append(f'{np.mean(x) - np.mean(z):+.4f} (p={pv:.3f})')
        ea, eb = P[nm].mean(0), P[base].mean(0)
        ef = f1_score(y, (ea > .5).astype(int), zero_division=0) \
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
        continue
        print(f'  {nm:<24} F1 {line[1]:<19} AUC {line[2]:<19} F1(검증임계) {line[3]:<19}')
        print(f'  {"":24} CI_F1 {line[4]:<17} CI_AUC {line[5]}')
    print()
    print('  * = 신뢰구간이 0을 제외 (유의)')

    if g.out:
        import csv as _csv
        with open(g.out, 'w', newline='') as fh:
            w = _csv.writer(fh)
            w.writerow(['corpus', 'model', 'f1_mean', 'f1_std', 'auc_mean', 'auc_std', 'f1thr_mean', 'f1thr_std'])
            for nm in names:
                f, a, ft = S[nm]
                w.writerow([g.corpus, nm, f'{np.mean(f):.4f}', f'{np.std(f):.4f}',
                            f'{np.mean(a):.4f}', f'{np.std(a):.4f}', f'{np.mean(ft):.4f}', f'{np.std(ft):.4f}'])
        print(f'저장: {g.out}')


if __name__ == '__main__':
    main()
