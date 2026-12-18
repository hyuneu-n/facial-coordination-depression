"""중복도 측정을 과적합 없이 고친다.

문제: host 표현이 192차원인데 시험셋이 312개라 CCA 가 거의 완벽한 상관을 억지로 찾는다
      (CCA=0.96, 릿지 R2=-21 은 전형적인 과적합 신호).
해결: (1) 두 표현을 먼저 PCA 로 축소하고
      (2) CCA 와 릿지를 **학습 절반에 적합, 나머지 절반에서 평가**한다.
      즉 중복도 자체를 held-out 으로 잰다.
"""
p = 'bench/redundancy.py'
s = open(p).read()

old = s[s.index('def redundancy(H, Z, k=8):'):s.index('def main():')]
new = '''def redundancy(H, Z, k=6, seed=0):
    """중복도. 값이 클수록 두 표현이 겹친다. 모두 held-out 에서 평가한다."""
    from sklearn.decomposition import PCA
    rng = np.random.RandomState(seed)
    n = len(H)
    idx = rng.permutation(n)
    cut = n // 2
    a, b = idx[:cut], idx[cut:]

    H = StandardScaler().fit_transform(H)
    Z = StandardScaler().fit_transform(Z)

    # 표본 대비 차원이 크면 CCA 가 과적합하므로 먼저 축소한다
    dmax = max(2, min(20, cut // 10))
    ph = PCA(min(dmax, H.shape[1])).fit(H[a])
    pz = PCA(min(dmax, Z.shape[1])).fit(Z[a])
    Ha, Hb = ph.transform(H[a]), ph.transform(H[b])
    Za, Zb = pz.transform(Z[a]), pz.transform(Z[b])

    kk = int(min(k, Ha.shape[1], Za.shape[1]))
    try:
        cca = CCA(n_components=kk, max_iter=2000).fit(Ha, Za)
        A, B = cca.transform(Hb, Zb)          # held-out 에서 평가
        cors = []
        for i in range(kk):
            if A[:, i].std() < 1e-8 or B[:, i].std() < 1e-8:
                continue
            cors.append(abs(np.corrcoef(A[:, i], B[:, i])[0, 1]))
        cca_mean = float(np.nanmean(cors)) if cors else float('nan')
        cca_top = float(np.nanmax(cors)) if cors else float('nan')
    except Exception:
        cca_mean = cca_top = float('nan')

    # host -> coord 예측 가능성 (held-out R^2, 축소 공간에서)
    r = Ridge(alpha=10.0).fit(Ha, Za)
    pred = r.predict(Hb)
    ss_res = ((Zb - pred) ** 2).sum()
    ss_tot = ((Zb - Za.mean(0)) ** 2).sum()
    r2 = float(1 - ss_res / ss_tot)
    return cca_mean, cca_top, r2


'''
s = s.replace(old, new)
s = s.replace("""    cca_mean, r2 = redundancy(H, Z)
    print(f'{g.corpus}\\t{g.host}\\tCCA={cca_mean:.4f}\\tR2={r2:.4f}\\t'
          f'host_dim={H.shape[1]}\\tcoord_dim={Z.shape[1]}\\tn_test={len(H)}', flush=True)""",
"""    cca_mean, cca_top, r2 = redundancy(H, Z)
    print(f'RESULT\\t{g.corpus}\\t{g.host}\\tCCAmean={cca_mean:.4f}\\tCCAtop={cca_top:.4f}\\t'
          f'R2={r2:.4f}\\tn_test={len(H)}', flush=True)""")
open(p, 'w').write(s)
import ast; ast.parse(s)
print('중복도 측정 수정 (held-out 평가, syntax ok)')
