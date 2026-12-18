"""중복만으로는 이득을 설명하지 못한다(lmvd/depdetector: 중복 최저인데 이득도 최저).
겹치지 않아도 그 정보가 라벨과 무관하면 쓸모없기 때문이다.
따라서 **유용성** 축을 추가한다:
  probe_coord : coordination 표현만으로 라벨을 얼마나 맞히나 (held-out AUC)
  probe_host  : host 표현만으로 얼마나 맞히나
모형: 이득 ~ 유용성 x (1 - 중복)
"""
p = 'bench/redundancy.py'
s = open(p).read()

s = s.replace("""    ite = np.where(te)[0]
    with torch.no_grad():
        H = net.host.features(Xv[ite], Xa[ite]).cpu().numpy()
        Z = net.coord(C[ite], W[ite]).cpu().numpy()
    return H, Z""",
"""    ite = np.where(te)[0]
    with torch.no_grad():
        H = net.host.features(Xv[ite], Xa[ite]).cpu().numpy()
        Z = net.coord(C[ite], W[ite]).cpu().numpy()
    return H, Z, y[ite]""")

s = s.replace("""def main():""",
'''def probe_auc(X, yy, seed=0):
    """표현만으로 라벨을 얼마나 맞히나 — held-out 로지스틱 회귀 AUC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.decomposition import PCA
    rng = np.random.RandomState(seed)
    n = len(X)
    idx = rng.permutation(n)
    cut = n // 2
    a, b = idx[:cut], idx[cut:]
    X = StandardScaler().fit_transform(X)
    d = max(2, min(20, cut // 10))
    pc = PCA(min(d, X.shape[1])).fit(X[a])
    Xa, Xb = pc.transform(X[a]), pc.transform(X[b])
    if len(np.unique(yy[a])) < 2 or len(np.unique(yy[b])) < 2:
        return float('nan')
    m = LogisticRegression(max_iter=3000, C=0.1).fit(Xa, yy[a])
    return float(roc_auc_score(yy[b], m.predict_proba(Xb)[:, 1]))


def main():''')

s = s.replace("""    H, Z = representations(g.host, d, tr, va, te, pca=g.pca)
    cca_mean, cca_top, r2 = redundancy(H, Z)
    print(f'RESULT\\t{g.corpus}\\t{g.host}\\tCCAmean={cca_mean:.4f}\\tCCAtop={cca_top:.4f}\\t'
          f'R2={r2:.4f}\\tn_test={len(H)}', flush=True)""",
"""    H, Z, yy = representations(g.host, d, tr, va, te, pca=g.pca)
    cca_mean, cca_top, r2 = redundancy(H, Z)
    pc_ = probe_auc(Z, yy)
    ph_ = probe_auc(H, yy)
    print(f'RESULT\\t{g.corpus}\\t{g.host}\\tCCAmean={cca_mean:.4f}\\tCCAtop={cca_top:.4f}\\t'
          f'R2={r2:.4f}\\tprobeCoord={pc_:.4f}\\tprobeHost={ph_:.4f}\\tn_test={len(H)}', flush=True)""")

open(p, 'w').write(s)
import ast; ast.parse(s)
print('유용성 프로브 추가 (syntax ok)')
