"""bench/redundancy.py — host 표현과 coordination 표현의 중복도 측정.

가설: coordination 모듈의 이득은 **host 가 이미 잡은 정보와 얼마나 겹치는가**에 반비례한다.
      겹침이 크면 중복이라 이득이 없고, 작으면 상보적이라 이득이 크다.

측정: 학습된 이식 모델에서 시험셋의 두 표현을 뽑아
      (1) CCA 평균 정준상관 — 두 표현이 공유하는 선형 구조의 양
      (2) 릿지회귀 R^2 (host -> coord) — host 로 coord 를 얼마나 맞힐 수 있는가
      둘 다 높을수록 중복.

사용: python -m bench.redundancy --corpus lmvd --host tamfn
"""
import argparse
import numpy as np
import torch
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from bench.data import LOADERS
from bench.run import fit_eval, prep_covs, make_folds, DEV, t
from bench.models import build


def representations(host, d, tr, va, te, seed=0, pca=20):
    """이식 모델을 학습한 뒤 시험셋에서 host 표현과 coord 표현을 뽑는다."""
    name = f'{host}+full'
    covs, wfeat = prep_covs(d, tr, pca)
    # fit_eval 이 학습·선택을 수행하지만 모델을 돌려주지 않으므로 동일 설정으로 재학습한다.
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(name, d['Xv'].shape[2], d['Xa'].shape[2], d=covs.shape[-1]).to(DEV)
    import torch.nn as nn
    from bench.run import LR, WD, EP, BS
    opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
    y = d['y']
    pw = t([(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())])
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xv, Xa, yt = t(d['Xv']), t(d['Xa']), t(y)
    C, W = t(covs), t(wfeat)
    itr = np.where(tr)[0]
    for ep in range(EP):
        net.train()
        perm = np.random.permutation(len(itr))
        for i in range(0, len(itr), BS):
            b = itr[perm[i:i + BS]]
            opt.zero_grad()
            lf(net(Xv[b], Xa[b], covs=C[b], wfeat=W[b]), yt[b]).backward()
            opt.step()
    net.eval()
    ite = np.where(te)[0]
    with torch.no_grad():
        H = net.host.features(Xv[ite], Xa[ite]).cpu().numpy()
        Z = net.coord(C[ite], W[ite]).cpu().numpy()
    return H, Z, y[ite]


def redundancy(H, Z, k=6, seed=0):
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


def probe_auc(X, yy, seed=0):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--host', required=True)
    ap.add_argument('--pca', type=int, default=20)
    g = ap.parse_args()
    d = LOADERS[g.corpus]()
    tr, va, te = next(make_folds(d, seed=0))
    H, Z, yy = representations(g.host, d, tr, va, te, pca=g.pca)
    cca_mean, cca_top, r2 = redundancy(H, Z)
    pc_ = probe_auc(Z, yy)
    ph_ = probe_auc(H, yy)
    print(f'RESULT\t{g.corpus}\t{g.host}\tCCAmean={cca_mean:.4f}\tCCAtop={cca_top:.4f}\t'
          f'R2={r2:.4f}\tprobeCoord={pc_:.4f}\tprobeHost={ph_:.4f}\tn_test={len(H)}', flush=True)


if __name__ == '__main__':
    main()
