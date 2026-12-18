"""bench/prior_probe.py — 붙이기 전에 이득을 예측한다.

지금까지의 지표는 이식 모델을 학습한 뒤 coord 표현을 뽑아 쟀으므로 **사후 설명**이었다.
여기서는 두 모델을 **각각 단독으로** 학습해 표현을 뽑으므로 이식 없이도 계산할 수 있다.

  probe_host  : host 를 단독 학습 -> 표현 -> 라벨 예측 AUC (held-out)
  probe_coord : coordination 을 단독 학습(32K) -> 표현 -> 라벨 예측 AUC

예측식: 이득 ~ probe_coord - probe_host

사용: python -m bench.prior_probe --corpus lmvd --host tamfn
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from bench.data import LOADERS
from bench.run import prep_covs, make_folds, DEV, t, LR, WD, EP, BS
from bench.models import build
from bench.redundancy import probe_auc


def train_and_extract(name, d, tr, te, covs=None, wfeat=None, seed=0):
    """모델을 단독 학습하고 시험셋에서 마지막 표현을 뽑는다."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    kw = {'d': covs.shape[-1]} if covs is not None else {}
    net = build(name, d['Xv'].shape[2], d['Xa'].shape[2], **kw).to(DEV)
    opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
    y = d['y']
    pw = t([(y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())])
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xv, Xa, yt = t(d['Xv']), t(d['Xa']), t(y)
    C = t(covs) if covs is not None else None
    W = t(wfeat) if wfeat is not None else None
    itr = np.where(tr)[0]

    def fwd(idx):
        if C is None:
            return net(Xv[idx], Xa[idx])
        return net(Xv[idx], Xa[idx], covs=C[idx], wfeat=W[idx])

    for _ in range(EP):
        net.train()
        perm = np.random.permutation(len(itr))
        for i in range(0, len(itr), BS):
            b = itr[perm[i:i + BS]]
            opt.zero_grad()
            lf(fwd(b), yt[b]).backward()
            opt.step()
    net.eval()
    ite = np.where(te)[0]
    with torch.no_grad():
        if hasattr(net, 'coord') and not hasattr(net, 'host'):
            rep = net.coord(C[ite], W[ite]).cpu().numpy()          # coordination 단독
        else:
            rep = net.host.features(Xv[ite], Xa[ite]).cpu().numpy() \
                if hasattr(net, 'host') else net.features(Xv[ite], Xa[ite]).cpu().numpy()
    return rep, y[ite]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--host', required=True)
    ap.add_argument('--pca', type=int, default=20)
    g = ap.parse_args()

    d = LOADERS[g.corpus]()
    tr, va, te = next(make_folds(d, seed=0))
    covs, wfeat = prep_covs(d, tr, g.pca)

    Hrep, yy = train_and_extract(g.host, d, tr, te)
    Crep, _ = train_and_extract('coordonly', d, tr, te, covs=covs, wfeat=wfeat)

    ph = probe_auc(Hrep, yy)
    pc = probe_auc(Crep, yy)
    print(f'PRIOR\t{g.corpus}\t{g.host}\tprobeHost={ph:.4f}\tprobeCoord={pc:.4f}\t'
          f'diff={pc - ph:+.4f}\tn_test={len(yy)}', flush=True)


if __name__ == '__main__':
    main()
