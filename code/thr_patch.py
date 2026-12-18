"""검증셋 기반 임계값 선택을 위해 fit_eval 이 검증 예측도 반환하도록 한다.

동기: 지금 F1 은 임계값 0.5 고정이다. 그런데 coordination 모듈은 판별력(AUC)을 올리되
      작동점을 이동시키므로, 고정 임계값이 그 이득을 가린다.
      임계값을 **검증셋에서** 고르면 시험셋을 보지 않으므로 정당하며,
      AUC 이득이 F1 이득으로 이어지는지 확인할 수 있다.
"""
p = 'bench/run.py'
s = open(p).read()
n = 0

old = "    itr = np.where(tr)[0]; iva = np.where(va)[0]; ite = np.where(te)[0]\n    best, bp, bep = -1, None, -1"
new = "    itr = np.where(tr)[0]; iva = np.where(va)[0]; ite = np.where(te)[0]\n    best, bp, bpv, bep = -1, None, None, -1"
assert old in s, 'init'; s = s.replace(old, new); n += 1

old = """        if a > best:
            best, bp, bep = a, pt, ep"""
new = """        if a > best:
            best, bp, bpv, bep = a, pt, pv, ep"""
assert old in s, 'update'; s = s.replace(old, new); n += 1

old = """    if bp is None:
        with torch.no_grad():
            bp = torch.sigmoid(fwd(ite)).cpu().numpy()"""
new = """    if bp is None:
        with torch.no_grad():
            bp = torch.sigmoid(fwd(ite)).cpu().numpy()
            bpv = torch.sigmoid(fwd(iva)).cpu().numpy()"""
assert old in s, 'fallback'; s = s.replace(old, new); n += 1

old = "    return bp, ite, nparams(net), early_preds, seg_preds"
new = "    return bp, ite, nparams(net), early_preds, seg_preds, (bpv, iva)"
assert old in s, 'return'; s = s.replace(old, new); n += 1

old = """            p, ite, npar, eprd, sprd = fit_eval(a.model, d, tr, va, te, s, covs=cw[0], wfeat=cw[1],
                                                early=fracs, pca_dim=a.pca, segs=segl)"""
new = """            p, ite, npar, eprd, sprd, _vp = fit_eval(a.model, d, tr, va, te, s, covs=cw[0], wfeat=cw[1],
                                                     early=fracs, pca_dim=a.pca, segs=segl)"""
assert old in s, 'main call'; s = s.replace(old, new); n += 1

open(p, 'w').write(s)
import ast; ast.parse(s)
print(f'run.py 패치 {n}곳 (syntax ok)')
