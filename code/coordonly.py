"""coordination 단독 모델을 등록한다.

목적: 지금 예측 지표는 **이식 모델을 학습한 뒤** coord 표현을 뽑아 재므로 사후 설명이다.
      coordination 인코더를 host 없이 단독 학습하면(32K 파라미터) **붙이기 전에** 잴 수 있어
      진짜 사전 예측이 된다.
"""
p = 'bench/models.py'
s = open(p).read()

old = "REGISTRY = dict(REGISTRY_BASE)"
new = '''class CoordOnly(nn.Module):
    """coordination 브랜치만으로 분류. host 없이 단독 학습해 표현 품질을 잰다."""

    needs_covs = True

    def __init__(self, dv, da, mode='full', d=20, out=16):
        super().__init__()
        self.coord = CoordBranch(d=d, out=out, mode=mode)
        self.cls = nn.Sequential(nn.Linear(self.coord.odim, 64), nn.ReLU(),
                                 nn.Dropout(0.5), nn.Linear(64, 1))

    def forward(self, xv, xa, covs=None, wfeat=None):
        return self.cls(self.coord(covs, wfeat)).squeeze(-1)


def _mk_coordonly(mode):
    def f(dv, da, **kw):
        return CoordOnly(dv, da, mode=mode, **kw)
    f.needs_covs = True
    return f


REGISTRY = dict(REGISTRY_BASE)
REGISTRY['coordonly'] = _mk_coordonly('full')'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w').write(s)
import ast
ast.parse(s)
print('CoordOnly 등록 (syntax ok)')
