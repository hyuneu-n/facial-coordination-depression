"""중복 모달리티 그룹 분할.

같은 녹화가 서로 다른 행으로 중복되면 분할 밖 평가가 오염된다.
영상 또는 음향 입력이 완전히 같은 행들을 연결 성분으로 묶어 한 분할에 가둔다.
구현은 relation_20261020/relation_core.py 의 duplicate_groups 와 동일하다.
"""
import hashlib
import numpy as np


def duplicate_groups(v, a):
    if len(v) != len(a):
        raise ValueError('different row counts')
    parents = np.arange(len(v))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return int(i)

    seen = {}
    for i, (visual, audio) in enumerate(zip(v, a)):
        for kind, x in (('v', visual), ('a', audio)):
            if not np.isfinite(x).all():
                raise ValueError('nonfinite input')
            # 전부 0인 상수 특징은 녹화 신원을 담지 않는다.
            if np.std(x) < 1e-8:
                continue
            key = (kind, hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest())
            if key in seen:
                ra, rb = find(i), find(seen[key])
                parents[max(ra, rb)] = min(ra, rb)
            else:
                seen[key] = i
    return np.array([str(find(i)) for i in range(len(v))])
