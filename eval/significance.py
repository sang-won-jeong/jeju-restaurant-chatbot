# -*- coding: utf-8 -*-
"""방법 간 차이가 질의 표본 때문에 생긴 우연인지 확인한다.

질의 52개는 많지 않아 평균만 보고 "A가 B보다 낫다"고 말하면 위험하다.
같은 질의에 두 방법을 모두 돌렸으므로 쌍체(paired) 부트스트랩으로 차이의 구간을 구한다.
구간이 0을 걸치면 "이 표본으로는 우열을 말할 수 없다"는 뜻이다.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "per_query.csv")
METRIC = sys.argv[1] if len(sys.argv) > 1 else "nDCG@5"
B = 10000
rng = np.random.default_rng(0)

df = pd.read_csv(RES)
piv = df.pivot(index="qid", columns="방법", values=METRIC)
methods = list(piv.columns)
n = len(piv)
print(f"지표 {METRIC} · 질의 {n}개 · 부트스트랩 {B:,}회\n")
print(f"{'비교':28s} {'평균차':>8s} {'95% 구간':>20s}   판정")

for a, b in itertools.combinations(methods, 2):
    d = (piv[a] - piv[b]).to_numpy()
    idx = rng.integers(0, n, size=(B, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = "차이 있다고 보기 어려움" if lo <= 0 <= hi else ("앞이 우위" if lo > 0 else "뒤가 우위")
    print(f"{a:12s} vs {b:12s} {d.mean():+8.3f}  [{lo:+.3f}, {hi:+.3f}]   {verdict}")
