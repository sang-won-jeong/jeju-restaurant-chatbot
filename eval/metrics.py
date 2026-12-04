# -*- coding: utf-8 -*-
"""검색 평가 지표 (강의 #9가 쓰는 것과 같은 계열)."""
from __future__ import annotations
import numpy as np


def hit_at_k(ranked: np.ndarray, gt: set, k: int) -> float:
    """상위 k개 안에 정답이 하나라도 있으면 1."""
    return float(any(r in gt for r in ranked[:k]))


def precision_at_k(ranked: np.ndarray, gt: set, k: int) -> float:
    return sum(r in gt for r in ranked[:k]) / k


def ndcg_at_k(ranked: np.ndarray, gt: set, k: int) -> float:
    """정답이면 1, 아니면 0인 이진 적합도 기준 nDCG."""
    dcg = sum((1.0 / np.log2(i + 2)) for i, r in enumerate(ranked[:k]) if r in gt)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(gt))))
    return dcg / ideal if ideal else 0.0


def first_hit_rank(ranked: np.ndarray, gt: set) -> int | None:
    """첫 정답이 몇 등인지 (1부터). 없으면 None."""
    for i, r in enumerate(ranked, 1):
        if r in gt:
            return i
    return None
