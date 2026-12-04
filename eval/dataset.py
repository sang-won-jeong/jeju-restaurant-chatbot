# -*- coding: utf-8 -*-
"""평가용 데이터 적재와 정답 생성.

정답은 손으로 식당을 고르지 않고 **조건식**으로 정의한다.
질의마다 지역 · 업종 · 속성 조건을 적어두면, 그 조건을 모두 만족하는 식당이 정답이 된다.
이렇게 해야 질의를 추가할 때 사람이 7,049곳을 뒤지지 않아도 되고, 기준이 흔들리지 않는다.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# keyword 컬럼은 "1. 분위기: 편안함\n2. 동행 대상: 가족..." 형태의 15줄 텍스트
_KEYWORD_LINE = re.compile(r"(\d{1,2})\.\s*([^:]+):\s*([^\n]+)")
_RATING = re.compile(r"([\d.]+)\s*점")

ATTRS = [
    "분위기", "동행 대상", "음식 맛", "음식 양", "서비스",
    "가격 대비 만족도", "위생 상태", "주차 및 접근성", "재방문 의향", "인기 메뉴",
    "음료 및 디저트", "가족/아이 친화성", "기념일에 적합한 장소", "혼잡도", "종합 평가",
]


def parse_keyword(text: str) -> dict[str, str]:
    """keyword 텍스트를 {속성명: 값} 으로."""
    if not isinstance(text, str):
        return {}
    return {name.strip(): val.strip() for _, name, val in _KEYWORD_LINE.findall(text)}


def parse_rating(text) -> float | None:
    """'4.6점' → 4.6, '정보 없음' → None."""
    if not isinstance(text, str):
        return None
    m = _RATING.search(text)
    return float(m.group(1)) if m else None


def load_restaurants() -> pd.DataFrame:
    """식당 데이터를 읽고 평가에 쓸 파생 컬럼을 붙인다."""
    path = os.path.join(ROOT, "data", "crawled_kakao_restaurant_with_address_map_text2.csv")
    df = pd.read_csv(path)
    df = df.reset_index(drop=True)          # 임베딩 행 순서와 1:1로 맞추기 위해 반드시 0..N-1
    df["rating"] = df["overall_rating"].map(parse_rating)
    df["attrs"] = df["keyword"].map(parse_keyword)
    for a in ATTRS:
        df[f"a_{a}"] = df["attrs"].map(lambda d, a=a: d.get(a, ""))
    df["address_map"] = df["address_map"].fillna("")
    df["category"] = df["category"].fillna("")
    return df


@dataclass
class Query:
    qid: str
    text: str                                  # 사용자가 실제로 칠 법한 문장
    region: list[str] = field(default_factory=list)       # address_map 부분 일치
    category_any: list[str] = field(default_factory=list)  # category 부분 일치 (하나라도)
    attr_any: dict[str, list[str]] = field(default_factory=dict)   # 속성값 부분 일치 (하나라도)
    attr_none: dict[str, list[str]] = field(default_factory=dict)  # 이 값이면 제외
    min_reviews: int = 5                       # 리뷰가 너무 적으면 판단 근거가 약해 제외
    note: str = ""


def load_queries(path: str | None = None) -> list[Query]:
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "queries.yaml")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return [Query(**q) for q in raw]


def ground_truth(df: pd.DataFrame, q: Query) -> pd.Index:
    """질의 조건을 모두 만족하는 식당의 행 번호."""
    m = pd.Series(True, index=df.index)
    if q.region:
        m &= df["address_map"].apply(lambda s: any(r in s for r in q.region))
    if q.category_any:
        m &= df["category"].apply(lambda s: any(c in s for c in q.category_any))
    for attr, vals in q.attr_any.items():
        m &= df[f"a_{attr}"].apply(lambda s, vals=vals: any(v in s for v in vals))
    for attr, vals in q.attr_none.items():
        m &= ~df[f"a_{attr}"].apply(lambda s, vals=vals: any(v in s for v in vals))
    if q.min_reviews:
        m &= pd.to_numeric(df["total_reviews"], errors="coerce").fillna(0) >= q.min_reviews
    return df.index[m]


def hard_negatives(df: pd.DataFrame, q: Query, gt: pd.Index) -> pd.Index:
    """지역·업종은 맞지만 속성 조건을 어기는 식당.

    검색이 '지역과 메뉴만 보고' 고르면 걸려드는 후보들이라, 속성을 실제로 읽는지 가린다.
    """
    m = pd.Series(True, index=df.index)
    if q.region:
        m &= df["address_map"].apply(lambda s: any(r in s for r in q.region))
    if q.category_any:
        m &= df["category"].apply(lambda s: any(c in s for c in q.category_any))
    m &= pd.to_numeric(df["total_reviews"], errors="coerce").fillna(0) >= q.min_reviews
    return df.index[m].difference(gt)
