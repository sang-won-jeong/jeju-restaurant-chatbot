# -*- coding: utf-8 -*-
"""검색 방법 네 가지. 모두 같은 문서(식당 요약 텍스트 text2)를 색인해 방법만 비교한다."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _top(scores: np.ndarray, cand: np.ndarray | None, k: int) -> np.ndarray:
    """후보 안에서만 점수 상위 k개의 행 번호를 돌려준다."""
    if cand is None:
        return np.argsort(-scores)[:k]
    cand = np.asarray(cand)
    order = np.argsort(-scores[cand])[:k]
    return cand[order]


class Retriever:
    name = "base"

    def search(self, query: str, k: int, cand: np.ndarray | None = None) -> np.ndarray:
        """점수 내림차순 상위 k개의 행 번호. cand 를 주면 그 안에서만 고른다.

        실제 서비스가 고정질문(지역·목적)으로 후보를 먼저 거르고 그 안에서 검색하므로,
        평가도 같은 구조로 맞춘다. 식당 요약 텍스트에는 주소가 들어 있지 않아
        지역을 검색으로 맞히는 것은 애초에 불가능하다.
        """
        raise NotImplementedError


class RatingRetriever(Retriever):
    """A. 평점 순 — 질의를 보지 않는 기준선.

    모든 질의에 같은 답을 내므로, 다른 방법이 이걸 못 이기면 검색이 일을 안 한 것이다.
    """
    name = "A 평점순"

    def __init__(self, df):
        r = df["rating"].fillna(0).to_numpy()
        n = np.log1p(pd.to_numeric(df["total_reviews"], errors="coerce").fillna(0).to_numpy())
        self.score = r + 0.001 * n          # 평점 우선, 같으면 리뷰 많은 순

    def search(self, query, k, cand=None):
        return _top(self.score, cand, k)


class TfidfRetriever(Retriever):
    """B. TF-IDF 코사인 (#2 벡터 공간 모델).

    한국어는 띄어쓰기만으로 토큰이 잘 안 잡혀 문자 n-gram을 쓴다.
    형태소 분석기를 넣지 않아도 되고 조사 변화에도 덜 민감하다.
    """
    name = "B TF-IDF"

    def __init__(self, docs):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                   min_df=2, max_features=200_000, sublinear_tf=True)
        self.X = normalize(self.vec.fit_transform(docs))

    def search(self, query, k, cand=None):
        q = normalize(self.vec.transform([query]))
        return _top((self.X @ q.T).toarray().ravel(), cand, k)


class LsaRetriever(Retriever):
    """C. LSA — TF-IDF를 SVD로 압축 (#4).

    표면 어휘가 달라도 같은 주제면 가깝게 놓이는지 본다.
    """
    name = "C LSA"

    def __init__(self, docs, dim=300, seed=0):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                   min_df=2, max_features=200_000, sublinear_tf=True)
        X = self.vec.fit_transform(docs)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.Z = normalize(self.svd.fit_transform(X))

    def search(self, query, k, cand=None):
        q = normalize(self.svd.transform(self.vec.transform([query])))
        return _top(self.Z @ q.ravel(), cand, k)


class EmbeddingRetriever(Retriever):
    """D. 문장 임베딩 코사인 (#8).

    미리 만들어 둔 임베딩을 L2 정규화해 내적으로 검색한다.
    정규화하면 내적이 곧 코사인이고, 원본 코드가 쓰던 L2 거리와 달리 벡터 길이에 휘둘리지 않는다.

    대조군 D 는 **패딩 포함 평균**으로 만든 임베딩으로 고정한다. 예전에는 config.yaml 의
    faiss.text2_embeddings 를 따라갔는데, 그 설정이 마스크 적용 임베딩으로 바뀐 뒤로는
    D 와 E 가 같은 파일을 읽어 두 열의 점수가 완전히 같아졌다(D 0.399 vs E 0.467 비교가
    사라진다). 대조군은 설정이 바뀌어도 움직이지 않아야 한다.
    """
    name = "D 임베딩"
    DEFAULT_EMB = os.path.join("embeddings", "archive",
                               "updated_text2_kakao_restaurant_embeddings.npy")

    def __init__(self, emb_path=None, model_name=None, name=None):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
        emb_path = emb_path or os.path.join(ROOT, self.DEFAULT_EMB)
        if not os.path.exists(emb_path):     # 보관 파일이 없으면 설정값으로 (경고와 함께)
            emb_path = os.path.join(ROOT, cfg["faiss"]["text2_embeddings"])
            print(f"  ⚠ 대조군 D 의 수정 전 임베딩이 없어 설정값을 씁니다 → {emb_path}")
        self.model_name = model_name or cfg["model"]["embedding_model_name"]
        if name:
            self.name = name
        self.E = normalize(np.load(emb_path).astype("float32"))
        self._tok = self._mdl = None

    def _load(self):
        if self._mdl is None:
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._mdl = AutoModel.from_pretrained(self.model_name).eval()

    def embed(self, texts: list[str]) -> np.ndarray:
        self._load()
        b = self._tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            h = self._mdl(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()      # 패딩 토큰 제외
        v = (h * m).sum(1) / m.sum(1)
        return normalize(v.numpy())

    def search(self, query, k, cand=None):
        q = self.embed([query])[0]
        return _top(self.E @ q, cand, k)
