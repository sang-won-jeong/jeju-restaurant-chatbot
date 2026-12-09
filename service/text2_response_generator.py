"""추천형 경로: 리뷰 속성 요약(text2) 임베딩 검색 → LLM 추천."""
import os
import re

import faiss
import numpy as np

from service.config import config, generate
from service.faiss_utils import embed_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EMB_CACHE = None
MAX_HISTORY = 6          # 대화 기록은 최근 3턴(질문+응답)만 넣는다


def _embeddings() -> np.ndarray:
    """정규화된 임베딩을 한 번만 읽어 둔다.

    원본은 요청마다 .npy 를 다시 읽고 인덱스를 새로 만들었다. 21MB를 매번 읽는 셈이라 느리다.
    """
    global _EMB_CACHE
    if _EMB_CACHE is None:
        emb = np.load(os.path.join(ROOT, config["faiss"]["text2_embeddings"])).astype("float32")
        faiss.normalize_L2(emb)
        _EMB_CACHE = emb
    return _EMB_CACHE


def _history() -> list:
    """대화 기록은 사용자별로 따로 둔다.

    원본은 모듈 전역 리스트에 쌓았다. Streamlit 은 한 프로세스를 모든 접속자가 공유하므로
    다른 사람의 대화가 내 프롬프트에 섞여 들어가고, 기록이 무한히 늘어난다.
    """
    try:
        import streamlit as st
        return st.session_state.setdefault("multi_turn_context", [])
    except Exception:
        global _FALLBACK_HISTORY
        try:
            return _FALLBACK_HISTORY
        except NameError:
            _FALLBACK_HISTORY = []
            return _FALLBACK_HISTORY


def clean_text(text: str) -> str:
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    text = re.sub(r"~(.*?)~", r"\1", text)
    text = re.sub(r'\*\*"(.*?)"\*\*', r'<b>"\1"</b>', text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    return text


def text2faiss(user_input, df, top_k=15, with_scores=False):
    """고정질문으로 걸러진 df 안에서 질의와 가까운 식당 상위 top_k 개.

    df 의 인덱스 라벨을 임베딩 행 번호로 쓰므로, 원본 데이터가 0..N-1 인덱스여야 한다
    (service/config.py 에서 reset_index 로 보장).
    with_scores=True 면 코사인 유사도를 `_sim` 열로 붙여 돌려준다(카드 데이터 재정렬용).
    """
    emb = _embeddings()
    rows = np.asarray(df.index.tolist(), dtype=int)
    if len(rows) == 0:
        return df.head(0)
    if rows.max() >= len(emb):
        raise IndexError("데이터 인덱스가 임베딩 행 수를 넘습니다. reset_index 여부를 확인하세요.")

    sub = np.ascontiguousarray(emb[rows])
    index = faiss.IndexFlatIP(sub.shape[1])      # 정규화돼 있으므로 내적 = 코사인
    index.add(sub)

    q = embed_text(user_input).reshape(1, -1).astype("float32")
    sims, idx = index.search(q, min(top_k, len(rows)))
    out = df.iloc[idx[0]]
    return out.assign(_sim=sims[0]) if with_scores else out


def recommend_restaurant_from_subset(user_input, top_15_restaurants, card_notes=None):
    """상위 후보를 LLM 에 넣어 3곳을 고르게 한다.

    후보는 리뷰 '유사도'로만 뽑혀서, 질문과 비슷하지만 평이 나쁜 곳도 섞인다
    (제주 식당 중 약 19%가 리뷰 요약의 종합 평가가 '불만족', 약 10%가 위생 '불결').
    후보에서 아예 빼면 조건에 맞는 곳이 사라질 수 있어, LLM 이 고를 때 피하도록 지시한다.

    card_notes: {후보 인덱스: "주 고객층 40대(31%)"} — 있으면 각 식당 설명 뒤에 붙이고
    추천 이유에 근거로 쓰게 한다. 비거나 None 이면 원래 동작과 같다
    (service/card_stats.describe 가 만든다).
    """
    if len(top_15_restaurants) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"

    card_notes = card_notes or {}
    all_descriptions = "\n\n".join(
        f"{r['restaurant_name']} / {r['text2']} (영업 시간: {r['business_hours']})"
        + (f" [카드 결제 데이터: {card_notes[i]}]" if card_notes.get(i) else "")
        for i, r in top_15_restaurants.iterrows()
    )
    card_rule = (
        "식당 정보에 [카드 결제 데이터]가 있으면, 추천 이유 끝에 주 고객층을 "
        "'카드 결제 데이터 기준'이라고 밝히고 짧게 덧붙여줘. "
        "데이터가 없는 식당은 수치를 지어내지 마. "
    ) if card_notes else ""
    history = _history()
    conversation_history = "\n".join(history[-MAX_HISTORY:])

    messages = (
        f"{conversation_history}\n"
        "너는 사용자의 상황에 맞는 제주도 맛집을 추천하는 챗봇이야. "
        f"{all_descriptions}\n"
        f"위는 각 식당의 이름과 정보야. 사용자가 '{user_input}'이라고 요청했을 때, "
        "이 목록에 있는 식당만 검토해서 추천할 식당 3곳을 골라줘. "
        "각 식당을 추천하는 이유도 리뷰 내용에 근거해 설명해줘. 추천 식당은 서로 겹치지 않게 해줘. "
        "종합 평가가 '불만족'·'실망'이거나 위생 상태가 '불결', 서비스가 '최악'인 식당은 "
        "사용자가 따로 원하지 않는 한 추천하지 마. "
        "단, 요청과 실제로 맞는 식당만 골라. 맞는 곳이 3곳보다 적으면 그 수만큼만 추천하고, "
        "하나도 없으면 억지로 고르지 말고 '요청하신 조건에 맞는 식당을 찾지 못했어요'라고 답한 뒤 "
        "조건을 바꿔보라고 짧게 안내해줘. "
        f"{card_rule}"
    )

    try:
        response = generate(messages)
        if not response:
            return "추천에 필요한 정보가 부족해요. 다시 구체적으로 질문해주세요!"
        response = clean_text(response)
        history.append(f"질문: {user_input}")
        history.append(f"응답: {response}")
        del history[:-MAX_HISTORY]           # 기록이 무한히 늘지 않게 자른다
        return response
    except Exception as e:
        # API 오류(키·혼잡·한도)를 "정보 부족"으로 덮으면 원인을 알 수 없다. main.py 로 올린다.
        print(f"[recommend] {type(e).__name__}: {e}")
        raise
