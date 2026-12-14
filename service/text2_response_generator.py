"""추천형 경로: 리뷰 속성 요약(text2) 임베딩 검색 → LLM 추천."""
import os
import re

import faiss
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from service.config import config, generate
from service.faiss_utils import embed_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EMB_CACHE = None
MAX_HISTORY = 6          # 대화 기록은 최근 3턴(질문+응답)만 넣는다

# ── 리뷰 추출 설정 (LLM 내부 판단용) ────────────────────────────────────────
_DATE = re.compile(r"^\s*\d{4}\.\d{1,2}\.\d{1,2}\.?:?\s*")
QUOTE_MIN = 15           # 이보다 짧으면 근거가 못 된다 ("맛있어요", "굿")
QUOTE_CUT = 150          # 판단 정확도를 위해 문맥이 잘리지 않도록 150자까지 확보
QUOTES_PER_PLACE = 3     # 직접 인용하지 않으므로 후보당 3개까지 참고용으로 제공


def split_reviews(raw) -> list[str]:
    """all_reviews 를 리뷰 단위로 나누고 날짜 접두를 떼어낸다."""
    if not isinstance(raw, str):
        return []
    return [s for s in (_DATE.sub("", p).strip() for p in raw.split(" | "))
            if len(s) >= QUOTE_MIN]


def pick_quotes(question: str, frame, k: int = QUOTES_PER_PLACE) -> dict:
    """후보마다 질문에 가까운 리뷰를 k개 고른다. {후보 인덱스: [리뷰, ...]}"""
    if "all_reviews" not in frame.columns or len(frame) == 0:
        return {}
    per_place = {i: split_reviews(r) for i, r in frame["all_reviews"].items()}
    corpus, owner = [], []
    for i, revs in per_place.items():
        corpus += revs
        owner += [i] * len(revs)
    if not corpus:
        return {}

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    sim = (vec.fit_transform(corpus) @ vec.transform([question]).T).toarray().ravel()
    owner = np.asarray(owner)

    out = {}
    for i in per_place:
        rows = np.flatnonzero(owner == i)
        if rows.size == 0:
            continue
        top = rows[np.argsort(-sim[rows])[:k]]
        out[i] = [corpus[r][:QUOTE_CUT] + ("…" if len(corpus[r]) > QUOTE_CUT else "")
                  for r in top]
    return out


def _embeddings() -> np.ndarray:
    """정규화된 임베딩을 한 번만 읽어 둔다."""
    global _EMB_CACHE
    if _EMB_CACHE is None:
        emb = np.load(os.path.join(ROOT, config["faiss"]["text2_embeddings"])).astype("float32")
        faiss.normalize_L2(emb)
        _EMB_CACHE = emb
    return _EMB_CACHE


def _history() -> list:
    """대화 기록은 사용자별로 따로 둔다."""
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

    df 의 인덱스 라벨을 임베딩 행 번호로 쓰므로, 적재한 데이터가 0..N-1 인덱스여야 한다
    (service/config.py 에서 reset_index 로 보장).
    with_scores=True 면 코사인 유사도를 `_sim` 열로 붙여 돌려준다.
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
    """상위 후보를 LLM 에 넣어 최대 3곳을 선별하고 깔끔한 형식으로 추천한다."""
    if len(top_15_restaurants) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"

    card_notes = card_notes or {}
    quotes = pick_quotes(user_input, top_15_restaurants)

    # 1. 후보 목록 구조화
    candidate_blocks = []
    for idx, (i, r) in enumerate(top_15_restaurants.iterrows(), 1):
        lines = [
            f"[{idx}] {r['restaurant_name']}",
            f"- 속성 요약: {r['text2']}",
            f"- 영업시간: {r['business_hours']}",
        ]
        if i in card_notes and card_notes[i]:
            lines.append(f"- 방문객 통계: {card_notes[i]}")
        for q in quotes.get(i, []):
            lines.append(f"- 내부 참고용 리뷰: {q}")
        candidate_blocks.append("\n".join(lines))

    all_descriptions = "\n\n".join(candidate_blocks)

    quote_rule = (
        "- **리뷰 직접 인용 금지:** '내부 참고용 리뷰'는 가게 분위기·메뉴를 파악하는 참고 자료로만 쓰고, "
        "최종 답변에는 따옴표(\"\")나 '~라는 리뷰처럼' 같은 표현을 절대 쓰지 마라.\n"
    ) if quotes else ""

    card_rule = (
        "- **방문객 통계 활용:** '방문객 통계'가 있는 경우, 요청 상황과 어울릴 때만 자연스럽게 반영하라.\n"
    ) if any(card_notes.values()) else ""

    history = _history()
    conversation_history = "\n".join(history[-MAX_HISTORY:])
    history_block = (
        f"<history>\n{conversation_history}\n</history>\n\n"
        if conversation_history.strip() else ""
    )

    # 2. 거절 금지 & 차선책 강제 프롬프트
    messages = (
        f"{history_block}"
        "<role>\n"
        "너는 어떤 까다로운 조건이 들어와도 주어진 후보 안에서 최선의 대안을 찾아내는 제주도 맛집 큐레이터야.\n"
        "</role>\n\n"
        "<rules>\n"
        "1. **거절 절대 금지 (최우선 규칙):** 후보 목록이 비어 있지 않은 한 **절대 '조건에 맞는 식당을 찾지 못했어요'라고 답하지 마라.** "
        "완벽히 일치하는 곳이 없더라도 후보 중에서 기피 요소(예: 특정 음식 싫어함)와 최악의 위생·서비스만 제외하고, "
        "**가장 무난하고 괜찮은 식당 1~3곳을 반드시 골라서 추천하라.**\n"
        "2. **최대 3곳 추천:** 조건에 잘 맞는 곳이 1~2곳뿐이면 억지로 3곳을 채우지 말고 그 1~2곳만 추천하라. "
        "만약 차선책을 추천할 때는 '요청하신 조건에 딱 맞는 곳은 부족하지만, 대신 편하게 방문하기 좋은 곳들을 골랐어요'처럼 솔직하게 안내하고 해당 가게의 실제 장점만 설명하라.\n"
        "3. **사실 기반 매칭:** 가게의 실제 속성과 정반대되는 거짓 이유를 지어내지 마라.\n"
        "4. **조건 우선순위:** <user_request>의 자연어 상황과 뒤에 붙은 부가 조건(요일·시간대·인원)이 충돌하면 자연어 상황을 우선하라.\n"
        f"{quote_rule}"
        f"{card_rule}"
        "5. **레이아웃 엄수:** 반드시 아래 출력 예시처럼 **가게 이름 줄과 추천 이유 줄을 완전히 분리**해서 작성하라.\n"
        "</rules>\n\n"
        f"<candidates>\n{all_descriptions}\n</candidates>\n\n"
        f"<user_request>\n{user_input}\n</user_request>\n\n"
        "<output_instructions>\n"
        "먼저 <screening> 태그 안에 기피 음식·영업시간·분위기를 기준으로 후보를 3~4줄로 점검한 뒤 </screening>을 닫고, "
        "사용자에게 보여줄 최종 답변만 아래 출력 예시와 똑같은 형식으로 작성하라.\n\n"
        "[출력 예시]\n"
        "교수님과 함께 편안하게 식사하기 좋은 곳들로 골라보았어요.\n\n"
        "---\n\n"
        "### 1. 식당이름\n"
        "**영업시간:** 11:00 - 21:00\n\n"
        "갈치조림과 정갈한 한식을 즐길 수 있는 곳으로, 회를 드시지 않아도 만족스럽게 식사할 수 있습니다. 매장이 깔끔하고 차분해 여럿이 대화 나누기 좋습니다.\n\n"
        "---\n\n"
        "### 2. 식당이름\n"
        "**영업시간:** 12:00 - 22:00\n\n"
        "다양한 구이류와 밑반찬이 잘 나오는 식당입니다. 좌석 간격이 여유로워 연구실 회식 자리로 무난하게 방문하기 좋습니다.\n"
        "</output_instructions>"
    )

    try:
        response = generate(messages)
        if not response:
            return "추천에 필요한 정보가 부족해요. 다시 구체적으로 질문해주세요!"

        response = re.sub(r"<screening>.*?</screening>\s*", "", response, flags=re.DOTALL).strip()
        response = clean_text(response)

        # 거절성 답변이 히스토리에 쌓여 다음 턴을 오염시키는 것을 방지
        if "찾지 못했어요" not in response:
            history.append(f"질문: {user_input}")
            history.append(f"응답: {response}")
            del history[:-MAX_HISTORY]

        return response
    except Exception as e:
        print(f"[recommend] {type(e).__name__}: {e}")
        raise
