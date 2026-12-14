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


# ── 검색용 쿼리 보정 (임베딩 & TF-IDF 오염 방지) ──────────────────────────
# 대상 단어 뒤에 부정·이별 서술어가 따라오는 경우만 제거 (긍정 맥락은 유지)
_NEGATION_TARGETS = re.compile(
    r"(남자친구|여자친구|애인|연인|커플|데이트|단체|회식|아이|가족)(랑|와|과|은|는|이|가)?\s*.{0,6}?"
    r"(헤어졌\S*|이별\S*|말고|빼고|제외\S*|아니라|싫\S*)"
)

_EMOTION_EXPANSION = [
    (re.compile(r"헤어졌|이별|실연|차였"), "혼자 조용히 아늑한 분위기 차분한 혼밥 위로"),
    (re.compile(r"우울|슬퍼|속상|눈물|울적|허전"), "아늑한 분위기 따뜻한 음식 힐링 조용한 혼밥"),
    (re.compile(r"지쳐|힘들|스트레스|피곤|번아웃"), "편안한 분위기 조용한 힐링 맛있는 음식 기분전환"),
    (re.compile(r"혼자\s*있|혼자\s*갈|혼자\s*먹|조용히\s*있"), "혼밥 1인 식사 조용한 아늑한 바테이블"),
]


def _normalize_search_query(user_input: str) -> str:
    """임베딩 및 TF-IDF 검색 전에 부정어·감정 서술어를 공간/분위기 키워드로 변환한다."""
    if not user_input:
        return ""

    q = _NEGATION_TARGETS.sub(" ", user_input)

    expansions = [
        keywords for pattern, keywords in _EMOTION_EXPANSION
        if pattern.search(user_input)
    ]
    if expansions:
        q = f"{q} {' '.join(expansions)}"

    return re.sub(r"\s+", " ", q).strip()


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
    """고정질문으로 걸러진 df 안에서 질의와 가까운 식당 상위 top_k 개."""
    emb = _embeddings()
    rows = np.asarray(df.index.tolist(), dtype=int)
    if len(rows) == 0:
        return df.head(0)
    if rows.max() >= len(emb):
        raise IndexError("데이터 인덱스가 임베딩 행 수를 넘습니다. reset_index 여부를 확인하세요.")

    sub = np.ascontiguousarray(emb[rows])
    index = faiss.IndexFlatIP(sub.shape[1])      # 정규화돼 있으므로 내적 = 코사인
    index.add(sub)

    search_query = _normalize_search_query(user_input)
    q = embed_text(search_query).reshape(1, -1).astype("float32")
    sims, idx = index.search(q, min(top_k, len(rows)))
    out = df.iloc[idx[0]]
    return out.assign(_sim=sims[0]) if with_scores else out


_CONDITION = re.compile(
    "제주시|서귀포|애월|한림|한경|조천|구좌|성산|표선|남원|안덕|대정|우도|중문|함덕|월정|협재|"
    "읍|면|동네|시내|근처|"
    "맛집|식당|카페|술집|횟집|고깃집|빵집|베이커리|디저트|브런치|"
    "흑돼지|고기|해산물|회|물회|갈치|성게|전복|국수|고기국수|해장|한식|중식|일식|양식|분식|"
    "초밥|파스타|피자|치킨|햄버거|커피|차|빵|케이크|술|막걸리|맥주|와인|밥|"
    "주차|뷰|바다|오션|야경|노을|룸|예약|웨이팅|가성비|혼밥|포장|배달"
)


def _has_condition(text: str) -> bool:
    return bool(_CONDITION.search(text or ""))


def recommend_restaurant_from_subset(user_input, top_15_restaurants, card_notes=None):
    """상위 후보를 LLM 에 넣어 3곳을 고르게 한다."""
    if len(top_15_restaurants) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"

    card_notes = card_notes or {}
    search_query = _normalize_search_query(user_input)
    quotes = pick_quotes(search_query, top_15_restaurants)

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
            lines.append(f"- 참고용 리뷰: {q}")
        candidate_blocks.append("\n".join(lines))

    all_descriptions = "\n\n".join(candidate_blocks)

    # 2. 조건별 세부 규칙 조립
    quote_rule = (
        "- **리뷰 활용 및 인용 금지 규칙:** 각 후보의 '참고용 리뷰'는 네가 식당의 실제 분위기, 장단점, "
        "사용자 요청과의 적합도를 정확히 판단하기 위한 **내부 참고 자료**다. "
        "최종 추천 답변에는 **리뷰 원문을 따옴표(\"\")로 직접 인용하거나 문장을 그대로 옮겨 적지 마라.** "
        "대신 리뷰와 속성 요약에서 파악한 핵심 장점만 네 말로 자연스럽게 풀어서 추천 이유를 작성하라. "
        "또한 참고용 리뷰에 불만·불편 내용이 섞여 있다면 그 식당은 추천에서 제외하라.\n"
    ) if quotes else ""

    card_rule = (
        "- **방문객 통계 활용:** '방문객 통계'가 있는 경우, 요청 상황과 어울릴 때만 추천 이유에 자연스럽게 반영하라.\n"
    ) if any(card_notes.values()) else ""

    match_rule = (
        "- **매칭 엄격도:** 사용자 요청(지역·메뉴·목적 등)에 실제로 부합하는 식당만 선별하라. "
        "조건에 맞는 곳이 3곳 미만이면 맞는 곳만 추천하고, 0곳이면 억지로 고르지 말고 "
        "'요청하신 조건에 맞는 식당을 찾지 못했어요'라고 답한 뒤 조건 완화를 안내하라.\n"
        if _has_condition(user_input) else
        "- **기분·상황 기반 추천 (거절 절대 금지):** 지역이나 메뉴 지정 없이 기분·상황만 묘사된 요청이다. "
        "후보에 '혼밥', '이별' 같은 단어가 직접 없더라도 **절대 추천을 거절하거나 비우지 마라.** "
        "속성 요약과 참고용 리뷰를 종합해 분위기가 차분하거나 아늑한 곳, 혼자 머물러도 부담 없는 곳, "
        "기분 전환하기 좋은 곳을 유연하게 해석해 **반드시 3곳**을 선정하고 공감하는 어조로 추천하라.\n"
    )

    history = _history()
    conversation_history = "\n".join(history[-MAX_HISTORY:])
    history_block = (
        f"<history>\n{conversation_history}\n</history>\n\n"
        if conversation_history.strip() else ""
    )

    # 3. 구조화된 프롬프트 (LLM 에는 원본 user_input 전달)
    messages = (
        f"{history_block}"
        "<role>\n"
        "너는 사용자의 상황과 취향에 맞춰 제주도 식당을 정확하게 선별해 추천하는 전문가야.\n"
        "</role>\n\n"
        "<rules>\n"
        "1. **후보 한정:** 반드시 <candidates> 목록 안에 있는 식당 중에서만 최대 3곳을 중복 없이 골라라.\n"
        "2. **품질 필터링:** 속성 요약에서 종합 평가가 '불만족'·'실망'이거나 위생이 '불결', 서비스가 '최악'인 곳은 사용자가 명시적으로 원하지 않는 한 무조건 제외하라.\n"
        "3. **조건 우선순위:** <user_request>에 자연어 상황과 부가 조건(요일·시간대·인원 등)이 함께 들어올 때 둘이 충돌하면, 사용자가 직접 서술한 자연어 상황을 최우선으로 따르라.\n"
        f"{match_rule}"
        f"{quote_rule}"
        f"{card_rule}"
        "4. **출력 금지 사항:** 응답 첫머리에 '질문:', '응답:' 같은 말머리를 붙이지 말고, 리뷰 원문 직접 인용(따옴표 사용)을 절대 하지 마라.\n"
        "</rules>\n\n"
        f"<candidates>\n{all_descriptions}\n</candidates>\n\n"
        f"<user_request>\n{user_input}\n</user_request>\n\n"
        "<output_instructions>\n"
        "먼저 <screening> 태그 안에 후보별 탈락 사유(품질 불량, 부정 리뷰, 조건 불일치)와 최종 선정 3곳의 판단 근거를 3~4줄로 짧게 점검한 뒤, "
        "</screening>을 닫고 사용자에게 보여줄 최종 추천 답변만 작성하라.\n\n"
        "최종 추천은 리뷰 직접 인용 없이 아래 형식으로 깔끔하게 작성하라:\n"
        "**1. 식당이름** (영업시간)\n"
        "- 추천 이유 (속성 요약과 리뷰에서 파악된 분위기·특징을 자연스럽게 요약)\n"
        "</output_instructions>"
    )

    try:
        response = generate(messages)
        if not response:
            return "추천에 필요한 정보가 부족해요. 다시 구체적으로 질문해주세요!"

        # 내부 검증용 <screening> 블록 제거 후 사용자 출력만 남김
        response = re.sub(r"<screening>.*?</screening>\s*", "", response, flags=re.DOTALL).strip()
        response = clean_text(response)

        history.append(f"질문: {user_input}")
        history.append(f"응답: {response}")
        del history[:-MAX_HISTORY]
        return response
    except Exception as e:
        print(f"[recommend] {type(e).__name__}: {e}")
        raise
