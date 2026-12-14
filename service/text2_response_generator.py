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

# ── 추천 근거로 인용할 리뷰 고르기 ──────────────────────────────────────────
# 지금까지 LLM 에 넘어가던 것은 text2(속성 요약)뿐이었다. 거기엔 "분위기: 편안함"처럼
# 라벨만 있고 손님이 쓴 문장이 없는데도 프롬프트는 "리뷰 내용에 근거해 설명해줘"라고 시켰다.
# 볼 수 없는 것을 근거로 대라고 시킨 셈이라, 추천 이유가 라벨을 말로 풀어쓴 것에 그쳤다.
# 원문 리뷰 129,742건은 데이터에 있는데 서비스 경로가 한 번도 읽지 않았다.
#
# all_reviews 형식: '2024.08.16.: 리뷰내용 | 2023.08.29.: 리뷰내용'
# 날짜 접두는 조각 54,809개 중 54,581개에 붙어 있다.
_DATE = re.compile(r"^\s*\d{4}\.\d{1,2}\.\d{1,2}\.?:?\s*")
QUOTE_MIN = 15           # 이보다 짧으면 근거가 못 된다 ("맛있어요", "굿")
QUOTE_CUT = 120          # 프롬프트에 넣을 때 자르는 길이 (리뷰 중앙값 53자, 최대 1,876자)
QUOTES_PER_PLACE = 2


def split_reviews(raw) -> list[str]:
    """all_reviews 를 리뷰 단위로 나누고 날짜 접두를 떼어낸다."""
    if not isinstance(raw, str):
        return []
    return [s for s in (_DATE.sub("", p).strip() for p in raw.split(" | "))
            if len(s) >= QUOTE_MIN]


def pick_quotes(question: str, frame, k: int = QUOTES_PER_PLACE) -> dict:
    """후보마다 질문에 가까운 리뷰를 k개 고른다. {후보 인덱스: [리뷰, ...]}

    유사도는 TF-IDF 문자 n-gram 코사인(강의 #2 벡터 공간 모델). 한국어는 띄어쓰기로 토큰이
    잘 안 잡혀 문자 n-gram 을 쓴다 (eval/retrievers.py 의 대조군 B 와 같은 설정).

    임베딩(#8)을 쓰지 않는 이유는 응답 속도다. 후보 15곳이면 리뷰가 수백 건이라 문장마다
    모델을 돌리면 응답이 몇 초 더 걸린다. 가게를 고르는 검색은 임베딩이 맡고(0.467),
    고른 가게 안에서 어느 문장을 인용할지만 TF-IDF 로 정한다.

    IDF 는 후보들의 리뷰만으로 계산한다. 그래야 '맛있어요'처럼 어디에나 나오는 말의 가중치가
    낮아지고, 질문에 걸리는 말('주차', '조용', '아이')이 높아진다. 요약문에는 거의 없던
    이런 표현이 원문에는 있다 (주차 27.7%, 아이 19.1%, 점심 17.1%, 혼자 14.3% 의 가게).
    """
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
    """정규화된 임베딩을 한 번만 읽어 둔다.

    요청마다 .npy 를 다시 읽고 인덱스를 새로 만들면 21MB 를 매번 읽는 셈이라 느리다.
    """
    global _EMB_CACHE
    if _EMB_CACHE is None:
        emb = np.load(os.path.join(ROOT, config["faiss"]["text2_embeddings"])).astype("float32")
        faiss.normalize_L2(emb)
        _EMB_CACHE = emb
    return _EMB_CACHE


def _history() -> list:
    """대화 기록은 사용자별로 따로 둔다.

    모듈 전역 리스트에 쌓으면 안 된다. Streamlit 은 한 프로세스를 모든 접속자가 공유하므로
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


# 질문에 '맞춰 볼 조건'이 들어 있는가 — 지역·업종·메뉴·가게 특성 중 하나라도 있으면 있다고 본다.
# 목록 방식이라 빠지는 말이 있을 수 있는데, 못 잡으면 분위기로 3곳을 고르는 쪽으로 가므로
# 추천이 비는 일은 생기지 않는다.
_CONDITION = re.compile(
    "제주시|서귀포|애월|한림|한경|조천|구좌|성산|표선|남원|안덕|대정|우도|중문|함덕|월정|협재|"
    "읍|면|동네|시내|근처|"
    "맛집|식당|카페|술집|횟집|고깃집|빵집|베이커리|디저트|브런치|"
    "흑돼지|고기|해산물|회|물회|갈치|성게|전복|국수|고기국수|해장|한식|중식|일식|양식|분식|"
    "초밥|파스타|피자|치킨|햄버거|커피|차|빵|케이크|술|막걸리|맥주|와인|밥|"
    "주차|뷰|바다|오션|야경|노을|룸|예약|웨이팅|가성비|혼밥|포장|배달")


def _has_condition(text: str) -> bool:
    return bool(_CONDITION.search(text or ""))


def recommend_restaurant_from_subset(user_input, top_15_restaurants, card_notes=None):
    if len(top_15_restaurants) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"

    card_notes = card_notes or {}
    quotes = pick_quotes(user_input, top_15_restaurants)

    # 1. 후보 목록을 번호와 구조화된 항목으로 정리 (card_notes 포함)
    candidate_blocks = []
    for idx, (i, r) in enumerate(top_15_restaurants.iterrows(), 1):
        lines = [
            f"[{idx}] {r['restaurant_name']}",
            f"- 요약: {r['text2']}",
            f"- 영업시간: {r['business_hours']}",
        ]
        if i in card_notes and card_notes[i]:
            lines.append(f"- 방문객 통계: {card_notes[i]}")
        for q in quotes.get(i, []):
            lines.append(f'- 실제 리뷰: "{q}"')
        candidate_blocks.append("\n".join(lines))

    all_descriptions = "\n\n".join(candidate_blocks)

    # 2. 조건별 세부 규칙 조립
    quote_rule = (
        "- **리뷰 인용 규칙:** 후보에 '실제 리뷰'가 있다면 추천 이유에 1~2개를 원문 그대로 따옴표로 인용해 근거로 제시하라. "
        "없는 리뷰를 지어내거나 수정하지 마라. 단, 리뷰 내용이 불만·불편을 토로하는 부정적 문장이라면 절대 인용하지 말고, "
        "해당 불만이 사용자 요청과 정면으로 충돌하면 그 식당은 탈락시켜라.\n"
    ) if quotes else ""

    card_rule = (
        "- **방문객 통계 활용:** '방문객 통계'가 있는 식당은 연령대·방문 패턴 등 요청 상황과 어울릴 때 추천 근거로 자연스럽게 녹여라.\n"
    ) if any(card_notes.values()) else ""

    match_rule = (
        "- **매칭 엄격도:** 사용자 요청(지역·메뉴·목적 등)에 실제로 부합하는 식당만 선별하라. "
        "조건에 맞는 곳이 3곳 미만이면 맞는 곳만 추천하고, 0곳이면 억지로 고르지 말고 "
        "'요청하신 조건에 맞는 식당을 찾지 못했어요'라고 답한 뒤 조건 완화를 안내하라.\n"
        if _has_condition(user_input) else
        "- **분위기 기반 추천:** 지역이나 메뉴 지정 없이 기분·상황만 묘사된 요청이다. "
        "거절하지 말고 현재 기분과 상황에 가장 잘 어울리는 분위기의 식당 3곳을 반드시 선정하라.\n"
    )

    history = _history()
    conversation_history = "\n".join(history[-MAX_HISTORY:])
    history_block = (
        f"<history>\n{conversation_history}\n</history>\n\n"
        if conversation_history.strip() else ""
    )

    # 3. 구조화된 프롬프트
    messages = (
        f"{history_block}"
        "<role>\n"
        "너는 사용자의 상황과 취향에 맞춰 제주도 식당을 정확하게 선별해 추천하는 전문가야.\n"
        "</role>\n\n"
        "<rules>\n"
        "1. **후보 한정:** 반드시 <candidates> 목록 안에 있는 식당 중에서만 최대 3곳을 중복 없이 골라라.\n"
        "2. **품질 필터링:** 요약 정보에서 종합 평가가 '불만족'·'실망'이거나 위생이 '불결', 서비스가 '최악'인 곳은 사용자가 명시적으로 원하지 않는 한 무조건 제외하라.\n"
        "3. **조건 우선순위:** <user_request>에 자연어 상황과 부가 조건(요일·시간대·인원 등)이 함께 들어올 때 둘이 충돌하면, 사용자가 직접 서술한 자연어 상황을 최우선으로 따르라. (예: '부모님이랑'이라고 적혀 있으면 '혼밥 추천' 근거는 배제)\n"
        f"{match_rule}"
        f"{quote_rule}"
        f"{card_rule}"
        "4. **출력 금지 사항:** 응답 첫머리에 '질문:', '응답:' 같은 말머리를 절대 붙이지 마라.\n"
        "</rules>\n\n"
        f"<candidates>\n{all_descriptions}\n</candidates>\n\n"
        f"<user_request>\n{user_input}\n</user_request>\n\n"
        "<output_instructions>\n"
        "먼저 <screening> 태그 안에 후보별 탈락 사유(불만족/불결, 조건 불일치, 부정 리뷰)와 최종 선정 3곳의 근거를 3~4줄로 짧게 점검한 뒤, "
        "</screening>을 닫고 사용자에게 보여줄 최종 추천 답변만 작성하라.\n\n"
        "최종 추천은 각 식당마다 아래 형식을 따라 깔끔하게 작성하라:\n"
        "**1. 식당이름** (영업시간)\n"
        "- 추천 이유 및 리뷰 근거\n"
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
