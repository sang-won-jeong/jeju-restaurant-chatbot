"""카드 결제 데이터(신한카드)를 추천형 경로에 붙인다.

추천형 경로는 카카오 리뷰(text2)만으로 후보를 고른다. 그런데 첫 화면에서 고르는
요일·시간대는 리뷰에 거의 나오지 않는 말이라 검색에 사실상 반영되지 않았다.
신한카드 데이터에는 가게별 요일·시간대 결제 비중이 있으므로 이것으로

  1) 고른 요일·시간대에 결제가 한 건도 없는 가게(대부분 영업하지 않는 시간)를 후보에서 빼고
  2) 리뷰 유사도가 비슷하면 그 시간대에 실제로 손님이 많은 가게를 앞으로 올리고
  3) 추천 이유에 카드 통계(주 고객층)를 근거로 덧붙인다.

config.yaml 의 card_stats.enabled 를 false 로 두면 이 모듈은 아무것도 하지 않는다
(원래 동작과 같다).
"""
import re

import pandas as pd

from service.config import config, df as card_df, text2_df

# 첫 화면 선택값 → 신한카드 컬럼
SLOT_COL = {
    "아침": "5시11시이용건수비중",
    "점심": "12시13시이용건수비중",
    "오후": "14시17시이용건수비중",
    "저녁": "18시22시이용건수비중",
    "밤": "23시4시이용건수비중",
}
SLOT_LABEL = {"아침": "아침(5~11시)", "점심": "점심(12~13시)", "오후": "오후(14~17시)",
              "저녁": "저녁(18~22시)", "밤": "밤(23~4시)"}
WEEKDAY_COL = {d: f"{d}이용건수비중" for d in
               ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]}
AGE_COL = {"20대 이하": "20대이하고객수비중", "30대": "30대고객수비중", "40대": "40대고객수비중",
           "50대": "50대고객수비중", "60대 이상": "60대이상고객수비중"}

# 이용건수 구간 문자열은 '1_상위 10% 이하' ~ '6_90% 초과(하위 10% 이하)' 로 1이 결제가 가장 많다.
_BAND = re.compile(r"^\s*([1-6])_")
# '결제 0 = 영업 안 함'으로 믿을 수 있는 구간. config 의 card_stats.trust_volume_bands 로 바꾼다.
_DEFAULT_TRUST_BAND = 4

_STATS = None


def _settings() -> dict:
    return config.get("card_stats") or {}


def enabled() -> bool:
    return bool(_settings().get("enabled", False))


def _norm_name(x) -> str:
    return re.sub(r"\s+", "", str(x))


def _norm_addr(a):
    """'제주 제주시 노형동 668번지 1층' → ('노형동', '668')"""
    a = re.sub(r"^\s*(제주특별자치도|제주도|제주)\s+", "", str(a).replace("\n", " "))
    lot = re.search(r"(\d+(?:-\d+)?)번지", a)
    dongs = [t for t in a.split() if re.search(r"(동|리|읍|면)$", t)]
    return (dongs[-1] if dongs else None, lot.group(1) if lot else None)


def stats() -> pd.DataFrame:
    """카카오 식당(text2_df) 행마다 짝이 되는 신한카드 통계. 인덱스 = text2_df 인덱스.

    카카오 데이터는 신한카드 가맹점명으로 크롤링한 것이라 이름이 그대로 맞는다.
    이름이 같은 가게(지점)가 여럿이면 주소의 동·번지로 고르고, 그래도 하나로
    정해지지 않으면 통계를 붙이지 않는다(틀린 통계를 붙이는 것보다 낫다).
    """
    global _STATS
    if _STATS is not None:
        return _STATS

    # 이용건수(결제 건수 구간)는 drop_closed 가 '결제 0'을 믿을지 판단하는 데 쓴다.
    cols = (list(SLOT_COL.values()) + list(WEEKDAY_COL.values()) + list(AGE_COL.values())
            + ["현지인이용비중", "이용건수"])
    card = card_df[["가맹점명", "지역"] + cols].copy()
    card["_name"] = card["가맹점명"].map(_norm_name)
    card["_addr"] = card["지역"].map(_norm_addr)
    groups = card.groupby("_name").groups

    picked = {}
    for i, row in text2_df.iterrows():
        cands = list(groups.get(_norm_name(row["restaurant_name"]), []))
        if len(cands) == 1:
            picked[i] = cands[0]
            continue
        if not cands:
            continue
        addr = _norm_addr(row.get("address_2", ""))
        same = [j for j in cands if card.at[j, "_addr"] == addr]
        if len(same) != 1:
            same = [j for j in cands if card.at[j, "_addr"][0] == addr[0]]
        if len(same) == 1:
            picked[i] = same[0]

    out = card.loc[list(picked.values()), cols].copy()
    out.index = list(picked.keys())
    _STATS = out
    print(f"[card_stats] 카카오 {len(text2_df)}곳 중 {len(out)}곳에 카드 통계 연결")
    return out


def _trusted_zero(st_: pd.DataFrame) -> pd.Series:
    """'결제 0'을 영업 안 하는 것으로 믿어도 되는 가게인가.

    비중은 가맹점 한 곳의 **한 달치** 결제를 나눈 값이다(신한 데이터는 가맹점당 1행).
    그래서 손님이 적은 가게는 그 달에 우연히 0 이 된다. 카카오 영업시간과 대조해 보면
    '결제 0'인데 실제로는 그 요일에 문을 여는 비율이 구간별로 이렇게 갈린다.

        이용건수 구간          결제 0 인 칸    그 0 이 오탐일 확률
        1_상위 10% 이하           1.8%            12.0%
        2_10~25%                4.0%            14.6%
        3_25~50%                6.5%            21.6%
        4_50~75%                6.2%            28.0%
        5_75~90%                7.5%            52.6%   ← 절반 이상이 틀림
        6_90% 초과(하위 10%)      19.9%            78.9%   ← 대부분 틀림

    그래서 상위 구간(기본 1~4)만 믿고, 그 아래는 0 을 '모름'으로 보고 빼지 않는다.
    통계가 아예 없는 가게(NaN)도 빼지 않는다.
    """
    upto = int(_settings().get("trust_volume_bands", _DEFAULT_TRUST_BAND))
    band = st_["이용건수"].astype(str).str.extract(_BAND)[0]
    return band.isin([str(b) for b in range(1, upto + 1)]).fillna(False)


def drop_closed(candidates: pd.DataFrame, weekday: str, time_slot: str) -> pd.DataFrame:
    """고른 요일·시간대에 카드 결제가 0인 가게를 뺀다. 통계가 없는 가게는 그대로 둔다.

    결제가 적은 가게의 0 은 믿지 않는다(_trusted_zero 참고).
    다 빠지면 빈 결과를 돌려준다. 그 시간에 영업하지 않는 가게를 추천하는 것보다
    "그 시간대에 영업하는 곳이 없다"고 알려주는 편이 맞다(main.py 가 안내 문구를 띄운다).
    """
    if not enabled() or len(candidates) == 0:
        return candidates
    st_ = stats().reindex(candidates.index)
    trusted = _trusted_zero(st_)
    closed = pd.Series(False, index=candidates.index)
    for col in [SLOT_COL.get(time_slot), WEEKDAY_COL.get(weekday)]:
        if col:
            closed |= (st_[col].fillna(1) == 0) & trusted   # 통계 없음(NaN) = 빼지 않음
    kept = candidates[~closed]
    print(f"[card_stats] 결제 0인 요일·시간대로 {int(closed.sum())}곳 제외 → {len(kept)}곳")
    return kept


def rerank(scored: pd.DataFrame, weekday: str, time_slot: str, top_k: int = 15) -> pd.DataFrame:
    """리뷰 유사도(_sim)를 주로 하고, 그 요일·시간대에 손님이 많은 정도를 조금 섞어 다시 줄 세운다.

    카드 보너스 = 선택 시간대 결제 비중(0~1) + (선택 요일 결제 비중 × 7 − 1, 평소 대비 그 요일 붐빔)
    점수 = z(유사도) + w × z(카드 보너스)      (z = 후보들 안에서 표준화)

    처음엔 '유사도 + 0.1 × 보너스'로 더했는데, 실제 데이터로 재 보니 후보 30곳의 유사도 차이는
    0.02 정도인 반면 보너스는 표준편차가 0.5라서 카드 통계가 순위를 사실상 결정했다
    (상위 15곳 중 평균 7곳이 바뀜). 두 값을 같은 척도로 맞춘 뒤 섞으면 w=0.3 에서
    평균 1~2곳만 바뀌고 유사도 1위는 항상 상위 5위 안에 남는다.
    w 는 config 의 card_stats.weight (기본 0.3).
    """
    if not enabled() or len(scored) == 0 or (not time_slot and not weekday):
        return scored.head(top_k)
    w = float(_settings().get("weight", 0.3))
    st_ = stats().reindex(scored.index)
    bonus = pd.Series(0.0, index=scored.index)
    if SLOT_COL.get(time_slot):
        bonus += st_[SLOT_COL[time_slot]].fillna(0)
    if WEEKDAY_COL.get(weekday):
        bonus += (st_[WEEKDAY_COL[weekday]] * 7 - 1).clip(-1, 1).fillna(0)

    def _z(x: pd.Series) -> pd.Series:
        sd = x.std()
        return (x - x.mean()) / sd if sd and sd > 0 else x * 0

    out = scored.assign(_card_bonus=bonus, _score=_z(scored["_sim"]) + w * _z(bonus))
    return out.sort_values("_score", ascending=False).head(top_k)


def describe(index) -> str:
    """추천 이유에 붙일 한 줄(주 고객층). 통계가 없으면 빈 문자열.

    요일·시간대 결제 비중은 후보를 거르고 순서를 정하는 데만 쓰고, 답변에는 넣지 않는다.
    (그래서 요일·시간대를 인자로 받지 않는다.)
    """
    if not enabled():
        return ""
    st_ = stats()
    if index not in st_.index:
        return ""
    r = st_.loc[index]
    age, share = max(((a, r[c]) for a, c in AGE_COL.items()), key=lambda t: t[1])
    return f"주 고객층 {age}({share:.0%})"


def closed_message(weekday: str, time_slot: str) -> str:
    """고른 요일·시간대에 영업하는 후보가 하나도 없을 때 보여줄 안내."""
    when = " ".join(x for x in [weekday, SLOT_LABEL.get(time_slot, "")] if x)
    return (f"선택하신 {when}에 영업이 확인된 식당이 이 조건에서는 없어요. "
            "방문 요일·시간대나 지역을 바꿔서 다시 물어봐 주세요.")
