# -*- coding: utf-8 -*-
"""평가 질의를 조합으로 생성한다.

손으로 쓴 52개(q01~q52)만으로는 검색 방법 간 차이를 가를 표본이 부족했다.
지역 × 업종 × 속성을 조합해 후보를 만들고, 정답 수가 범위에 드는 것만 남긴다.

**질의 문장에는 속성값을 그대로 쓰지 않는다.** 값마다 바꿔 쓴 표현을 여러 개 두고 골라 쓴다.
그대로 쓰면 TF-IDF가 글자만 맞춰 이기므로 방법 간 비교가 무의미해진다.

    python eval/make_queries.py            # 미리보기
    python eval/make_queries.py --write    # queries.yaml 뒤에 덧붙임
"""
from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ground_truth, hard_negatives, load_queries, load_restaurants, Query  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(0)

# 지역: (address_map 부분 일치, 질의에 쓸 표현들)
REGIONS = [
    (["성산읍"], ["성산에서", "성산 쪽에서"]),
    (["애월읍"], ["애월에서", "애월 쪽에서"]),
    (["한림읍"], ["한림에서", "한림 쪽에서"]),
    (["조천읍"], ["조천에서"]),
    (["구좌읍"], ["구좌에서"]),
    (["대정읍"], ["대정에서"]),
    (["안덕면"], ["안덕에서"]),
    (["표선면"], ["표선에서"]),
    (["남원읍"], ["남원에서"]),
    (["한경면"], ["한경에서"]),
    (["제주시 (제주특별자치도 북부)"], ["제주시내에서", "제주시에서"]),
    (["서귀포시 (제주특별자치도 남부)"], ["서귀포 시내에서", "서귀포에서"]),
]

# 업종: (category 부분 일치 목록, 표현들)
CATEGORIES = [
    (["한식"], ["한식집", "백반집"]),
    (["육류", "고기", "갈비"], ["고깃집", "고기 구워 먹을 데"]),
    (["카페", "커피"], ["카페", "커피 마실 데"]),
    (["회", "해물", "생선"], ["횟집", "해산물집"]),
    (["국수"], ["국수집"]),
    (["해장국"], ["해장국집"]),
    (["분식"], ["분식집"]),
    (["중국요리"], ["중국집"]),
    (["치킨", "닭요리"], ["닭 요리하는 데"]),
    (["호프", "주점"], ["술 한잔 할 데"]),
]

# 속성 조건: (속성명, 정답으로 칠 값들, 질의에 쓸 표현들 ─ 값과 겹치지 않게)
ATTRS = [
    ("혼잡도", ["한적함"], ["북적이지 않는", "사람 적고 느긋한", "조용한"]),
    ("혼잡도", ["붐빔", "웨이팅 있음"], ["사람 많고 활기찬", "줄 서서라도 가는"]),
    ("가격 대비 만족도", ["가성비 좋음", "가성비 최고", "저렴함"], ["가격 부담 없는", "값싸고 괜찮은"]),
    ("가격 대비 만족도", ["비쌈"], ["값은 좀 나가도 제대로 된"]),
    ("주차 및 접근성", ["주차 편리", "주차 가능", "접근성 좋음"], ["차 대기 편한", "주차 걱정 없는"]),
    ("가족/아이 친화성", ["가족 친화적"], ["아이 데려가도 되는", "애들이랑 같이 가도 되는"]),
    ("동행 대상", ["가족"], ["부모님 모시고 갈", "가족끼리 가기 좋은"]),
    ("동행 대상", ["친구"], ["친구들이랑 갈 만한"]),
    ("동행 대상", ["혼자", "혼밥"], ["혼자 가도 편한", "혼자 먹기 좋은"]),
    ("위생 상태", ["청결함", "깨끗함"], ["위생 신경 쓴 티 나는", "지저분하지 않은"]),
    ("서비스", ["친절함", "신속함"], ["직원분들 싹싹한", "응대가 좋았다는"]),
    ("음식 양", ["푸짐함", "많음"], ["양 넉넉한", "배부르게 먹을 수 있는"]),
    ("음식 맛", ["신선함"], ["재료 싱싱한"]),
    ("재방문 의향", ["재방문 의사 있음", "또 가고 싶음"], ["다시 찾게 된다는", "또 가고 싶어지는"]),
    ("기념일에 적합한 장소", ["적합함"], ["특별한 날 가기 좋은", "기념일에 데려갈 만한"]),
    ("분위기", ["아늑함"], ["포근한", "차분한"]),
    ("음료 및 디저트", ["디저트", "음료 품질", "커피"], ["달달한 것도 괜찮은", "음료가 괜찮은"]),
]

TAILS = ["추천해줘", "알려줘", "어디 있나", "찾아줘", "있을까", ""]

# 정답을 지나치게 넓히는 값은 기본 제외 (조건이 실질적으로 안 걸리는 것 방지)
BASE_EXCLUDE = {"종합 평가": ["불만족", "만족도 낮음", "실망"]}


def candidates():
    """지역 × (업종|없음) × 속성 1~2개 조합."""
    out = []
    for region, rexps in REGIONS:
        for cats, cexps in [(None, [None])] + CATEGORIES:
            for attr, vals, aexps in ATTRS:
                out.append((region, rexps, cats, cexps, [(attr, vals, aexps)]))
            # 속성 두 개를 겹치는 조합도 일부
            for i in range(0, len(ATTRS) - 1, 4):
                a1, a2 = ATTRS[i], ATTRS[i + 1]
                if a1[0] != a2[0]:
                    out.append((region, rexps, cats, cexps, [a1, a2]))
    rng.shuffle(out)
    return out


def render(rexps, cexps, attrs) -> str:
    parts = [rng.choice(rexps)]
    parts += [rng.choice(a[2]) for a in attrs]
    cat = rng.choice(cexps) if cexps and cexps[0] else None
    parts.append(cat if cat else rng.choice(["식당", "밥집", "가게"]))
    tail = rng.choice(TAILS)
    return " ".join(p for p in parts if p) + (" " + tail if tail else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--target", type=int, default=110)
    ap.add_argument("--lo", type=int, default=3)
    ap.add_argument("--hi", type=int, default=100)
    args = ap.parse_args()

    df = load_restaurants()
    start = len(load_queries())
    seen_text, kept = set(), []

    for region, rexps, cats, cexps, attrs in candidates():
        if len(kept) >= args.target:
            break
        attr_any = {a[0]: a[1] for a in attrs}
        q = Query(qid="tmp", text="", region=region, category_any=cats or [],
                  attr_any=attr_any, attr_none=dict(BASE_EXCLUDE), min_reviews=3)
        gt = ground_truth(df, q)
        if not (args.lo <= len(gt) <= args.hi):
            continue
        text = render(rexps, cexps, attrs)
        if text in seen_text:
            continue
        seen_text.add(text)
        q.qid = f"g{start + len(kept) + 1:03d}"
        q.text = text
        kept.append((q, len(gt), len(hard_negatives(df, q, gt))))

    print(f"생성 {len(kept)}개 (목표 {args.target})\n")
    for q, g, h in kept[:12]:
        print(f"  {q.qid}  정답 {g:3d} 하드 {h:4d}  {q.text}")
    print(f"  ... 외 {max(0, len(kept) - 12)}개")

    if not args.write:
        print("\n--write 를 붙이면 queries.yaml 뒤에 덧붙입니다.")
        return

    lines = ["\n# ─── 자동 생성 질의 (eval/make_queries.py) ───",
             "# 지역 × 업종 × 속성 조합에서 정답 수가 3~100인 것만 남긴 것.",
             "# 질의 문장은 속성값을 그대로 쓰지 않고 바꿔 쓴 표현에서 골랐다.\n"]
    for q, _, _ in kept:
        lines.append(f"- qid: {q.qid}")
        lines.append(f'  text: "{q.text}"')
        lines.append(f"  region: {q.region!r}".replace("'", '"'))
        if q.category_any:
            lines.append(f"  category_any: {q.category_any!r}".replace("'", '"'))
        lines.append(f"  attr_any: {q.attr_any!r}".replace("'", '"'))
        lines.append(f"  attr_none: {q.attr_none!r}".replace("'", '"'))
        lines.append("  min_reviews: 3")
        lines.append("")
    with open(os.path.join(HERE, "queries.yaml"), "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nqueries.yaml 에 {len(kept)}개 추가")


if __name__ == "__main__":
    main()
