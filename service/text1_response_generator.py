"""통계 기반 응답 생성 — 사용하지 않음.

집계 데이터를 근거로 답하는 경로는 두지 않는다. 추천 응답은
service/text2_response_generator.py 의 recommend_restaurant_from_subset 이 만든다.

main.py 가 이 모듈을 import 하므로 이름만 남겨 둔다.
"""


def generate_response_with_faiss(*_args, **_kwargs) -> str:
    return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"


def generate_gemini_response_from_results(*_args, **_kwargs) -> str:
    return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"
