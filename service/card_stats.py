"""결제 통계 보강 — 사용하지 않음.

이 서비스는 카카오맵 리뷰 검색만으로 동작한다. 결제 통계로 후보를 거르거나
다시 줄 세우는 기능은 두지 않으므로, 아래 함수는 모두 아무것도 하지 않는다.
`config.yaml` 의 `card_stats.enabled` 는 false 다.

main.py 가 이 모듈을 import 하므로 이름만 남겨 둔다.
"""
from service.config import config


def enabled() -> bool:
    return bool((config.get("card_stats") or {}).get("enabled", False))


def drop_closed(candidates, *_args, **_kwargs):
    """후보를 그대로 돌려준다."""
    return candidates


def rerank(scored, *_args, top_k: int = 15, **_kwargs):
    """유사도 순서를 그대로 두고 상위 top_k 개만 남긴다."""
    return scored.head(top_k)


def describe(*_args, **_kwargs) -> str:
    """추천 이유에 덧붙일 내용 없음."""
    return ""


def closed_message(*_args, **_kwargs) -> str:
    return ("선택하신 조건에 맞는 식당을 찾지 못했어요. "
            "방문 요일·시간대나 지역을 바꿔서 다시 물어봐 주세요.")
