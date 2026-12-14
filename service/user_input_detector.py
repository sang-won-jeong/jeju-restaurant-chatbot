"""질문 경로 결정.

이 서비스의 경로는 하나다 — 리뷰 임베딩 검색. 따라서 분류를 위해 LLM 을 부르지 않고
항상 추천형(2)을 돌려준다. 질문 하나당 LLM 호출이 한 번으로 줄어든다.

main.py 는 이 함수의 반환값 맨 앞 숫자로 경로를 고르므로, 반환 형식은 그대로 둔다.
"""


def detect_emotion_and_context(question):
    """항상 추천형(2)을 돌려준다.

    [Parameters]:
    - question (str): 사용자가 입력한 질문 (경로가 하나뿐이라 쓰이지 않는다)

    [Returns]:
    - str: "2"
    """
    return "2"
