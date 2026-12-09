import re
import faiss
import torch
from service.faiss_utils import load_faiss_index
from service.config import config, generate


# 취소선 및 볼드 문법 제거 함수
def clean_text(text):
    # ~~취소선~~ 문법 제거
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    # ~취소선~ 문법 제거
    text = re.sub(r"~(.*?)~", r"\1", text)
    # **"텍스트"**를 <b>"텍스트"</b>로 변환
    text = re.sub(r'\*\*"(.*?)"\*\*', r'<b>"\1"</b>', text)
    # **텍스트**를 <b>텍스트</b>로 변환
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    return text

# Main function to generate response using FAISS and Gemini
def generate_response_with_faiss(question, df, embeddings, embed_text, k=3):

    # Load FAISS index
    # index = load_faiss_index(index_path)

    # 필터링된 데이터의 인덱스 추출
    filtered_indices = df.index.tolist()

    # 추출된 인덱스를 통해 임베딩 데이터에서 필터링된 데이터만 추출
    filtered_embeddings = embeddings[filtered_indices]

    # Query embedding
    query_embedding = embed_text(question).reshape(1, -1)

    # 코사인 유사도로 검색 (정규화 후 내적). 원본은 정규화하지 않은 벡터에 L2 거리를 썼다.
    import numpy as np
    sub = np.ascontiguousarray(filtered_embeddings, dtype="float32")
    faiss.normalize_L2(sub)
    faiss_index = faiss.IndexFlatIP(sub.shape[1])
    faiss_index.add(sub)

    # 가장 유사한 텍스트 검색 (3배수)
    # 후보가 k*3 개보다 적으면 FAISS 는 빈자리를 -1 로 채운다. 예전엔 그 -1 로 df.iloc 를 해서
    # 마지막 행이 중복으로 들어가거나, 후보가 0개면 IndexError 로 멈췄다.
    if len(df) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"
    distances, indices = faiss_index.search(query_embedding, min(k * 3, len(df)))
    hits = [i for i in indices[0] if i >= 0]

    # FAISS로 검색된 상위 k개의 데이터프레임 추출
    filtered_df = df.iloc[hits].copy().reset_index(drop=True)

    reference_info = ""
    for idx, row in filtered_df.iterrows():
        reference_info += f"{row['text']}\n"

    # 프롬프트 구성
    prompt = (f"질문: {question}\n참고할 정보:\n{reference_info}\n"
              "응답은 친절하게 추천하는 챗봇처럼 해줘. 단, 참고할 정보 중 질문과 실제로 맞는 식당만 추천하고, "
              "맞는 곳이 없으면 억지로 고르지 말고 '요청하신 조건에 맞는 식당을 찾지 못했어요'라고 답한 뒤 "
              "조건을 바꿔보라고 짧게 안내해줘:")

    try:
        generated_text = generate(prompt)
        if not generated_text:
            return "조건에 맞는 결과를 찾지 못했어요. 질문을 조금 바꿔서 다시 물어봐 주세요."
        return clean_text(generated_text)
    except Exception as e:
        # API 오류(키·혼잡·한도)는 "결과 없음"과 다르다. 위로 올려 main.py 가 원인에 맞는 안내를 띄우게 한다.
        print(f"[text1] {type(e).__name__}: {e}")
        raise

def generate_gemini_response_from_results(sql_results, question):
    if sql_results.empty:
        return "죄송해요. 추천에 필요한 정보가 조금 부족한 것 같아요🥲 구체적으로 다시 질문해주시면 그에 딱 맞는 멋진 곳을 추천해 드릴게요!🥰"

    best_match = sql_results.iloc[:3]
    reference_info = ""
    for idx, row in best_match.iterrows():
        reference_info += f"{row['text']}\n"

    # 예전 문구는 "참고할 정보에 나와있는 식당은 순서대로 모두 추천해줘" 였다. 그러면 질문과
    # 맞지 않는 가게까지 반드시 추천하게 된다. "구좌읍 비건 마카롱"이 판매음식종류만 '베이커리'로
    # 맞는 빵집 3곳을 단정적으로 추천하던 원인이다. 추천형·폴백 경로와 같은 규칙을 둔다.
    # 참고할 정보는 카드 결제 통계라 메뉴 이름이 없다는 것도 알려 준다(지어내지 않게).
    prompt = (
        f"질문: {question}\n참고할 정보:\n{reference_info}\n"
        "응답은 최대한 친절하고 친근하게 식당 추천해주는 챗봇처럼 해줘. "
        "단, 참고할 정보 중 질문의 조건에 실제로 맞는 식당만 추천해. "
        "참고할 정보는 카드 결제 통계라서 메뉴 이름은 들어 있지 않아. 질문이 특정 메뉴나 "
        "특성(예: 비건, 마카롱)을 찾는데 그것을 확인할 수 없으면 추측하지 말고 확인할 수 없다고 밝혀줘. "
        "맞는 곳이 없으면 억지로 고르지 말고 '요청하신 조건에 맞는 식당을 찾지 못했어요'라고 답한 뒤 "
        "조건을 바꿔보라고 짧게 안내해줘:"
    )
    try:
        generated_text = generate(prompt)
        if not generated_text:
            return "조건에 맞는 결과를 찾지 못했어요. 질문을 조금 바꿔서 다시 물어봐 주세요."
        return clean_text(generated_text)
    except Exception as e:
        # API 오류(키·혼잡·한도)는 "결과 없음"과 다르다. 위로 올려 main.py 가 원인에 맞는 안내를 띄우게 한다.
        print(f"[text1] {type(e).__name__}: {e}")
        raise
