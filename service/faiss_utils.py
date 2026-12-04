import os

import faiss
import numpy as np
import torch

from service.config import device, embedding_model, tokenizer


def load_faiss_index(index_path):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"{index_path} file not found.")
    index = faiss.read_index(index_path)
    print(f"FAISS index loaded from {index_path}.")
    return index


def embed_text(text):
    """문장 임베딩. 어텐션 마스크로 패딩을 빼고 평균낸 뒤 L2 정규화한다.

    - 마스크를 적용하지 않으면 패딩 토큰까지 평균에 섞인다.
    - 정규화해 두면 내적이 곧 코사인 유사도가 되어, 벡터 길이에 순위가 휘둘리지 않는다.
    """
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True,
                       max_length=512).to(device)
    with torch.no_grad():
        hidden = embedding_model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    vec = torch.nn.functional.normalize(vec, dim=1)
    return vec.squeeze().cpu().numpy().astype("float32")


def build_cosine_index(embeddings: np.ndarray) -> faiss.Index:
    """코사인 유사도 검색용 인덱스.

    원본은 IndexFlatL2(유클리드 거리)를 정규화하지 않은 벡터에 썼다.
    문장 임베딩 검색의 표준은 정규화 후 내적(= 코사인)이다.
    """
    emb = np.ascontiguousarray(embeddings, dtype="float32")
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index
