# -*- coding: utf-8 -*-
"""식당 요약 텍스트(text2)를 다시 임베딩한다.

레포에 들어 있던 기존 .npy 는 `last_hidden_state.mean(dim=1)` 로 만들어졌다.
어텐션 마스크를 적용하지 않아 **패딩 토큰까지 평균에 섞인다.**
배치로 묶어 임베딩할 때 짧은 문서일수록 패딩 비율이 커서 영향이 크다.

여기서는 마스크를 적용한 평균 풀링으로 다시 만들고 L2 정규화해 저장한다.
기존 파일은 그대로 두고 새 파일을 쓴다 (둘을 비교하기 위함).

    .venv/bin/python eval/build_embeddings.py text2
    .venv/bin/python eval/build_embeddings.py text1
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BATCH = 32
MAXLEN = 512

# 어떤 텍스트를 임베딩할지: (대상 이름, config 의 데이터 키, 텍스트 컬럼, 저장 파일명)
TARGETS = {
    "text2": ("restaurant_info_data_csv", "text2", "text2_masked_mean_normalized.npy"),
    "text1": ("restaurant_data_csv", "text", "text1_masked_mean_normalized.npy"),
}


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "text2"
    if target not in TARGETS:
        raise SystemExit(f"대상은 {list(TARGETS)} 중 하나여야 합니다")
    data_key, col, outname = TARGETS[target]
    OUT = os.path.join(ROOT, "embeddings", outname)

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
    df = pd.read_csv(os.path.join(ROOT, cfg["data"][data_key])).reset_index(drop=True)
    docs = df[col].fillna("").astype(str).tolist()
    name = cfg["model"]["embedding_model_name"]

    print(f"[{target}] 문서 {len(docs):,}개 · 컬럼 {col} · 모델 {name} · 배치 {BATCH}")
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModel.from_pretrained(name).eval()

    out = np.zeros((len(docs), mdl.config.hidden_size), dtype="float32")
    t0 = time.time()
    for i in range(0, len(docs), BATCH):
        chunk = docs[i:i + BATCH]
        b = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
        with torch.no_grad():
            h = mdl(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)          # 패딩 제외 평균
        v = torch.nn.functional.normalize(v, dim=1)            # L2 정규화
        out[i:i + len(chunk)] = v.numpy()

        done = i + len(chunk)
        if done % (BATCH * 20) == 0 or done == len(docs):
            el = time.time() - t0
            eta = el / done * (len(docs) - done)
            print(f"  {done:5,}/{len(docs):,}  {el/60:5.1f}분 경과  남은 시간 약 {eta/60:.1f}분", flush=True)

    np.save(OUT, out)
    n = np.linalg.norm(out, axis=1)
    print(f"\n저장: {OUT}")
    print(f"  shape {out.shape}  노름 평균 {n.mean():.4f} (1.0 이면 정규화 정상)")


if __name__ == "__main__":
    main()
