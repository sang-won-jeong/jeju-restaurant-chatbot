# -*- coding: utf-8 -*-
"""검색 방법 비교 실행.

    python eval/run_eval.py              네 방법 모두
    python eval/run_eval.py --skip-emb   임베딩 빼고 (모델 로딩 없이 빠르게)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import ground_truth, hard_negatives, load_queries, load_restaurants   # noqa: E402
from metrics import first_hit_rank, hit_at_k, ndcg_at_k, precision_at_k            # noqa: E402
from retrievers import EmbeddingRetriever, LsaRetriever, RatingRetriever, TfidfRetriever  # noqa: E402

K = 5
DEPTH = 200          # 첫 정답 순위를 찾기 위해 넉넉히 가져온다
EASY_NEG = 150       # 질의마다 섞어 넣는 무작위 오답 수 (강의 #9 간이 벤치마크 방식)
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-emb", action="store_true")
    ap.add_argument("--with-remade", action="store_true",
                    help="어텐션 마스크를 적용해 다시 만든 임베딩을 비교군 E 로 추가")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()

    df = load_restaurants()
    queries = load_queries()
    docs = df["text2"].fillna("").tolist()
    print(f"식당 {len(df):,}곳 · 질의 {len(queries)}개 · K={K} · 무작위 오답 {EASY_NEG}개/질의\n")

    t0 = time.time()
    retrievers = [RatingRetriever(df), TfidfRetriever(docs), LsaRetriever(docs)]
    if not args.skip_emb:
        retrievers.append(EmbeddingRetriever())
        if args.with_remade:
            # 재생성 임베딩은 embeddings/ 에 있다. 예전 경로(modules/)도 같이 본다.
            # 한쪽만 보면 파일이 있는데도 "없어 건너뜀"으로 지나가고, 비교군 E 가 결과에서
            # 조용히 빠진다 (nDCG@5 0.399 → 0.467 이 E 의 수치다).
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            found = next((c for c in
                          (os.path.join(root, d, "text2_masked_mean_normalized.npy")
                           for d in ("embeddings", "modules"))
                          if os.path.exists(c)), None)
            if found:
                retrievers.append(EmbeddingRetriever(emb_path=found, name="E 임베딩(재생성)"))
            else:
                print("  (재생성 임베딩이 없어 건너뜀: embeddings/ · modules/ 둘 다 없음. "
                      "eval/build_embeddings.py 로 만듭니다)")
    print(f"색인 준비 {time.time() - t0:.1f}초\n")

    rng = np.random.default_rng(SEED)
    rows = []
    for q in queries:
        gt = set(ground_truth(df, q))
        hn = set(hard_negatives(df, q, gt))
        # 평가 풀 = 정답 + 하드네거티브 + 무작위 오답
        # 지역·업종 필터는 서비스가 검색 전에 수행하므로 평가도 그 뒤 구간만 잰다
        rest = np.setdiff1d(df.index.to_numpy(), np.array(sorted(gt | hn)))
        easy = rng.choice(rest, size=min(EASY_NEG, len(rest)), replace=False)
        pool = np.concatenate([np.array(sorted(gt)), np.array(sorted(hn), dtype=int), easy]).astype(int)
        for r in retrievers:
            ranked = r.search(q.text, DEPTH, cand=pool)
            fh = first_hit_rank(ranked, gt)
            rows.append({
                "qid": q.qid, "방법": r.name, "정답수": len(gt), "풀크기": len(pool),
                f"Hit@{K}": hit_at_k(ranked, gt, K),
                f"P@{K}": precision_at_k(ranked, gt, K),
                f"nDCG@{K}": ndcg_at_k(ranked, gt, K),
                "첫정답순위": fh if fh else np.nan,
                # 상위 K개 중 하드네거티브 비율 — 지역·업종만 보고 속성을 놓쳤는지
                f"하드네거@{K}": sum(x in hn for x in ranked[:K]) / K,
            })

    res = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    res.to_csv(os.path.join(args.out, "per_query.csv"), index=False, encoding="utf-8-sig")

    agg = (res.groupby("방법", sort=False)
              .agg(**{f"Hit@{K}": (f"Hit@{K}", "mean"),
                      f"P@{K}": (f"P@{K}", "mean"),
                      f"nDCG@{K}": (f"nDCG@{K}", "mean"),
                      "첫정답_중앙값": ("첫정답순위", "median"),
                      "정답못찾음": ("첫정답순위", lambda s: int(s.isna().sum())),
                      f"하드네거@{K}": (f"하드네거@{K}", "mean")})
              .round(3))
    agg.to_csv(os.path.join(args.out, "summary.csv"), encoding="utf-8-sig")

    print("=" * 76)
    print(agg.to_string())
    print("=" * 76)
    print(f"\n질의별 결과: {os.path.join(args.out, 'per_query.csv')}")

    print(f"\n질의별 nDCG@{K}")
    piv = res.pivot(index="qid", columns="방법", values=f"nDCG@{K}").round(3)
    print(piv.to_string())


if __name__ == "__main__":
    main()
