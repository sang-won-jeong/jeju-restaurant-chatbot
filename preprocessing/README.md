# 전처리 코드

데이터를 만든 과정이다. **이미 실행을 마쳤고 다시 돌리지 않는다.**
결과물은 `data/` 와 `embeddings/` 에 들어 있다.

재실행하지 않는 이유:

- 카카오맵 크롤링이 들어 있어 다시 돌리면 **리뷰 수와 내용이 달라진다.** 평가 결과도 함께 바뀐다
- 속성 추출과 업종 분류에 OpenAI API 를 쓴다 (비용 발생)
- 중간 산출물은 레포에 포함하지 않았다. **최종 결과만** `data/` 에 있다

그래서 아래 스크립트의 입력 경로 중 일부는 레포에 없는 중간 파일을 가리킨다.
경로는 작업 당시 구조를 레포 기준(`data/`)으로 정리해 둔 것이다.

## 실행했던 순서

### 신한카드 (text1)

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | `text1_shinhancard_preprocessing.py` | 중복 제거, 컬럼명 한글화, `text` 칼럼 생성 |
| 2 | `text1_addressmap_purpose.py` | `address_map` · `목적` 칼럼 추가 |
| 3 | `text1_faiss.py` | `text` 임베딩 생성 |

→ `data/modified_shinhancard_data_with_text.csv` (9,390행)

### 카카오맵 (text2)

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | `text2_kakao_crawling_detailedlinks.py` | 가맹점명으로 검색해 상세보기 링크 수집 |
| 2 | `text2_kakao_crawling_infosummary.py` | 시설 정보 · 메뉴 · 평점 · 리뷰 수집 |
| 3 | `text2_added_kakao_crawling_name_address1,2.py` | 빠진 이름 · 주소 보강 |
| 4 | `text2_jejumap_address_preprocessing.py` | 주소 → `address_map` 추출 |
| 5 | `text2_categorized_restaurants.csv_generate.py` | 업종 → 식사 / 카페·디저트 / 기타 분류표 |
| 6 | `text2_remove_gita_restaurants.py` | '기타' 업종 제거 |
| 7 | `text2 _gpt4.0mini.py` | 리뷰 → 속성 15개(`keyword`) 추출 |
| 8 | `text2_shorter_summary.py` | 정보 · 리뷰 → `text2` 요약문 |
| 9 | `text2_faiss.py` | `text2` 임베딩 생성 |

→ `data/crawled_kakao_restaurant_with_address_map_text2.csv` (7,049곳 · 리뷰 129,742건)

## 임베딩을 다시 만들려면

전처리를 돌릴 필요 없다. 지금 쓰는 임베딩은 `eval/build_embeddings.py` 로 만든다.

```bash
python eval/build_embeddings.py text1
python eval/build_embeddings.py text2
```

이쪽은 어텐션 마스크를 적용한 평균 + L2 정규화를 쓴다.
`text1_faiss.py` · `text2_faiss.py` 의 방식(패딩 포함 평균)과 다르다 —
차이와 그 영향은 `eval/results/RESULTS.md` 에 있다.

## API 키

`text2 _gpt4.0mini.py` 와 `text2_categorized_restaurants.csv_generate.py` 는 OpenAI 를 쓴다.
키는 환경변수로 넣는다. 소스에 적으면 코드와 함께 제출된다.

```bash
export OPENAI_API_KEY="..."
```
