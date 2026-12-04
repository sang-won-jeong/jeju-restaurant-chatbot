# LLM 및 RAG 기반 상황 맞춤형 제주 맛집 추천 챗봇

연세대학교 **자연어처리와 RAG** (NLPR 2026) 팀 프로젝트 · 1조
**김서윤 · 이채연 · 정상원**

<br>

사용자가 말한 상황(지역 · 동행 · 시간 · 목적)에 맞는 제주 맛집을,
카드 이용 통계와 리뷰를 함께 검색해 추천하는 대화형 서비스.

<br>

## Table of Contents
1. [소개](#1-소개)
2. [데이터셋 소개](#2-데이터셋-소개)
3. [데이터 전처리](#3-데이터-전처리)
4. [서비스 개요](#4-서비스-개요)
5. [분석 방향성](#5-분석-방향성)
6. [레포지토리 구조(Repository Structure)](#6-레포지토리-구조-repository-structure)
7. [실행 방법](#7-실행-방법-how-to-run)
8. [Reference](#8-reference)

## 1. 소개
 
> 분석 주제명: 상황을 반영한 개인화된 제주 맛집 추천 서비스
<br><br>

### 문제 정의
**문제점**: 기존 맛집 추천 서비스는 평점, 위치, 카테고리에 집중합니다.
- 현대 소비자는 단순한 정보 제공을 넘어, 개인의 취향, 감정, 상황을 반영한 맞춤형 서비스를 기대합니다.
- 특히 음식 선택은 감정과 밀접한 연관이 있으며, 여행지에서의 외식 경험은 그날의 기분, 동행자, 일정에 따라 달라집니다.
- 감정과 상황을 반영한 맞춤형 맛집 추천 서비스는 아직 부족한 상태입니다.


### 목적
1. `정보 검색형 추천`: 신한카드 데이터를 기반으로 정보 검색형 추천을 제공하는 동시에, 사용자의 감정과 상황을 분석하여 맞춤형 맛집 추천을 통해 더욱 만족스러운 외식 경험을 제공하는 것을 목표로 합니다.
2. `사용자 맞춤형 추천`: 숨겨진 현지 맛집부터 인기 있는 장소까지 다양한 선택지를 제공하여 복잡한 검색 없이도 사용자가 원하는 분위기와 시간에 맞는 식당을 쉽게 찾을 수 있도록 돕습니다.


<br><br>

## 2. 데이터셋 소개
서비스 동작에 필요한 최종 데이터셋 소개

1. 신한카드 제주 가맹점 이용 데이터
- 기간 : 2023년 1월 ~ 2023년 12월
- 대상가맹점 : 제주지역 가맹점 중 요식관련 업종이면서 월별 업종별 매출 상위 30% 가맹점	
<p align="center">
<img src="./docs/screenshots/sh_data2.png"width="800">
</p>

2. 카카오맵 크롤링 데이터
- 신한카드 데이터에 있는 가맹점 이름을 바탕으로 카카오맵에서 해당 식당의 상세보기 링크를 추출
- 식당 정보 및 리뷰 데이터를 수집

<p align="center">
<img src="./docs/screenshots/kakao_data2.png"width="800">
</p>

## 3. 데이터 전처리
신한카드 데이터셋과 카카오맵 크롤링 데이터셋에 대한 데이터 수집 및 전처리 코드는 [`./preprocessing`](./preprocessing) 디렉토리에 저장되어 있습니다.

>신한카드 데이터 전처리
> 1. 컬럼명 한글로 변경
> 2. 월별 통계 데이터에서 `'가맹점명'`과 `'주소'`가 동일한 식당 중복 데이터 처리 후, 고유한 식당 데이터만 남김
> 3. 신한카드 데이터를 기반으로 각 식당의 기본 정보를 요약하여 하나의 문장으로 요약한 `Text 1`칼럼 생성 
> 4. `Address_map` 칼럼에 메인페이지 지도 상에 표시된 13개 구역에 포함되도록 `주소` 수정
> 5. `목적` 칼럼에 `업종`에 따라 ‘식사' 나 ‘카페/디저트'로 분류

> 카카오맵 크롤링 데이터 전처리
> 1. Review_date`에 '정보 없음'과 2020년 이전 데이터는 제거
> 2. 카카오맵의 상세보기 링크 추출을 첫번째 링크 기준으로 가져왔기 때문에, 크롤링하려는 식당과 다른 식당들 제거.
>  - 링크가 없을 경우도 제거
> 3. `Address_map`에 메인페이지 지도 상에 표시된 13개 구역에 포함되지 않는 식당은 제거.
> 4. `Category`에서 ‘식사' 나 ‘카페/디저트'에 해당되지 않으면 (‘기타’ 카테고리) 제거
> 5. 식당 기본 정보 요약과 리뷰 데이터 기반 15가지 카테고리 키워드를 담은 `Text 2` 칼럼 생성





## 4. 서비스 개요
### 메인 페이지:
<p align="center">
<img src="./docs/screenshots/str_page1.png"width="800">
</p>

### 메인 페이지- 선택적인 고정 질문:

<p align="center">
<img src="./docs/screenshots/str_fixed_quest.png" width="800">
</p>
<p align="center">
<img src="./docs/screenshots/str_map.png" width="800">
</p>

고정 질문:
- 방문 예정 날짜: 캘린더에서 직접 선택
- 시간대: 아침, 점심, 오후, 저녁, 밤 중 선택
- 인원수: 혼자, 2인, 3인, 4인 이상 중 선택
- 방문 목적: 식사, 카페/디저트, 선택 안 함
- 방문 지역: 사용자가 방문하고자 하는 제주도 지역 선택

### 챗봇 대화 페이지:
</p>
<p align="center">
<img src="./docs/screenshots/str_chat.png" width="800">
</p>

## 5. 분석 방향성

</p>
<p align="center">
<img src="./docs/screenshots/flow_diagram.png" width="800">
<br>
<em>윗부분에서 검색형 질문에 대한 응답 생성 파이프라인을, 아래 부분에서 추천형 질문에 대한 응답 생성 파이프라인을 보여줍니다.</em>
</br>
</p>

**1.검색형 질문**
- 목적: 신한카드 데이터(JEJU_MCT_DATA_v2.CSV)를 바탕으로 정보 검색형 질문에 답합니다.
- 데이터: 제공된 신한카드 데이터
- Text 1 생성: 데이터 칼럼을 요약하여 모든 값을 정확하게 반영한 Text 1을 생성하고 이를 바탕으로 Gemini 1.5 Flash가 추천을 진행합니다.

**2.추천형 질문**
- 목적: 사용자의 감정과 상황을 바탕으로 맞춤형 제주도 맛집을 추천합니다.
- 데이터: 신한카드 데이터에서 등록된 식당 이름을 바탕으로 카카오맵 크롤링을 통해 리뷰와 기본 정보를 수집합니다.
- 키워드 추출: 리뷰 데이터를 기반으로 15가지 주요 카테고리별 키워드를 GPT 4.0 mini API로 추출합니다



## 6. 레포지토리 구조 (Repository Structure)

**코드는 세 가지뿐이다.** 데이터를 만드는 코드, 챗봇을 돌리는 코드, 성능을 재는 코드.

```
텀프로젝트/
│
├── main.py            앱 실행 →  streamlit run main.py
├── config.yaml        모델명 · 데이터 경로
├── requirements.txt   설치할 패키지
│
├── preprocessing/     ① 데이터 만드는 코드   크롤링 → 정제 → 임베딩 (이미 돌렸음)
├── service/           ② 챗봇 코드            질문 분류 → 검색/추천 → 응답
├── eval/              ③ 성능 재는 코드       검색 4종 비교, 결과는 eval/results/
│
├── data/              데이터       CSV 4개
├── embeddings/        임베딩       npy 2개 (옛 파일은 archive/)
├── assets/            이미지·지도   Streamlit 화면용
└── docs/              문서         자세한 설명은 docs/파일_구성.md
```

| 폴더 | 언제 보나 |
|---|---|
| `service/` | 챗봇이 어떻게 답하는지 알고 싶을 때 |
| `eval/` | 성능 숫자가 어디서 나왔는지 알고 싶을 때 |
| `preprocessing/` | 데이터를 어떻게 모았는지 알고 싶을 때 |

파일 하나하나가 어디에 쓰이는지는 **[docs/파일_구성.md](./docs/파일_구성.md)** 에 있다.

## 7. 실행 방법 (How to Run)

### 1) 환경 만들기

Python 3.13 기준.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) API 키 설정

Gemini 키는 **환경변수로 넣는다.** `config.yaml` 에 적지 않는다 —
이 파일은 `.gitignore` 에 없어서 키를 적으면 코드와 함께 그대로 제출된다.

```bash
export GOOGLE_API_KEY="발급받은_키"
```

키는 [Google AI Studio](https://aistudio.google.com/apikey) 에서 발급받는다.

### 3) 챗봇 실행

```bash
streamlit run main.py
```

### 4) 성능 평가 (선택)

```bash
python eval/run_eval.py        # 검색 4종 비교 → eval/results/
python eval/significance.py    # 유의성 검정
```

## 8. Reference
- [Github facebookresearch/faiss](https://github.com/facebookresearch/faiss)
- [jhgan/ko-sroberta-multitask](https://huggingface.co/jhgan/ko-sroberta-multitask) — 문장 임베딩 모델