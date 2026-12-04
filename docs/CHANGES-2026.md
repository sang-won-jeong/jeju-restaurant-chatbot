# 2026 실행 환경 대응 및 버그 수정

`git diff` 로 전체 변경을 볼 수 있다.

## 환경

Python 3.13 / `requirements.txt`

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export GOOGLE_API_KEY="..."              # https://aistudio.google.com/apikey
KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/streamlit run main.py
```

`KMP_DUPLICATE_LIB_OK` 는 torch 와 faiss 가 각자 OpenMP 를 링크해 생기는 충돌 회피용이다.

## 1. LLM SDK 교체

`google-generativeai`(지원 종료) → `google-genai`.
호출 형태가 달라 5개 파일이 영향받으므로 `utils/config.py` 에 `generate(prompt) -> str` 하나로 감쌌다.
나머지 파일은 SDK 를 모른다.

덤으로 고쳐진 것: 원래는 `response.candidates[0].content.parts[0].text` 를 직접 파고들어
응답이 비거나 차단되면 `IndexError` / `UnboundLocalError` 가 났다. 이제 빈 문자열이 온다.

## 2. 모델명

`gemini-1.5-flash` 는 2025-09-24 은퇴. `config.yaml` 에서 현행 모델로 바꿨다.
**AI Studio 에서 실제 사용 가능한 모델명을 확인하고 조정할 것.**

## 3. API 키를 환경변수로

`config.yaml` 은 `.gitignore` 에 없다. 키를 적어두면 코드와 함께 제출된다.
`GOOGLE_API_KEY` 환경변수에서 읽도록 바꿨고, 키가 없으면 무엇을 해야 하는지 알려주는 예외를 던진다.

## 4. 검색을 코사인 유사도로

`IndexFlatL2`(유클리드) + 정규화하지 않은 벡터 → `IndexFlatIP` + `normalize_L2`.
문장 임베딩 검색의 표준이다. 실측해 보니 기존 임베딩의 L2 노름이 8.18~10.08 로 퍼져 있었다.

다만 **영향은 크지 않다.** 정규화 전후로 상위 5개가 평균 4.63/5 겹치고 1위가 바뀌는 질의는 9% 였다.
맞게 고친 것이지, 이것만으로 성능이 크게 오르지는 않는다.

## 5. 임베딩 평균 풀링에 어텐션 마스크 적용 — 성능에 가장 크게 영향

`last_hidden_state.mean(dim=1)` 은 **패딩 토큰까지 평균에 넣는다.** 배치로 묶어 임베딩할 때
짧은 문서일수록 패딩 비율이 커서 벡터가 밀린다. 마스크로 빼고 평균낸 뒤 L2 정규화한다.

질의 쪽만 고치면 문서 쪽과 어긋나므로 **문서 임베딩도 같은 방식으로 다시 만들었다.**

```bash
.venv/bin/python eval/build_embeddings.py text2    # 카카오맵 7,049곳
.venv/bin/python eval/build_embeddings.py text1    # 신한카드 9,390행
```

`config.yaml` 이 새 파일을 가리킨다. 기존 경로는 주석으로 남겨 두었다.

| | 기존 | 재생성 |
| --- | --- | --- |
| nDCG@5 | 0.399 | **0.467** (+17%) |
| Hit@5 | 0.784 | **0.833** |
| 하드네거@5 | 0.319 | **0.272** |

쌍체 부트스트랩 95% 구간 [−0.105, −0.033] 으로 유의하다. 자세한 것은 `eval/results/RESULTS.md`.
같은 식당의 두 벡터를 비교하면 코사인 유사도 평균 0.894, 96% 가 0.95 미만으로 꽤 다르다.

## 6. 대화 기록이 모든 사용자에게 공유되던 문제

`utils/text2_response_generator.py` 에 모듈 전역 `multi_turn_context = []` 가 있었다.
Streamlit 은 한 프로세스를 모든 접속자가 공유하므로 **남의 대화가 내 프롬프트에 섞여 들어간다.**
기록이 무한히 쌓이기도 한다. `st.session_state` 로 옮기고 최근 3턴만 유지한다.

## 7. SQL 추출에서 마지막 글자가 깎이던 문제

```python
sql_query.strip().strip("```sql").strip("```").strip()
```

`str.strip(chars)` 는 "문자 집합"을 지운다. 즉 끝에 붙은 `` ` `` · `s` · `q` · `l` 이 전부 깎인다.
백틱으로 끝나는 쿼리에서 실제로 깨진다.

```
입력  SELECT * FROM df ORDER BY `현지인이용비중`
기존  SELECT * FROM df ORDER BY `현지인이용비중     ← 백틱 사라짐 → 문법 오류
수정  SELECT * FROM df ORDER BY `현지인이용비중`
```

정규식으로 코드펜스만 떼어낸다. 이 버그는 조용히 터진다 — SQL 이 실패하면 임베딩 대체 경로로 넘어가
사용자는 다른 답을 받지만 무엇이 잘못됐는지 알 수 없다.

## 8. 외부 저장소 의존 제거

배너·박스·아바타 이미지와 geojson 을 **다른 사람 저장소(gina261)** 에서 매 rerun 마다 받아왔다.
그 저장소가 사라지거나 발표장 네트워크가 막히면 화면이 깨진다.
같은 파일이 이 레포 `images/` · `geojson/` 에 이미 있어 로컬 파일을 쓰도록 바꿨다.

## 9. 대체 경로의 중복 필터링

SQL 결과가 비면 임베딩 검색으로 넘어가는데, 그때 `filter_fixed_address_purpose_text1(..., df)` 로
**전체 데이터에 같은 필터를 다시 걸었다.** 결과는 앞서 만든 `filtered_df` 와 같지만 9,390행을 두 번 훑고,
두 경로의 조건이 어긋나면 조용히 다른 결과가 나온다. `filtered_df` 를 그대로 쓰도록 바꿨다.

(앞서 "필터를 버린다"고 적었던 것은 정확하지 않았다. 버리는 게 아니라 똑같이 다시 계산한다.)

## 10. 생성된 SQL 검증

LLM 출력은 매번 다르다. 설명 문장이 섞이거나, 없는 컬럼을 지어내거나, 구문이 둘 이상 오기도 한다.
원래는 그대로 `pandasql` 에 넘겨 실패하면 조용히 대체 경로로 갔다. **무엇이 잘못됐는지 알 수 없었다.**

`utils/sql_utils.py` 의 `validate_sql()` 이 실행 전에 걸러낸다.

| 거르는 것 | 예 |
| --- | --- |
| SELECT 로 시작하지 않음 | `이 질문에 맞는 쿼리입니다:\nSELECT ...` |
| 구문이 둘 이상 | `SELECT * FROM df; DROP TABLE df` |
| 파괴적 키워드 | DROP · DELETE · UPDATE · INSERT · ALTER · CREATE · ATTACH · PRAGMA 등 |
| df 외의 테이블 | `SELECT * FROM users` |
| 없는 컬럼 | `ORDER BY \`맛있는정도\`` (실제 컬럼 31개와 대조) |
| 빈 응답 | `""` |

막히면 사유를 로그에 남기고 대체 경로로 간다. 동작은 전과 같지만 **왜 그랬는지 보인다.**

## 11. 그 밖

- 요청마다 21MB `.npy` 를 다시 읽고 인덱스를 새로 만들던 것을 캐시
- `count_tokens` 호출 제거 (요청당 1~3회의 불필요한 API 왕복)
- 사용자 입력이 담긴 프롬프트 전체를 찍던 로그 제거
- 빈 라벨(`st.selectbox("")`) → 라벨을 주고 `label_visibility="collapsed"`
- `df` 를 `reset_index(drop=True)` 로 적재. 임베딩 행 번호와 1:1 대응이 깨지면
  **엉뚱한 식당이 조용히 검색되므로** 전제를 못박았다

## 남은 것

- Streamlit 커스텀 CSS 가 `.st-emotion-cache-*` 해시에 의존한다. 버전을 올리면 깨질 수 있다
- 생성된 SQL 을 검증 없이 실행한다 (컬럼명·테이블명 화이트리스트 검사 필요)


## 12. 경로 수정 (2026-12-04)

`utils/filter_fixed_inputs.py` 의 `categorized_data` 읽기가 상대 경로였다.
다른 파일은 모두 `os.path.join(ROOT, ...)` 로 감싸는데 이 한 줄만 빠져 있어,
레포 루트가 아닌 폴더에서 실행하면 `FileNotFoundError` 로 깨졌다.
`ROOT` 를 붙여 절대 경로로 읽도록 고쳤다.

## 13. 폴더 정리 (2026-12-04)

역할별로 묶었다. `git mv` 를 써서 이력을 유지했다.

| 전 | 후 | 이유 |
|---|---|---|
| `modules/` | `embeddings/` | 이름이 내용을 가리키지 않았다 |
| (임베딩 16개 한 폴더) | `embeddings/archive/` 로 14개 분리 | 실제로 읽는 것은 2개뿐 |
| `images/`, `geojson/` | `assets/images/`, `assets/geojson/` | Streamlit 리소스를 한 곳에 |
| `asset/` | `docs/screenshots/` | 코드가 아니라 README 이미지 |
| `파일_구성.md`, `CHANGES-2026.md` | `docs/` | 루트에 문서가 흩어져 있었다 |
| `requirements.txt` | `docs/requirements-2024-원본.txt` | 2026 버전과 혼동 |

`utils/` `eval/` `preprocessing/` `data/` 는 이름이 이미 내용을 말하므로 그대로 두었다.
`utils/` 를 옮기면 import 9곳을 고쳐야 해서 발표 전에 건드리지 않는 쪽을 택했다.

경로를 참조하던 곳은 모두 고쳤다: `config.yaml`(6줄) · `main.py`(에셋 2곳) ·
`eval/build_embeddings.py` · `preprocessing/text1_faiss.py` · `README.md`(9곳).

확인: 추천형·검색형 두 경로 실행, 평가 코드 임베딩 로딩, Streamlit 기동(HTTP 200) 모두 정상.

## 14. 구조 단순화 (2026-12-04)

"어느 누가 보더라도 한 번에 이해되게" 를 기준으로 다시 손봤다.

| 전 | 후 | 이유 |
|---|---|---|
| `utils/` | `service/` | 유틸이 아니라 챗봇 로직 전체였다. import 9곳 수정 |
| `assets/images/`, `assets/geojson/` | `assets/` | 7개 파일을 두 폴더로 나눌 이유가 없었다 |
| `requirements-2026.txt` | `requirements.txt` | 가장 익숙한 이름이 낫다 |

코드 폴더가 **전처리 → 서비스 → 평가** 세 개로 떨어져 이름만 보고 역할을 알 수 있다.
README 6장도 장문 목록에서 한 눈에 보이는 표로 줄였다.

확인: 추천형·검색형 두 경로, 평가 코드, 에셋 로딩, Streamlit 기동 모두 정상.

## 15. 폴더명 변경 (2026-12-04)

`BigCon_genAI/` → `텀프로젝트/`

`.venv` 안의 스크립트 27개와 `pyvenv.cfg` 에 옛 절대 경로가 박혀 있어 같이 고쳤다.
이걸 안 고치면 `streamlit` · `pip` 같은 명령이 실행되지 않는다.

README 는 두 곳을 고쳤다.
- 6장 구조 블록의 폴더명
- **7장 실행 방법 전체** — Python 3.9 · 옛 레포 clone 주소는 지금 쓸 수 없고,
  무엇보다 "`config.yaml` 에 api_key 를 설정" 이라고 안내하고 있었다.
  키는 환경변수로 넣어야 한다(§2). 평가 실행 방법도 추가했다.

확인: venv 동작(streamlit 1.67.0), 추천형·검색형 두 경로, 평가, Streamlit 기동 모두 정상.

## 16. 빅콘테스트 표기 제거 (2026-12-04)

README 가 레포를 "KAIT 주최 · 2024 빅콘테스트 출품작" 으로 소개하고 있었다.
텀프로젝트 기준으로 고쳤다.

| 위치 | 전 | 후 |
|---|---|---|
| 1행 제목 | KAIT 주최 및 신한카드 주관 - 2024 빅콘테스트 생성형AI분야 | LLM 및 RAG 기반 상황 맞춤형 제주 맛집 추천 챗봇 |
| 4행 | 이쁘면 DA 팀의 제출 | 자연어처리와 RAG 1조 · 김서윤 · 이채연 · 정상원 |
| 로고 | KAIT 로고 이미지 | 삭제 |
| 8장 | 배포 사이트(옛 데모) · shcard_bigcontest2024_llm | faiss · ko-sroberta 레퍼런스로 교체 |
| 24행 | 분석 주제명: **감정**과 상황을 반영한 | 상황을 반영한 |

24행을 고친 이유: `service/user_input_detector.py` 는 감정 분석을 하지 않는다.
질문이 묻는 항목이 신한카드 컬럼에 있는지 보고 검색형/추천형을 가르는 라우터다.

`service/filter_fixed_inputs.py:3` 의 `bigcontest_genAI` 주석도 고쳤다.
코드·설정·문서에서 빅콘 표기는 전수 확인 결과 0건.

## 17. git 새로 시작 (2026-12-04)

기존 `.git` 은 `--depth 1` 얕은 클론이라 커밋이 1개뿐이었다(원본 레포의 머지 커밋).
지우고 `git init` 으로 다시 시작했다. 원본은 GitHub 에 그대로 있으므로 잃은 이력은 없다.

`.gitignore` 를 다시 썼다. 새 레포에 들어가는 것은 **64개 파일 · 114MB**.

| 제외 | 용량 | 이유 |
|---|---|---|
| `.venv/` | 1.5GB | 환경은 `requirements.txt` 로 다시 만든다 |
| `embeddings/archive/` | 309MB | 어디서도 읽지 않는 옛 파일 14개. 디스크에는 남겨 둠 |

`config.yaml` 은 추적하지만 `api_key` 는 빈 값이다. 커밋 전에 키 패턴을 전수 검색해
레포 전체에 하나도 없는 것을 확인했다.

`.devcontainer/devcontainer.json` 의 Python 3.11 → 3.13 (README 와 맞춤).

원격은 연결하지 않았다. GitHub 레포를 만든 뒤 `git remote add origin <주소>` 로 연결하면 된다.

## 18. preprocessing 정리 (2026-12-04)

원작자 PC · Colab 의 절대 경로가 9곳 남아 있었다. 레포 기준으로 바꿨다.

| 전 | 후 |
|---|---|
| `/Users/BigCon/data/` · `/root/BigCon_genAI/data/` · `/Users/minseo/BigCon/...` | `data/` |
| `/content/` (Colab) | `embeddings/` |
| `/JEJU_MCT_DATA_v2_unique.csv` | `data/JEJU_MCT_DATA_v2_unique.csv` |

**키를 소스에 적으라는 안내 2곳을 고쳤다.**
`"실제 API 키를 입력하세요"` · `api_key = 'your_openai_api_key_here'` →
`os.environ.get("OPENAI_API_KEY", "")`. 그대로 따라하면 키가 코드와 함께 제출된다.

12개 파일 전부에 한 줄 설명 + "실행을 마친 코드" 표시를 docstring 으로 넣었다.
`preprocessing/README.md` 를 새로 썼다 — 실행했던 순서(text1 3단계 / text2 9단계),
재실행하지 않는 이유(크롤링은 결과가 달라지고 OpenAI 비용이 든다),
임베딩만 다시 만드는 방법(`eval/build_embeddings.py`).

문법 확인 12/12 통과.
