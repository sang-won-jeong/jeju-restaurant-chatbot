"""공통 설정과 LLM 호출 래퍼.

구 SDK(google-generativeai)는 지원이 끝나 google-genai 로 옮겼다.
호출 형태가 달라지므로 generate() 하나로 감싸서 나머지 파일이 SDK를 몰라도 되게 한다.
"""
import os
import time

import pandas as pd
import torch
import yaml
from google import genai
from google.genai import types
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
    config = yaml.safe_load(f)

# API 키는 환경변수에서 읽는다.
# config.yaml 은 .gitignore 에 없어서 키를 적어두면 코드와 함께 그대로 제출된다.
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not GOOGLE_API_KEY:
    _from_yaml = (config.get("google_api") or {}).get("api_key", "")
    if _from_yaml and _from_yaml != "-":
        GOOGLE_API_KEY = _from_yaml

model_name = config["model"]["name"]
embedding_model_name = config["model"]["embedding_model_name"]

_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None


def llm_available() -> bool:
    return _client is not None


# 한 번 한도(429)·없는 모델(404)로 실패한 모델은 이 프로세스에서 다시 부르지 않는다.
# 무료 등급의 하루 한도는 몇 시간 뒤에나 풀리는데, 지금까지는 질문마다 같은 모델을 다시 부르고
# 또 429를 받았다. 질문 하나에 LLM 을 2~3번 부르니 헛된 왕복이 그만큼 쌓여,
# 한도를 쓴 날에는 "답변을 찾고 있어요"가 1분 가까이 걸렸다.
_DEAD: dict[str, str] = {}

# 1차로 돌 때의 한 모델당 제한 시간. 후보 중 gemini-3.7-flash 는 되기는 하지만 45초가 걸려서
# 빠른 후보가 남아 있는데 그쪽에서 기다리면 손해다.
TIMEOUT_MS = 20_000
# 다만 느린 모델이 유일한 생존자일 수도 있다. 1차에서 아무도 답하지 못하고 시간만 초과한
# 모델이 있으면, 답이 없는 것보다는 느린 답이 나으므로 그 모델들만 길게 다시 기다린다.
SLOW_TIMEOUT_MS = 90_000


def _ask(name: str, prompt: str, timeout_ms: int) -> str:
    resp = _client.models.generate_content(
        model=name, contents=prompt,
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(timeout=timeout_ms)),
    )
    return (getattr(resp, "text", None) or "").strip()


def _is_timeout(e: Exception) -> bool:
    return "imeout" in type(e).__name__ or "imeout" in str(e)


def generate(prompt: str) -> str:
    """LLM 한 번 호출하고 본문만 돌려준다.

    구 코드처럼 candidates[0].content.parts[0].text 를 직접 파고들지 않는다.
    응답이 비거나 차단되면 거기서 IndexError 가 났는데, 그 경우 빈 문자열을 돌려준다.
    """
    if _client is None:
        raise RuntimeError(
            "GOOGLE_API_KEY 환경변수가 없습니다. "
            "https://aistudio.google.com/apikey 에서 발급받아 아래처럼 설정하세요.\n"
            '  export GOOGLE_API_KEY="..."'
        )
    # 서버 혼잡(503)·한도(429)·없는 모델(404)·시간 초과면 config.yaml 의 예비 모델로 차례로 시도한다.
    # 키 오류(400/403)는 모델을 바꿔도 같으므로 바로 올린다.
    chain = [model_name] + list(config["model"].get("fallback_names") or [])
    last_err, timed_out, got_empty = None, [], False
    for name in chain:
        if name in _DEAD:
            continue
        t0 = time.perf_counter()
        try:
            out = _ask(name, prompt, TIMEOUT_MS)
            # 응답이 비는 경우(차단되거나 모델이 과부하일 때)가 있다. 그대로 돌려주면 호출한 쪽이
            # "추천에 필요한 정보가 부족해요" 같은 안내를 띄우는데, 질문이 멀쩡한데도 그렇게 보여서
            # 사용자는 자기 질문이 잘못된 줄 안다. 빈 응답도 실패로 보고 다음 후보에게 물어본다.
            if not out:
                print(f"[generate] {name} 가 빈 응답({time.perf_counter() - t0:.1f}초), 다음 후보 시도")
                got_empty = True
                continue
            if name != model_name:
                print(f"[generate] {model_name} 대신 {name} 로 응답 ({time.perf_counter() - t0:.1f}초)")
            return out
        except Exception as e:
            took, msg = time.perf_counter() - t0, str(e)
            if any(c in msg for c in ("429", "RESOURCE_EXHAUSTED")):
                _DEAD[name] = "하루 한도 초과"
            elif any(c in msg for c in ("404", "NOT_FOUND")):
                _DEAD[name] = "없는 모델"
            elif _is_timeout(e):
                timed_out.append(name)
            elif not any(c in msg for c in ("503", "UNAVAILABLE")):
                raise                      # 키 오류 등은 모델을 바꿔도 같다
            print(f"[generate] {name} 실패({_DEAD.get(name) or type(e).__name__}, {took:.1f}초)"
                  f"{' — 이후 건너뜀' if name in _DEAD else ''}, 다음 후보 시도")
            last_err = e

    # 2차: 시간만 초과한 모델을 길게 다시 기다린다. 느린 답이 답 없는 것보다 낫다.
    for name in timed_out:
        print(f"[generate] 빠른 후보가 없어 {name} 를 {SLOW_TIMEOUT_MS // 1000}초까지 기다립니다")
        t0 = time.perf_counter()
        try:
            out = _ask(name, prompt, SLOW_TIMEOUT_MS)
            if not out:
                got_empty = True
                continue
            print(f"[generate] {name} 로 응답 ({time.perf_counter() - t0:.1f}초)")
            return out
        except Exception as e:
            print(f"[generate] {name} 재시도 실패({type(e).__name__}, {time.perf_counter() - t0:.1f}초)")
            last_err = e

    if got_empty:                          # 부를 수 있는 모델이 전부 빈 응답 — 호출한 쪽이 안내한다
        return ""
    if last_err is None:                   # 후보가 전부 _DEAD — 호출을 한 번도 못 해봤다
        raise RuntimeError(
            "부를 수 있는 모델이 없습니다. 오늘 쓸 수 있는 무료 한도를 다 썼습니다"
            f" (한도 초과: {', '.join(k for k, v in _DEAD.items() if v == '하루 한도 초과') or '없음'}). "
            "몇 시간 뒤 풀리거나, 다른 API 키를 쓰면 됩니다."
        )
    raise last_err


device = config["device"] if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
embedding_model = AutoModel.from_pretrained(embedding_model_name).to(device)

mapbox_key = config["mapbox"]["mapbox_token"]

# 임베딩 행 번호와 1:1로 맞추기 위해 인덱스를 0..N-1 로 고정한다.
# 이 전제가 깨지면 엉뚱한 식당이 검색되는데 조용히 틀리므로 여기서 못박아 둔다.
# 이 서비스는 카카오맵 리뷰 검색만으로 동작한다. df 는 이름을 참조하는 쪽이 있어
# 비어 있는 상태로 둔다 (행이 없으므로 어떤 경로도 타지 않는다).
df = pd.DataFrame(columns=["address_map"])

text2_df = pd.read_csv(os.path.join(ROOT, config["data"]["restaurant_info_data_csv"])).reset_index(drop=True)

# 제주 밖 주소(서울·경기 등, 크롤링 때 이름이 같은 다른 지역 가게가 잡힌 것)와 주소가 없는 행은
# 추천 후보에서 뺀다. 지역을 고르지 않으면 이런 가게가 그대로 추천될 수 있었다
# (예: '은희네해장국' 서울 봉천동 지점). 7,049곳 중 74곳이 해당한다.
# 인덱스는 다시 매기지 않는다. 인덱스 라벨이 곧 임베딩 행 번호라서, 행만 빼고 라벨은 그대로 둬야 한다.
def _jeju_only(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["address_map"].astype(str).str.contains("제주시|서귀포시", na=False)]


df = _jeju_only(df)
text2_df = _jeju_only(text2_df)

# 같은 가게가 띄어쓰기만 다른 이름으로 두 번 들어간 경우가 28쌍 있다
# (예: '교촌치킨 표선점' / '교촌치킨표선점', 주소 동일). 둘 다 후보에 오르면 15자리 중 두 자리를
# 차지하고, LLM 이 이름이 달라 다른 가게로 보고 둘 다 추천할 수 있다. 앞의 것만 남긴다.
_name_key = text2_df["restaurant_name"].astype(str).str.replace(r"\s+", "", regex=True)
text2_df = text2_df[~pd.DataFrame({"n": _name_key, "a": text2_df["address_2"]}).duplicated(keep="first")]
