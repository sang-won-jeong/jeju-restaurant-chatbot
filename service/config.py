"""공통 설정과 LLM 호출 래퍼.

구 SDK(google-generativeai)는 지원이 끝나 google-genai 로 옮겼다.
호출 형태가 달라지므로 generate() 하나로 감싸서 나머지 파일이 SDK를 몰라도 되게 한다.
"""
import os

import pandas as pd
import torch
import yaml
from google import genai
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
    # 서버 혼잡(503)·한도(429)·없는 모델(404)이면 config.yaml 의 예비 모델로 차례로 다시 시도한다.
    # 키 오류(400/403)는 모델을 바꿔도 같으므로 바로 올린다.
    last_err = None
    for name in [model_name] + list(config["model"].get("fallback_names") or []):
        try:
            resp = _client.models.generate_content(model=name, contents=prompt)
            if name != model_name:
                print(f"[generate] {model_name} 대신 {name} 로 응답")
            return (getattr(resp, "text", None) or "").strip()
        except Exception as e:
            msg = str(e)
            if any(code in msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND")):
                print(f"[generate] {name} 실패({type(e).__name__}), 다음 후보 시도")
                last_err = e
                continue
            raise
    raise last_err


device = config["device"] if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
embedding_model = AutoModel.from_pretrained(embedding_model_name).to(device)

mapbox_key = config["mapbox"]["mapbox_token"]

# 임베딩 행 번호와 1:1로 맞추기 위해 인덱스를 0..N-1 로 고정한다.
# 이 전제가 깨지면 엉뚱한 식당이 검색되는데 조용히 틀리므로 여기서 못박아 둔다.
df = pd.read_csv(os.path.join(ROOT, config["data"]["restaurant_data_csv"])).reset_index(drop=True)
text2_df = pd.read_csv(os.path.join(ROOT, config["data"]["restaurant_info_data_csv"])).reset_index(drop=True)

# 제주 밖 주소(서울·경기 등, 크롤링 때 이름이 같은 다른 지역 가게가 잡힌 것)와 주소가 없는 행은
# 추천 후보에서 뺀다. 지역을 고르지 않으면 이런 가게가 그대로 추천될 수 있었다
# (예: '은희네해장국' 서울 봉천동 지점). 카카오 7,049곳 중 74곳, 신한카드 9,390곳 중 1곳.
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
