"""Gemini API 연결 점검 스크립트.

레포 루트(main.py 가 있는 폴더)에서 실행:
    python check_api.py
"""
import os
import sys

import yaml

print("1) API 키 확인")
# 키는 환경변수에서만 읽는다. config.yaml 은 git 으로 추적하는 파일이라 키를 적으면
# 그대로 레포에 올라간다 (service/config.py 도 환경변수만 본다).
key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not key or key == "-":
    print("   ✗ 환경변수에서 키를 못 찾았습니다. config.yaml 에는 적지 마세요(레포에 올라갑니다).")
    print("     macOS/Linux: export GOOGLE_API_KEY=\"발급받은키\"   (같은 창에서 streamlit 실행)")
    print("     PowerShell :  $env:GOOGLE_API_KEY=\"발급받은키\"")
    print("     cmd        :  set GOOGLE_API_KEY=발급받은키")
    sys.exit(1)
# 키 값은 찍지 않는다. 길이만으로도 붙여넣기 사고는 가려낼 수 있다.
print(f"   ✓ 환경변수에서 읽음 (길이 {len(key)})")
if key != key.strip() or key.startswith(("'", '"')):
    print("   ⚠ 키 앞뒤에 공백이나 따옴표가 붙어 있습니다. 지우고 다시 넣으세요.")

print("\n2) 라이브러리 확인")
try:
    from google import genai
    print("   ✓ google-genai 설치됨")
except ImportError:
    print("   ✗ google-genai 가 없습니다:  pip install google-genai")
    sys.exit(1)

client = genai.Client(api_key=key.strip())

print("\n3) 키로 쓸 수 있는 모델 목록")
try:
    names = [m.name.replace("models/", "") for m in client.models.list()]
    flash = [n for n in names if "flash" in n]
    print("   ✓ 키 정상. flash 계열:", ", ".join(flash[:12]) or "(없음)")
except Exception as e:
    print(f"   ✗ {type(e).__name__}: {e}")
    print("     → 400/401/403 이면 키 문제입니다. AI Studio 에서 새로 발급받으세요.")
    sys.exit(1)

print("\n4) config.yaml 모델로 실제 호출")
with open("config.yaml", encoding="utf-8") as f:
    model = yaml.safe_load(f)["model"]["name"]
candidates = [model] + [n for n in flash if n != model][:3]
for m in candidates:
    try:
        r = client.models.generate_content(model=m, contents="안녕이라고만 답해")
        print(f"   ✓ {m}: {(r.text or '').strip()[:30]}")
        if m != model:
            print(f"     → config.yaml 의 model.name 을 \"{m}\" 로 바꾸세요.")
        break
    except Exception as e:
        msg = str(e)
        print(f"   ✗ {m}: {type(e).__name__}: {msg[:150]}")
        if "404" in msg:
            print("     → 없는 모델명입니다.")
        elif "503" in msg or "UNAVAILABLE" in msg:
            print("     → 서버 혼잡(일시적). 다른 모델을 시도합니다.")
        elif "429" in msg:
            print("     → 무료 사용량 초과. 잠시 후 다시 하거나 다른 모델을 쓰세요.")
