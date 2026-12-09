import pandasql as ps
import pandas as pd
import re

from service.config import df, generate

# Function to convert question to SQL
def convert_question_to_sql(type):
    
    sql_prompt= f"""
    너는 주어진 텍스트를 바탕으로 SQL query를 작성하는 모델이야. 
    다음 규칙을 따라 SQL query를 작성해줘:

    1. 숫자형 데이터 (예: 비중, 현지인이용비중)와 관련된 경우:
    - 높아야 하면 `DESC` 정렬, 낮아야 하면 `ASC` 정렬을 사용해. ORDER BY로 써줘.
    - 조건에 명시되지 않은 수치형 데이터는 필터링 없이 두어. 특히 나이대 고객수비중에는 언급된 나이대만 써줘.

    2. 문자열 데이터 (예: 개설일자, 판매음식종류, 지역, 이용건수, 이용금액, 건당평균이용금액)와 관련된 경우:
    - 문자열이 특정 단어를 포함해야 할 때는 `LIKE`와 wildcard `%`를 사용해.
        예시: `판매음식종류` LIKE '%커피%' 또는 `지역` LIKE '%애월읍%' 또는 `이용금액` LIKE '%하위 10%'
    - 이용건수, 이용금액, 건당평균이용금액은 낮은지 높은지나 BETWEEN 확인하지말고 '상위 10' 혹은 '25~50' 같이 정확한 워딩을 LIKE를 써서 검색해. 만약 ~ 가 들어있다면 그냥 그거 그대로 넣어 BETWEEN 쓰지마.
    - 지역에서는 앞에 제주도가 붙으면 무시해

    3. 테이블 이름은 항상 backtick 없이 df로 사용해.
    4. 항상 시작은 SELECT *로 시작해.
    5. 칼럼명은 주어지는 것과 동일하게 한국어로 작성하고, 칼럼명은 띄어쓰기 없이 사용해.
    6. SQL 쿼리는 백틱(`)으로 감싸서 칼럼명을 사용해. 예: `판매음식종류`, `개설일자`.
    7. 쿼리에 대한 설명은 필요 없고, 결과로 오직 SQL 쿼리만 반환해줘.
    8. LIMIT과 BETWEEN 쓰지마.
    9. '사람 많은', '붐비는', '인기 있는'처럼 규모를 묻는 질문이거나 아래 정리에서 이용건수가 '높아야됨'이면,
    비중 ORDER BY 만 쓰지 말고 결제 건수가 많은 가맹점으로 범위도 좁혀.
        예시: WHERE (`이용건수` LIKE '%상위 10%' OR `이용건수` LIKE '%10~25%') ORDER BY `12시13시이용건수비중` DESC
    비중은 한 가맹점의 결제를 요일·시간대로 나눈 비율이라서, 손님이 적은 가게일수록 쉽게 100%가 된다.

    {type}
    """

    sql_query = generate(sql_prompt)

    # 원래는 .strip("```sql").strip("```") 이었는데, str.strip 은 "문자 집합"을 지운다.
    # 즉 끝에 붙은 s · q · l · ` 가 전부 깎여서 "... FROM df WHERE 지역 LIKE '%애월%'" 같은
    # 쿼리의 마지막 글자가 사라지는 일이 생긴다. 코드펜스만 정확히 떼어낸다.
    m = re.search(r"```(?:sql)?\s*(.*?)```", sql_query, re.S)
    if m:
        sql_query = m.group(1)
    return sql_query.strip()

# LLM 이 만든 쿼리를 그대로 실행하지 않고 먼저 들여다본다.
_FORBIDDEN = ("DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE",
              "REPLACE", "ATTACH", "DETACH", "PRAGMA", "VACUUM")


def validate_sql(query: str, columns) -> tuple[bool, str]:
    """생성된 SQL 이 실행해도 되는 모양인지 본다.

    돌려주는 값은 (통과 여부, 사유).

    LLM 출력은 매번 달라서, 설명 문장이 섞여 들어오거나 없는 컬럼을 지어내는 일이 있다.
    그대로 실행하면 그냥 실패하고 대체 경로로 넘어가 버려서, 무엇이 잘못됐는지 알 수 없다.
    """
    q = (query or "").strip().rstrip(";").strip()
    if not q:
        return False, "빈 쿼리"

    upper = q.upper()
    if not upper.startswith("SELECT"):
        return False, "SELECT 로 시작하지 않음 (설명 문장이 섞였을 수 있음)"
    if ";" in q:
        return False, "구문이 둘 이상"
    for kw in _FORBIDDEN:
        if re.search(rf"\b{kw}\b", upper):
            return False, f"허용되지 않는 키워드: {kw}"

    # FROM 대상은 df 하나만
    tables = {t.strip("`\"' ") for t in re.findall(r"\bFROM\s+([`\"'\w]+)", q, re.I)}
    if tables - {"df"}:
        return False, f"df 외의 테이블 참조: {sorted(tables - {'df'})}"

    # 백틱으로 감싼 컬럼명이 실제로 있는지 (프롬프트가 백틱을 쓰라고 지시한다)
    known = set(map(str, columns))
    used = set(re.findall(r"`([^`]+)`", q))
    unknown = {c for c in used if c not in known}
    if unknown:
        return False, f"없는 컬럼: {sorted(unknown)}"

    return True, "ok"


# 비중 컬럼으로 줄 세운 쿼리인지 (ORDER BY `...이용건수비중`)
_SHARE_ORDER = re.compile(r"ORDER\s+BY\s+`?[^`\s,]*비중`?", re.I)
# 이용건수 구간 문자열은 '1_상위 10% 이하' ~ '6_90% 초과(하위 10% 이하)' 로 1이 가장 많다
_BAND = re.compile(r"^\s*([1-6])_")
TRUSTED_BANDS = (1, 2, 3, 4)


def drop_low_volume(result_df, query, bands=TRUSTED_BANDS):
    """비중 순으로 줄 세운 결과에서 결제 건수가 적은 가맹점을 뺀다.

    비중은 가맹점 한 곳의 **한 달치** 결제를 요일·시간대로 나눈 값이다(가맹점당 1행).
    그래서 손님이 적은 가게는 그 달에 우연히 한 시간대에만 결제가 찍혀 비중이 100%가 된다.
    실제로 '12시13시이용건수비중'이 100%인 22곳 중 21곳이 이용건수 하위 10% 구간이었고,
    그 탓에 "점심에 사람 많은 식당"이 제주에서 가장 한적한 가게(심지어 식당이 아닌
    에어컨 총판·운동센터)를 내놓았다.

    비중으로 정렬하지 않는 쿼리는 건드리지 않는다. 다 빠지면 원래 결과를 그대로 둔다.
    """
    if result_df.empty or "이용건수" not in result_df.columns:
        return result_df
    if not _SHARE_ORDER.search(query or ""):
        return result_df
    band = result_df["이용건수"].astype(str).str.extract(_BAND)[0]
    keep = band.isin([str(b) for b in bands])
    if not keep.any():
        print(f"[SQL] 이용건수 상위 구간이 하나도 없어 그대로 둔다 ({len(result_df)}행)")
        return result_df
    print(f"[SQL] 비중 정렬이라 결제 건수 적은 가맹점 {int((~keep).sum())}곳 제외 → {int(keep.sum())}행")
    return result_df[keep]


def execute_sql_query_on_df(query, df):
    ok, reason = validate_sql(query, df.columns)
    if not ok:
        print(f"[SQL 검증 실패] {reason}\n  쿼리: {query!r}")
        return pd.DataFrame()
    try:
        result_df = ps.sqldf(query, {"df": df})
        return drop_low_volume(result_df, query)
    except Exception as e:
        print(f"[SQL 실행 오류] {type(e).__name__}: {e}\n  쿼리: {query!r}")
        return pd.DataFrame()
    
