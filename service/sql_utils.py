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


def execute_sql_query_on_df(query, df):
    ok, reason = validate_sql(query, df.columns)
    if not ok:
        print(f"[SQL 검증 실패] {reason}\n  쿼리: {query!r}")
        return pd.DataFrame()
    try:
        result_df = ps.sqldf(query, {"df": df})
        return result_df
    except Exception as e:
        print(f"[SQL 실행 오류] {type(e).__name__}: {e}\n  쿼리: {query!r}")
        return pd.DataFrame()
    
