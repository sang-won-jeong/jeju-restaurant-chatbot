"""통계 조회(Text-to-SQL) — 사용하지 않음.

질문을 SQL 로 바꿔 집계 데이터를 조회하는 경로는 두지 않는다. 모든 질문은
리뷰 임베딩 검색으로 답한다 (service/text2_response_generator.py).

main.py 가 이 모듈을 import 하므로 이름만 남겨 둔다.
"""
import pandas as pd


def convert_question_to_sql(*_args, **_kwargs) -> str:
    return ""


def execute_sql_query_on_df(*_args, **_kwargs) -> pd.DataFrame:
    """항상 빈 결과를 돌려준다."""
    return pd.DataFrame()
