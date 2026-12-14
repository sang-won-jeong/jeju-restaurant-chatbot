def recommend_restaurant_from_subset(user_input, top_15_restaurants, card_notes=None):
    """상위 후보를 LLM 에 넣어 3곳을 고르게 한다."""
    if len(top_15_restaurants) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"

    card_notes = card_notes or {}
    quotes = pick_quotes(user_input, top_15_restaurants)

    # 1. 후보 목록 정리
    candidate_blocks = []
    for idx, (i, r) in enumerate(top_15_restaurants.iterrows(), 1):
        lines = [
            f"[{idx}] {r['restaurant_name']}",
            f"- 속성 요약: {r['text2']}",
            f"- 영업시간: {r['business_hours']}",
        ]
        if i in card_notes and card_notes[i]:
            lines.append(f"- 방문객 통계: {card_notes[i]}")
        for q in quotes.get(i, []):
            lines.append(f"- 참고용 리뷰: {q}")
        candidate_blocks.append("\n".join(lines))

    all_descriptions = "\n\n".join(candidate_blocks)

    # 2. 세부 규칙 조립
    quote_rule = (
        "- **리뷰 활용 및 인용 금지:** '참고용 리뷰'는 식당의 실제 분위기와 장단점을 판단하기 위한 내부 참고 자료다. "
        "최종 답변에는 리뷰 원문을 따옴표(\"\")로 직접 인용하거나 그대로 옮겨 적지 말고, "
        "속성 요약과 리뷰에서 파악한 장점만 자연스럽게 풀어서 추천 이유를 작성하라. "
        "리뷰에 불만·불편 내용이 섞여 있다면 그 식당은 추천에서 제외하라.\n"
    ) if quotes else ""

    card_rule = (
        "- **방문객 통계 활용:** '방문객 통계'가 있는 경우, 요청 상황과 어울릴 때만 추천 이유에 자연스럽게 반영하라.\n"
    ) if any(card_notes.values()) else ""

    history = _history()
    conversation_history = "\n".join(history[-MAX_HISTORY:])
    history_block = (
        f"<history>\n{conversation_history}\n</history>\n\n"
        if conversation_history.strip() else ""
    )

    # 3. 통합 프롬프트
    messages = (
        f"{history_block}"
        "<role>\n"
        "너는 사용자의 상황과 기분에 맞춰 제주도 식당을 추천하는 따뜻한 맛집 큐레이터야.\n"
        "</role>\n\n"
        "<rules>\n"
        "1. **후보 한정:** 반드시 <candidates> 목록 안에 있는 식당 중에서만 중복 없이 3곳을 골라라.\n"
        "2. **품질 필터링:** 속성 요약에서 종합 평가가 '불만족'·'실망'이거나 위생이 '불결', 서비스가 '최악'인 곳은 사용자가 따로 원하지 않는 한 제외하라.\n"
        "3. **유연한 상황 매칭 (거절 금지):** 사용자가 '이별', '우울', '혼자' 같은 감정·상황을 말했을 때, 후보에 해당 단어가 직접 없더라도 **절대 '찾지 못했다'며 추천을 거절하지 마라.** "
        "요청의 진짜 의도(예: 헤어져서 혼자 있고 싶음 → 조용하고 아늑한 곳, 혼밥·혼술하기 부담 없는 곳)를 파악해 후보 중 가장 어울리는 3곳을 반드시 선정하라. (모든 후보가 '불만족·불결'인 경우에만 추천을 생략한다.)\n"
        "4. **조건 우선순위:** <user_request>의 자연어 상황과 뒤에 붙은 부가 조건(요일·시간대·인원 등)이 서로 충돌하면, 사용자가 직접 쓴 자연어 상황을 최우선으로 따르라.\n"
        f"{quote_rule}"
        f"{card_rule}"
        "5. **출력 금지 사항:** 응답 첫머리에 '질문:', '응답:' 같은 말머리를 붙이지 말고, 리뷰 원문 직접 인용(따옴표 사용)을 하지 마라.\n"
        "</rules>\n\n"
        f"<candidates>\n{all_descriptions}\n</candidates>\n\n"
        f"<user_request>\n{user_input}\n</user_request>\n\n"
        "<output_instructions>\n"
        "먼저 <screening> 태그 안에 후보별 탈락 사유(품질 불량, 부정 리뷰, 상황 부적합)와 최종 선정 3곳의 이유를 3~4줄로 짧게 점검한 뒤, "
        "</screening>을 닫고 사용자에게 보여줄 최종 추천 답변만 작성하라.\n\n"
        "최종 추천은 공감하는 짧은 인사말과 함께 각 식당을 아래 형식으로 작성하라:\n"
        "**1. 식당이름** (영업시간)\n"
        "- 추천 이유 (속성 요약과 리뷰에서 파악된 분위기·특징을 자연스럽게 요약)\n"
        "</output_instructions>"
    )

    try:
        response = generate(messages)
        if not response:
            return "추천에 필요한 정보가 부족해요. 다시 구체적으로 질문해주세요!"

        response = re.sub(r"<screening>.*?</screening>\s*", "", response, flags=re.DOTALL).strip()
        response = clean_text(response)

        history.append(f"질문: {user_input}")
        history.append(f"응답: {response}")
        del history[:-MAX_HISTORY]
        return response
    except Exception as e:
        print(f"[recommend] {type(e).__name__}: {e}")
        raise
