"""Recommend an existing alternative conditionally, or defer a decision."""

import json
import sys
from dataclasses import dataclass

from openai import OpenAI, OpenAIError

from what_if import CostCheck, comparison_cli


@dataclass(frozen=True)
class Recommendation:
    title: str | None
    reason: str
    sources: tuple[str, ...]
    checks: tuple[str, ...]

    @property
    def status(self):
        return "조건부 추천" if self.title else "판단 보류"


def recommend(comparison, costs, cap):
    """Apply cost and evidence checks before recommending any compared alternative."""
    if len(costs) != len(comparison.alternatives):
        raise ValueError("대안 수와 비용 수가 일치해야 합니다.")
    case_ids = tuple(source.id for source in comparison.finding.sources)
    policy_ids = (comparison.finance_source,) if comparison.finance_source else ()
    source_ids = tuple(dict.fromkeys((*case_ids, *policy_ids)))
    if len(comparison.alternatives) < 2:
        return Recommendation(None, "비교할 대안을 두 개 이상 확인할 근거가 부족합니다.", case_ids,
                              ("안건 자료에서 후보와 실행 조건을 확인합니다.",))
    if cap is None or any(cost is None for cost in costs):
        return Recommendation(None, "아직 비용 조건을 비교할 수 없습니다.", source_ids,
                              ("What If?에서 비어 있는 비용 가정이나 상한을 입력하세요.",))

    eligible = [
        option for option, cost in zip(comparison.alternatives, costs, strict=True)
        if CostCheck(cost, cap).fits
    ]
    if not eligible:
        return Recommendation(None, "모든 대안의 비용이 입력한 상한을 넘습니다.", source_ids,
                              ("줄일 수 있는 비용 항목을 확인한 뒤 대안별 가정을 다시 입력하세요.",))

    preferred = next((option for option in eligible if option.title == comparison.preferred_title), None)
    if len(eligible) > 1 and preferred is None:
        priority = {
            "finance_snapshot": "필수 지출을 먼저 확정할지, 신규 사업까지 함께 검토할지 정하세요.",
            "networking_review": "아이디어별 담당자에게 맡길지, 운영팀에서 한 목록을 관리할지 정하세요.",
        }
        return Recommendation(None, "상한 안에 들어오는 대안이 여러 개입니다. 어느 쪽을 먼저 할지 기준이 필요합니다.",
                              source_ids, (priority.get(comparison.finding.origin,
                                                       "교육 효과와 운영 부담 중 무엇을 우선할지 정하세요."),))
    selected = preferred or eligible[0]
    known_ids = {key for evidence in comparison.evidence for key in evidence.ids}
    selected_ids = (*selected.education_sources, *selected.operations_sources)
    if (not policy_ids or not selected.education_sources or not selected.operations_sources
            or not all(key in known_ids or key in case_ids for key in selected.operations_sources)):
        return Recommendation(None, "실행 조건 또는 예산 승인 절차의 근거를 충분히 확인할 수 없습니다.", source_ids,
                              ("운영 근거와 예산 승인 절차를 확인합니다.",))

    if len(eligible) == 1:
        why = "입력한 비용 상한 안에 들어오는 대안이 이 하나입니다."
    elif comparison.finding.origin == "workshop_review":
        why = "먼저 데모 중심으로 준비하면 API 한도에 막혀 실습이 중단될 위험을 줄일 수 있습니다."
    else:
        why = "기존 비교안은 사례 피드백부터 시작하고, 외부 지원 범위를 확인한 뒤 워크숍으로 넓히는 순서를 제안했습니다."
    context = [item for item in comparison.evidence if item.kind in ("incident", "policy")]
    if preferred:
        context.extend(item for item in comparison.evidence if item.kind == "preference")
    reason = " ".join(dict.fromkeys((why, selected.operations, *(item.text for item in context))))
    checks = (selected.condition, "실제 예산이 편성되고 승인됐는지 확인하세요.")
    relevant = tuple(dict.fromkeys((*source_ids, *selected_ids, *(key for item in context for key in item.ids))))
    return Recommendation(selected.title, reason, relevant, checks)


def explain(client, model, comparison, result):
    evidence = [item.text for item in comparison.evidence if set(item.ids) & set(result.sources)]
    response = client.responses.create(
        model=model,
        instructions=(
            "한국어로 판단 근거를 1~2문장으로 설명하세요. 주어진 판단과 대안은 그대로 유지하세요. "
            "가정 상한 충족으로 예산 승인이나 외부 조건이 확정됐다고 쓰지 마세요. "
            "근거에 없는 사실과 출처 ID를 추가하지 마세요. 이유만 작성하세요."
        ),
        input=json.dumps({
            "status": result.status, "alternative": result.title, "reason": result.reason,
            "conditions": result.checks, "evidence": evidence[:8],
        }, ensure_ascii=False),
        max_output_tokens=1000,
        store=False,
    )
    reason = response.output_text.strip()
    if response.status != "completed" or not 0 < len(reason) <= 450:
        raise ValueError("Invalid recommendation explanation")
    return reason


def main():
    comparison, costs, caps, _, key, model = comparison_cli(__doc__, analyze=False)
    print("How About?")
    print(f"{comparison.finding.title} · 자료 기준일 {comparison.snapshot or '미기록'}")
    for cap in caps or [None]:
        result = recommend(comparison, costs, cap)
        print(f"\n가정 상한 {cap:,}원" if cap is not None else "\n가정 상한 미입력")
        for option, cost in zip(comparison.alternatives, costs, strict=True):
            if cost is None or cap is None:
                print(f"{option.title} · 비용 조건 미판정")
            else:
                status = "충족" if CostCheck(cost, cap).fits else "초과"
                print(f"{option.title} · 가정 {cost:,}원 · {status}")
        print(f"[{result.status}]" + (f" {result.title}" if result.title else ""))
        print(result.reason)
        if result.title and key and model and len(caps) <= 1:
            try:
                with OpenAI(api_key=key, timeout=15.0, max_retries=0) as client:
                    reason = explain(client, model, comparison, result)
                print(f"AI 근거 설명  {reason}")
            except (OpenAIError, ValueError):
                print("AI 설명을 가져오지 못해 확인한 근거를 표시합니다.", file=sys.stderr)
        print("출처 " + ", ".join(result.sources))
        for check in result.checks:
            print(f"확인할 조건  {check}")


if __name__ == "__main__":
    main()
