"""Compare the alternatives on a discovered decision under user cost assumptions."""

import argparse
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

from import_data import ROOT, open_readonly
from whats_next import Finding, discover_from_connection, next_half_year


DEMO_ISSUE = "EVT-017"
DEMO_COSTS = (1_000_000, 2_500_000)
DEMO_CAP = 2_000_000


@dataclass(frozen=True)
class Alternative:
    title: str
    education: str
    education_sources: tuple[str, ...]
    operations: str
    operations_sources: tuple[str, ...]
    condition: str
    summary: str = ""


@dataclass(frozen=True)
class Evidence:
    text: str
    ids: tuple[str, ...]
    kind: str = "case"


@dataclass(frozen=True)
class Comparison:
    snapshot: str | None
    finding: Finding
    alternatives: tuple[Alternative, ...]
    prior_workshop_cost: int | None
    prior_workshop_sources: tuple[str, ...]
    next_period_budget_rows: int
    budget_period: str | None
    benchmark_event: str | None
    evidence: tuple[Evidence, ...]
    finance_source: str | None
    preferred_title: str | None = None
    default_costs: tuple[int, ...] = ()


@dataclass(frozen=True)
class CostCheck:
    assumed_cost: int
    cap: int

    def __post_init__(self):
        for amount in (self.assumed_cost, self.cap):
            if type(amount) is not int or amount < 0:
                raise ValueError("비용과 상한은 0 이상의 원 단위 정수여야 합니다.")

    @property
    def remaining(self):
        return self.cap - self.assumed_cost

    @property
    def fits(self):
        return self.remaining >= 0


def prepare_comparison(db_path, issue_id):
    with closing(open_readonly(db_path)) as db:
        db.execute("BEGIN")
        snapshot, findings = discover_from_connection(db)
        decision = next(
            (finding for finding in findings if finding.question and finding.sources[0].id == issue_id),
            None,
        )
        if decision is None:
            raise ValueError(f"{issue_id} 안건을 What’s Next?에서 발견하지 못했습니다.")
        case_rows = db.execute("""
            SELECT id, title, body FROM documents
            WHERE id = ? OR (event_id = ? AND kind = 'operations')
            ORDER BY id
        """, (issue_id, issue_id)).fetchall()
        evidence = tuple(Evidence(f"{title} · {body}", (record_id,))
                         for record_id, title, body in case_rows)
        alternatives, preferred_title, default_costs = (), None, ()
        linked_ids = {record_id for record_id, _, _ in case_rows}
        if not evidence:
            evidence = (Evidence(decision.reason, (issue_id,)),)
            policy_notes = db.execute("""
                SELECT id, "허용 작업", "처리 기준"
                FROM policies WHERE id IN ('POL-010','POL-012') ORDER BY id
            """).fetchall()
            cited = {source.id for source in decision.sources}
            evidence += tuple(Evidence(f"{action} · {rule}", (key,))
                              for key, action, rule in policy_notes if key in cited)
        workshop_revisit = decision.origin == "workshop_review"
        collaboration = {"OPS-028", "OPS-029", "OPS-030"} <= linked_ids and db.execute("""
            SELECT 1 FROM document_mentions m JOIN documents d ON d.id = m.document_id
            WHERE m.referenced_id = 'OPS-029' AND d.kind = 'operations_summary'
              AND instr(d.body, '사례 피드백 세션') > 0 AND instr(d.body, '단기 워크숍') > 0
        """).fetchone()
        benchmark_event = None
        prior_costs = []
        historical = ()
        if collaboration or workshop_revisit:
            benchmark_event = issue_id if workshop_revisit else next(
                (item.sources[0].id for item in findings if item.origin == "workshop_review"),
                None,
            )
            if benchmark_event:
                historical = workshop_evidence(db, benchmark_event)
                evidence += historical
        if collaboration:
            alternatives = collaboration_alternatives(db, historical)
            if alternatives:
                default_costs = DEMO_COSTS
                if db.execute("""
                    SELECT 1 FROM document_mentions m JOIN documents d ON d.id = m.document_id
                    WHERE m.referenced_id = 'OPS-029' AND d.kind = 'operations_summary'
                      AND instr(d.body, '피드백 세션으로 시작해') > 0
                """).fetchone():
                    preferred_title = alternatives[0].title
                    evidence += (Evidence(
                        "비교안은 사례 피드백으로 시작하고 외부 지원 범위를 확인한 뒤 워크숍으로 확장하는 안을 제시했습니다.",
                        ("OPS-029", "OPS-030"), "preference",
                    ),)
        elif workshop_revisit and len(historical) == 2:
            alternatives = workshop_alternatives(db, decision, historical)
            preferred_title = alternatives[0].title
        elif decision.origin == "networking_review":
            review_ids = tuple(source.id for source in decision.sources)
            evidence += (Evidence(decision.reason, review_ids),)
            handoff = db.execute("""
                SELECT ops.id FROM documents AS ops
                JOIN document_mentions AS mention ON mention.referenced_id = ops.id
                JOIN documents AS summary ON summary.id = mention.document_id
                WHERE ops.id = 'OPS-036' AND summary.kind = 'operations_summary'
                  AND instr(summary.body, '업무 내용, 담당자, 재확인 시점, 진행 상태, 근거 문서') > 0
                LIMIT 1
            """).fetchone()
            if handoff:
                evidence += (Evidence(
                    "인수인계에는 업무 내용, 담당자, 재확인 시점, 진행 상태, 근거 문서를 남깁니다.",
                    handoff, "policy",
                ),)
            alternatives = networking_alternatives(review_ids, (*review_ids, *(handoff or ())))
        elif decision.origin == "finance_snapshot":
            finance_ids = tuple(source.id for source in decision.sources)
            if {"POL-010", "POL-012"} <= set(finance_ids):
                alternatives = budget_alternatives(finance_ids)
        approval_policy = db.execute("SELECT id FROM policies WHERE id = 'POL-010'").fetchone()
        next_period = next_half_year(snapshot)
        budget_rows = db.execute('SELECT count(*) FROM budgets WHERE "반기" = ?', (next_period,)).fetchone()[0]
        if benchmark_event is not None:
            prior_costs = db.execute("""
                SELECT id, "금액" FROM transactions
                WHERE "관련 일정 ID" = ? AND "입출금 구분" = '출금'
                ORDER BY id
            """, (benchmark_event,)).fetchall()

    total = sum(amount for _, amount in prior_costs) if prior_costs and all(
        amount is not None for _, amount in prior_costs
    ) else None
    return Comparison(snapshot, decision, alternatives, total, tuple(row[0] for row in prior_costs),
                      budget_rows, next_period, benchmark_event, evidence,
                      approval_policy[0] if approval_policy else None, preferred_title, default_costs)


def workshop_evidence(db, event_id):
    """Find a linked incident, retrospective, and revised operating standard."""
    rows = db.execute("""
        SELECT d.id, d.title, d.body, d.event_id
        FROM documents AS d
        WHERE d.kind = 'operations' AND EXISTS (
            SELECT 1 FROM document_mentions AS m
            JOIN documents AS summary ON summary.id = m.document_id
            WHERE m.referenced_id = d.id AND summary.kind = 'operations_summary'
              AND instr(summary.body, '하루 한도') > 0 AND instr(summary.body, '데모로 대체') > 0
              AND EXISTS (
                  SELECT 1 FROM document_mentions AS ref
                  JOIN documents AS related ON related.id = ref.referenced_id
                  WHERE ref.document_id = summary.id AND related.event_id = ?
              )
        )
        ORDER BY d.id
    """, (event_id,)).fetchall()
    case_ids = tuple(key for key, title, _, linked in rows
                     if linked == event_id and ("회고" in title or "당일 운영" in title))
    policy_ids = tuple(key for key, title, body, _ in rows if "대응 기준" in title and "70%" in body)
    evidence = []
    if case_ids:
        evidence.append(Evidence("과거 워크숍은 반복 검색으로 API 일일 한도를 소진해 오후 실습을 데모로 대체했습니다.",
                                 case_ids, "incident"))
    if policy_ids:
        evidence.append(Evidence("개정 운영 기준은 교육용·행사용 자원 분리, 70% 알림, 호출 중단 조건과 대체 데모를 요구합니다.",
                                 policy_ids, "policy"))
    return tuple(evidence)


def collaboration_alternatives(db, historical):
    titles = dict(db.execute("""
        SELECT id, title FROM documents WHERE id IN ('EDU-2026-H2-03','EDU-2026-H2-05','EDU-2026-H2-11')
    """))
    if len(titles) != 3:
        return ()
    historical_ids = tuple(key for entry in historical for key in entry.ids)
    return (
        Alternative(
            title="사례 피드백 세션",
            education=f"기존 결과물에서 개선 목록과 후속 계획을 도출할 수 있습니다. "
                      f"‘{titles['EDU-2026-H2-11']}’의 결과물 가운데 공유 가능한 사례가 있는지 확인합니다.",
            education_sources=("OPS-029", "EDU-2026-H2-11"),
            operations="기존 결과물과 토론 질문을 선별해야 합니다. 필요한 실습 환경 준비 범위는 후보 비교 자료에서 상대적으로 작게 나타납니다.",
            operations_sources=("OPS-028", "OPS-029", "OPS-030"),
            condition="공유 가능한 사례와 자료 범위, 외부기관 피드백 범위를 확인합니다.",
        ),
        Alternative(
            title="단기 AI 워크숍",
            education=f"작은 과제를 직접 수행해 문제 정의서나 데모를 남길 수 있습니다. "
                      f"‘{titles['EDU-2026-H2-03']}’과 ‘{titles['EDU-2026-H2-05']}’에서 재사용할 실습을 검토합니다.",
            education_sources=("OPS-029", "EDU-2026-H2-03", "EDU-2026-H2-05"),
            operations="실행 환경과 실습 자원 관리가 필요합니다. " + " ".join(entry.text for entry in historical),
            operations_sources=("OPS-029", "OPS-030", *historical_ids),
            condition="외부기관의 자원 지원 범위와 장애 대응 책임을 확인합니다.",
        ),
    )


def workshop_alternatives(db, decision, historical):
    review_ids = tuple(source.id for source in decision.sources)
    incident, standard = historical
    lesson = db.execute("""
        SELECT id, title FROM documents
        WHERE kind = 'education_session' AND instr(title, 'Agent Loop') > 0
        ORDER BY record_date DESC, id LIMIT 1
    """).fetchone()
    practice = f" ‘{lesson[1]}’에서 활용할 실습을 검토합니다." if lesson else ""
    education_ids = (*review_ids, lesson[0]) if lesson else review_ids
    return (
        Alternative(
            title="진행자가 시연",
            summary="진행자가 실행 과정을 보여주고 참가자는 결과를 함께 살펴봅니다.",
            education="참가자가 같은 실행 과정과 결과를 함께 볼 수 있습니다. 직접 과제를 풀어보는 시간은 줄어듭니다.",
            education_sources=review_ids,
            operations="미리 시연을 실행해 보고, 결과를 함께 볼 시간을 준비합니다. " + incident.text,
            operations_sources=incident.ids,
            condition="시연이 제대로 실행되는지, 시연만으로 교육 목표를 달성할 수 있는지 확인하세요.",
        ),
        Alternative(
            title="참가자가 직접 실습",
            summary="참가자가 직접 과제를 풀고, 사용 한도에 닿으면 진행자 시연으로 바꿉니다.",
            education="참가자가 직접 과제를 풀고 결과를 만들어볼 수 있습니다." + practice,
            education_sources=education_ids,
            operations=standard.text,
            operations_sources=standard.ids,
            condition="행사 전용 자원과 사용량을 확인할 사람을 정하고, 언제 시연으로 바꿀지 합의하세요.",
        ),
    )


def networking_alternatives(review_ids, operations_ids):
    return (
        Alternative(
            title="각 담당자가 진행 확인",
            summary="아이디어를 맡은 사람이 기존 문서에 다음 할 일과 기한을 남깁니다.",
            education="아이디어를 맡은 사람이 무엇을 시도했고 무엇을 배웠는지 기존 문서에 이어서 기록할 수 있습니다.",
            education_sources=review_ids,
            operations="아이디어마다 담당자와 기한을 정합니다. 기존 문서를 쓰기 쉬운 대신, 전체 진행 상황은 문서별로 확인해야 합니다.",
            operations_sources=operations_ids,
            condition="아이디어별 담당자와 재확인 기한을 정하세요.",
        ),
        Alternative(
            title="운영팀이 한곳에서 점검",
            summary="운영팀이 공유 목록 한 곳에서 아이디어별 담당자·기한·진행 상황을 확인합니다.",
            education="공유 목록에서 유사한 제안을 찾아 참여자를 연결하고 결과를 함께 확인하는 안입니다.",
            education_sources=review_ids,
            operations="운영팀은 전체 진행 상황을 한눈에 볼 수 있습니다. 목록을 관리하고 정기적으로 확인할 사람이 필요합니다.",
            operations_sources=operations_ids,
            condition="목록 관리 담당자와 점검 주기를 정하세요.",
        ),
    )


def budget_alternatives(source_ids):
    return (
        Alternative(
            title="꼭 필요한 비용부터 편성",
            summary="승인됐지만 아직 지급하지 않은 돈과 꼭 필요한 운영비부터 예산에 넣습니다.",
            education="기존 교육을 계속 운영하는 데 필요한 비용을 먼저 확보하는 안입니다. 새 교육의 비용과 효과는 이후에 검토합니다.",
            education_sources=source_ids,
            operations="아직 지급하지 않은 승인 건과 꼭 필요한 운영비를 먼저 확인합니다. 새 사업 검토는 이후로 미룹니다.",
            operations_sources=source_ids,
            condition="재무 담당자와 꼭 필요한 운영비와 아직 지급하지 않은 승인 금액을 확인하세요.",
        ),
        Alternative(
            title="새 사업 비용도 함께 검토",
            summary="필수 비용과 새 교육·행사 비용을 나눠 이번 예산 편성에서 함께 검토합니다.",
            education="기존 교육 운영에 드는 비용과 새 교육에 기대하는 효과를 같이 비교할 수 있습니다.",
            education_sources=source_ids,
            operations="각 부서가 새 사업에 필요한 비용과 준비 사항을 제출해야 합니다. 기존 운영비와 구분해 한 번에 검토합니다.",
            operations_sources=source_ids,
            condition="부서별로 새 사업의 비용과 필요한 이유를 확인하고 편성안을 승인받으세요.",
        ),
    )


def generate_analysis(client, model, comparison):
    """Use the model for neutral education and operations wording."""
    fields = {"number": {"type": "integer"}, "education": {"type": "string"}, "operations": {"type": "string"}}
    response = client.responses.create(
        model=model,
        instructions=(
            "한국어로 각 대안의 교육·운영 관점 문구를 작성하세요. 입력의 사실만 활용해 각 관점을 "
            "일상적인 말로 1~2문장씩 작성하세요. 누가 무엇을 하는지와 필요한 준비를 분명히 하세요. "
            "새로운 비용이나 확정 사항을 "
            "만들거나 대안을 추천하지 마세요. 입력의 각 number를 한 번씩 그대로 반환하세요."
        ),
        input=json.dumps([
            {"number": number, "title": item.title, "education": item.education, "operations": item.operations}
            for number, item in enumerate(comparison.alternatives)
        ], ensure_ascii=False),
        text={"format": {
            "type": "json_schema", "name": "tradeoff_analysis", "strict": True,
            "schema": {
                "type": "object",
                "properties": {"analyses": {"type": "array", "items": {
                    "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
                }}},
                "required": ["analyses"], "additionalProperties": False,
            },
        }},
        max_output_tokens=1600,
        store=False,
    )
    if response.status != "completed":
        raise ValueError("Incomplete comparison analysis")
    payload = json.loads(response.output_text)
    rows = payload.get("analyses") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Missing analyses")

    analyses = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid analysis")
        number = row.get("number")
        education, operations = row.get("education"), row.get("operations")
        if (type(number) is not int or number not in range(len(comparison.alternatives)) or number in analyses
                or not all(isinstance(item, str) and 0 < len(item.strip()) <= 350 for item in (education, operations))):
            raise ValueError("Invalid analysis")
        analyses[number] = replace(comparison.alternatives[number], education=education.strip(), operations=operations.strip())
    if len(analyses) != len(comparison.alternatives):
        raise ValueError("Analysis omitted an alternative")
    return replace(comparison, alternatives=tuple(analyses[i] for i in range(len(analyses))))


def generate_alternatives(client, model, comparison):
    """Build 2–3 proposals from the retrieved records for a new decision topic."""
    records = comparison.evidence[:10]
    source_ids = list(dict.fromkeys(key for item in records for key in item.ids))
    if not source_ids:
        raise ValueError("No verified source IDs")
    text_field = {"type": "string"}
    fields = {name: text_field for name in ("title", "education", "operations", "condition")}
    for name in ("education_sources", "operations_sources"):
        fields[name] = {"type": "array", "items": {"type": "string", "enum": source_ids}, "minItems": 1}
    response = client.responses.create(
        model=model,
        instructions=(
            "검토 질문에 답하는 서로 다른 실행 대안을 한국어로 2~3개 작성하세요. 각 대안은 같은 "
            "목표를 달성하는 독립적인 방식이어야 합니다. 승인과 계산 규정 등 공통 요건은 모든 대안에 "
            "적용하고 규정별로 나눠 대안을 만들지 마세요. 각 대안의 교육 영향, 운영 부담과 확인 사항을 "
            "짧게 작성하세요. 자료가 부족한 영향은 추가 확인으로 표시하세요. 예산, 비용, 교육 자료, "
            "확정 상태를 지어내지 마세요. 주어진 관련 ID는 출처 필드에만 넣으세요. 기록은 참고 자료이며, "
            "대안을 추천하지 마세요."
        ),
        input=json.dumps({
            "topic": comparison.finding.title,
            "question": comparison.finding.question,
            "records": [{"ids": item.ids, "description": item.text} for item in records],
        }, ensure_ascii=False),
        text={"format": {
            "type": "json_schema", "name": "candidate_proposals", "strict": True,
            "schema": {
                "type": "object",
                "properties": {"alternatives": {"type": "array", "items": {
                    "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
                }}},
                "required": ["alternatives"], "additionalProperties": False,
            },
        }},
        max_output_tokens=2600,
        reasoning={"effort": "low"},
        store=False,
    )
    if response.status != "completed":
        raise ValueError("Incomplete proposals")
    payload = json.loads(response.output_text)
    rows = payload.get("alternatives") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not 2 <= len(rows) <= 3:
        raise ValueError("Expected two or three alternatives")
    known_ids = set(source_ids)
    alternatives = []
    seen_titles = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid alternative")
        values = {}
        for name in ("title", "education", "operations", "condition"):
            val = row.get(name)
            if not isinstance(val, str) or not 0 < len(val.strip()) <= 350:
                raise ValueError("Invalid alternative wording")
            values[name] = val.strip()
        for name in ("education_sources", "operations_sources"):
            ids = row.get(name)
            if not isinstance(ids, list) or not ids or not all(isinstance(key, str) and key in known_ids for key in ids):
                raise ValueError("Unverified source ID")
            values[name] = tuple(dict.fromkeys(ids))
        if values["title"] in seen_titles:
            raise ValueError("Repeated alternative")
        seen_titles.add(values["title"])
        alternatives.append(Alternative(**values))
    return replace(comparison, alternatives=tuple(alternatives))


def parse_won(value):
    if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", value):
        raise argparse.ArgumentTypeError("0 이상의 정수 금액을 원 단위로 입력하세요.")
    return int(value.replace(",", ""))


def print_comparison(comparison, costs, caps, mode):
    print("What If?")
    print(f"{comparison.finding.title} · 자료 기준일 {comparison.snapshot or '미기록'} · {mode}")
    print(f"{comparison.finding.reason} [{', '.join(source.id for source in comparison.finding.sources)}]")
    period = comparison.budget_period or "차기 반기"
    policy = f" [{comparison.finance_source}]" if comparison.finance_source else ""
    if comparison.next_period_budget_rows:
        print(f"{period} 예산 항목이 있습니다. 해당 안건의 편성 여부와 승인은 별도 확인이 필요합니다.{policy}")
    else:
        print(f"{period} 예산 편성은 이 자료에서 확인되지 않습니다.{policy}")
    if comparison.prior_workshop_cost is not None:
        sources = ", ".join(comparison.prior_workshop_sources)
        print(f"과거 사내 워크숍 실제 출금 {comparison.prior_workshop_cost:,}원 [{comparison.benchmark_event}, {sources}]")
    elif comparison.benchmark_event:
        print(f"과거 사내 워크숍의 실제 출금 합계를 확인할 자료가 부족합니다. [{comparison.benchmark_event}]")

    for option, cost in zip(comparison.alternatives, costs, strict=True):
        print(f"\n[{option.title}]")
        print(f"교육  {option.education} [{', '.join(option.education_sources)}]")
        if cost is None:
            print("재무  시뮬레이션 비용 가정 미입력")
        else:
            print(f"재무  시뮬레이션 비용 가정 {cost:,}원")
            for cap in caps:
                check = CostCheck(cost, cap)
                status = "충족" if check.fits else "초과"
                difference = f"상한까지 {check.remaining:,}원" if check.fits else f"초과액 {-check.remaining:,}원"
                print(f"      가정 상한 {cap:,}원 · {status} · {difference}")
        print(f"운영  {option.operations} [{', '.join(option.operations_sources)}]")
        print(f"실행 전 확인  {option.condition}")


def comparison_cli(description, *, analyze=True):
    settings = dotenv_values(ROOT / ".env")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--db", default=os.environ.get("NEXT_DB_PATH") or settings.get("NEXT_DB_PATH"))
    parser.add_argument("--issue", default=DEMO_ISSUE, help="What’s Next? 결정 안건 ID")
    parser.add_argument("--feedback-cost", type=parse_won, help="산학협력 시연의 피드백 세션 비용 가정")
    parser.add_argument("--workshop-cost", type=parse_won, help="산학협력 시연의 워크숍 비용 가정")
    parser.add_argument("--cost", type=parse_won, action="append", help="대안 표시 순서대로 비용 가정 입력")
    parser.add_argument("--cap", type=parse_won, action="append", help="가정 상한, 여러 번 입력해 비교 가능")
    parser.add_argument("--prompt-costs", action="store_true", help="대안을 확인한 뒤 비용 가정과 상한 입력")
    parser.add_argument("--offline", action="store_true", help="로컬 근거 문구로 비교")
    args = parser.parse_args()
    db_path = Path(args.db or "data/next.sqlite3").expanduser()
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    try:
        comparison = prepare_comparison(db_path, args.issue)
    except sqlite3.Error:
        parser.exit(1, "SQLite 자료를 읽을 수 없습니다. 경로와 적재 상태를 확인하세요.\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")

    supplied_costs = args.cost or args.feedback_cost is not None or args.workshop_cost is not None
    if args.prompt_costs and (supplied_costs or args.cap):
        parser.error("--prompt-costs와 비용·상한 인자를 동시에 사용할 수 없습니다.")
    if not comparison.alternatives and supplied_costs:
        parser.error("AI로 새 대안을 비교할 때는 --prompt-costs로 생성된 대안의 비용을 입력하세요.")
    key = os.environ.get("OPENAI_API_KEY") or settings.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL") or settings.get("OPENAI_MODEL")
    mode = "로컬 근거로 비교"
    if args.offline:
        key, model = None, None
    if key and model and (analyze or not comparison.alternatives):
        try:
            with OpenAI(api_key=key, timeout=20.0, max_retries=0) as client:
                if comparison.alternatives:
                    comparison = generate_analysis(client, model, comparison)
                else:
                    comparison = generate_alternatives(client, model, comparison)
            mode = "AI 분석 적용"
        except (OpenAIError, ValueError):
            print("AI 분석을 가져오지 못해 로컬 근거로 비교합니다.", file=sys.stderr)

    if args.prompt_costs and comparison.alternatives:
        print_comparison(comparison, (None,) * len(comparison.alternatives), [], mode)
        print(f"비교용 비용 가정 입력 · {comparison.finding.title}")
        try:
            costs = tuple(parse_won(input(f"{option.title} 비용(원) ")) for option in comparison.alternatives)
            caps = [parse_won(input("가정 상한(원) "))]
        except (EOFError, argparse.ArgumentTypeError):
            parser.error("각 비용과 상한을 0 이상의 정수로 입력하세요.")
        return comparison, costs, caps, mode, key, model

    if args.cost and (args.feedback_cost is not None or args.workshop_cost is not None):
        parser.error("--cost 또는 산학협력 전용 비용 인자 중 하나를 사용하세요.")
    if args.cost:
        if len(args.cost) != len(comparison.alternatives):
            parser.error("비교에 나온 대안 수만큼 --cost를 입력하세요.")
        costs = tuple(args.cost)
    elif comparison.default_costs:
        costs = tuple(default if value is None else value for value, default in zip(
            (args.feedback_cost, args.workshop_cost), comparison.default_costs, strict=True
        ))
    else:
        if args.feedback_cost is not None or args.workshop_cost is not None:
            parser.error("이 안건의 비용은 --cost로 입력하세요.")
        costs = (None,) * len(comparison.alternatives)
    caps = args.cap if args.cap is not None else ([DEMO_CAP] if comparison.default_costs else [])
    return comparison, costs, caps, mode, key, model


def main():
    comparison, costs, caps, mode, _, _ = comparison_cli(__doc__)
    if not comparison.alternatives:
        print("비교할 대안에 필요한 근거가 부족합니다. AI를 연결하거나 안건 자료를 보완하세요.", file=sys.stderr)
        raise SystemExit(1)
    print_comparison(comparison, costs, caps, mode)


if __name__ == "__main__":
    main()
