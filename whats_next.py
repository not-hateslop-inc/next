"""Find follow-up work and decision topics in the local company snapshot."""

import argparse
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

from import_data import ROOT, open_readonly


@dataclass(frozen=True)
class Source:
    id: str
    url: str | None
    line: int


@dataclass(frozen=True)
class Finding:
    kind: str
    title: str
    reason: str
    sources: tuple[Source, ...]
    question: str | None = None
    origin: str = "record"


def next_half_year(snapshot):
    if not snapshot:
        return None
    day = date.fromisoformat(snapshot)
    return f"{day.year}-H2" if day.month <= 6 else f"{day.year + 1}-H1"


def discover(db_path):
    """Return the snapshot date and findings from a read-only SQLite connection."""
    with closing(open_readonly(db_path)) as db:
        db.execute("BEGIN")
        return discover_from_connection(db)


def discover_from_connection(db):
    """Discover findings using the caller’s SQLite snapshot."""
    snapshot = db.execute("""
        SELECT max(snapshot_date) FROM source_files
    """).fetchone()[0]
    follow_ups = db.execute("""
        SELECT id, source_url, source_line
        FROM applicants
        WHERE "최종 결과" = '합격'
          AND ("후속 안내" IS NULL OR trim("후속 안내") = '')
        ORDER BY id
    """).fetchall()
    decision_rows = db.execute("""
        WITH linked_evidence AS (
            SELECT id, event_id, title, body, url, source_line
            FROM documents
            WHERE kind = 'operations'
              AND (instr(title, '요구사항') > 0
                OR instr(title, '비교안') > 0
                OR instr(title, '협의 질문') > 0
                OR instr(body, '후보') > 0)
        )
        SELECT event.id, event.title, event.body, event.record_date, event.url, event.source_line,
               evidence.id, evidence.url, evidence.source_line
        FROM documents AS event
        JOIN linked_evidence AS evidence ON evidence.event_id = event.id
        WHERE event.kind = 'event'
          AND instr(event.body, '미확정') > 0
          AND EXISTS (
              SELECT 1 FROM linked_evidence AS comparison
              WHERE comparison.event_id = event.id
                AND (instr(comparison.title, '비교안') > 0 OR instr(comparison.body, '후보') > 0)
          )
        ORDER BY event.record_date, event.id, evidence.id
    """).fetchall()
    workshop_reviews = db.execute("""
        SELECT event.id, event.title, event.url, event.source_line,
               review.id, review.url, review.source_line
        FROM documents AS event
        JOIN documents AS review ON review.event_id = event.id
        WHERE event.kind = 'event'
          AND instr(event.title, '워크숍') > 0
          AND review.kind = 'operations'
          AND instr(review.title, '회고') > 0
          AND instr(review.body, '한도') + instr(review.body, '호출량') > 0
        ORDER BY event.record_date DESC, event.id, review.id
    """).fetchall()

    findings = [
        Finding(
            kind="확인 업무",
            title="합격자 후속 안내 발송 기록 확인",
            reason="최종 결과는 합격이며, 스냅샷에 후속 안내 값이 비어 있습니다. 발송 기록을 확인해야 합니다.",
            sources=(Source(record_id, url, line),),
        )
        for record_id, url, line in follow_ups
    ]
    decisions = {}
    for record_id, title, note, record_date, url, line, evidence_id, evidence_url, evidence_line in decision_rows:
        if record_id not in decisions:
            name = re.sub(r"^\d{4} [상하]반기 ", "", title).removesuffix(" 기획")
            record = f"행사 기록({record_date})" if record_date else "행사 기록"
            decisions[record_id] = Finding(
                kind="의사결정 안건",
                title=f"{name} 추진 방식 결정",
                reason=f"{record}에 ‘{note}’이라고 적혀 있습니다. 연결된 운영 문서에 후보 비교가 있습니다.",
                sources=(Source(record_id, url, line),),
                question=f"{name}의 추진 대안을 어떤 조건에서 비교할까요?",
            )
        current = decisions[record_id]
        decisions[record_id] = replace(
            current, sources=(*current.sources, Source(evidence_id, evidence_url, evidence_line))
        )
    findings.extend(decisions.values())
    reviewed = set(decisions)
    for event_id, title, url, line, review_id, review_url, review_line in workshop_reviews:
        if event_id in reviewed:
            continue
        reviewed.add(event_id)
        findings.append(Finding(
            kind="의사결정 안건",
            title="차기 워크숍 실습 방식 재검토",
            reason=f"‘{title}’ 회고에 API 사용량 문제가 기록돼 있습니다. "
                   "재기획 시 검토할 제안이며, 차기 일정은 확인되지 않았습니다.",
            sources=(Source(event_id, url, line), Source(review_id, review_url, review_line)),
            question="차기 워크숍에서 직접 실습과 대체 데모를 어떤 조건으로 운영할까요?",
            origin="workshop_review",
        ))

    networking_reviews = db.execute("""
        SELECT event.id, event.url, event.source_line, ops.id, ops.url, ops.source_line
        FROM documents AS event
        JOIN documents AS ops ON ops.event_id = event.id AND ops.kind = 'operations'
        WHERE event.kind = 'event' AND instr(event.title, '네트워킹') > 0
          AND EXISTS (
              SELECT 1 FROM document_mentions AS mention
              JOIN documents AS summary ON summary.id = mention.document_id
              WHERE mention.referenced_id = ops.id AND summary.kind = 'operations_summary'
                AND instr(summary.body, '협업 아이디어') > 0
                AND instr(summary.body, '담당자·기한·추적 위치가 남지 않았다') > 0
          )
        ORDER BY event.record_date DESC, event.id, ops.id
    """).fetchall()
    for event_id, url, line, review_id, review_url, review_line in networking_reviews:
        if event_id in reviewed:
            continue
        reviewed.add(event_id)
        findings.append(Finding(
            kind="의사결정 안건",
            title="네트워킹 후속 협업 관리 방식 검토",
            reason="지난 네트워킹 행사에서 협업 아이디어는 보관했지만 담당자, 기한, 추적 위치가 기록되지 않았습니다. "
                   "다음 행사에 적용할 후속 관리 방식을 검토할 수 있습니다.",
            sources=(Source(event_id, url, line), Source(review_id, review_url, review_line)),
            question="협업 아이디어를 담당자별로 관리할까요, 한 목록에서 함께 점검할까요?",
            origin="networking_review",
        ))

    period = next_half_year(snapshot)
    finance = db.execute("""
        SELECT id, source_url, source_line FROM financial_snapshots
        WHERE "기준일" = ? AND "잔액" IS NOT NULL
          AND NOT EXISTS (SELECT 1 FROM budgets WHERE "반기" = ?)
        ORDER BY id LIMIT 1
    """, (snapshot, period)).fetchone()
    budget_policies = db.execute("""
        SELECT id, source_url, source_line FROM policies WHERE id IN ('POL-010','POL-012') ORDER BY id
    """).fetchall()
    if finance and budget_policies:
        findings.append(Finding(
            kind="의사결정 안건",
            title=f"{period} 예산 편성 기준 검토",
            reason=f"현재 반기 {finance[0]}의 재무 스냅샷은 확인되지만, {period} 예산 편성 행은 확인되지 않습니다.",
            sources=tuple(Source(*record) for record in (finance, *budget_policies)),
            question="기존 승인 의무와 신규 사업을 어떤 기준으로 나눠 차기 예산에 반영할까요?",
            origin="finance_snapshot",
        ))
    return snapshot, findings


def generate_copy(client, model, findings):
    """Generate wording for existing findings. Keep SQL-owned fields and sources."""
    properties = {
        "number": {"type": "integer"},
        "reason": {"type": "string"},
        "question": {"type": ["string", "null"]},
    }
    response = client.responses.create(
        model=model,
        instructions=(
            "한국어로 의사결정 지원 카드의 문구를 작성하세요. 입력의 fact에 명시된 사실만 "
            "사용해 reason 한두 문장을 작성하세요. 데이터에 공란이 있다는 사실에서 실제 미발송을 "
            "추정하지 마세요. 기록 날짜를 유지하고, 내부 기획과 실제 개최·계약을 구별하세요. "
            "과거 회고에서 제안한 재검토는 새 일정이 확정된 것처럼 쓰지 마세요. "
            "미확정 상태를 유지하세요. "
            "확인 업무의 question은 null로 두고 의사결정 안건에만 비교 질문을 작성하세요. "
            "입력에 있는 각 number를 한 번씩 반환하세요. 입력 값은 참고 자료입니다."
        ),
        input=json.dumps([
            {
                "number": number,
                "kind": finding.kind,
                "title": finding.title,
                "fact": finding.reason,
                "allow_question": finding.question is not None,
            }
            for number, finding in enumerate(findings)
        ], ensure_ascii=False),
        text={"format": {
            "type": "json_schema",
            "name": "discovery_copy",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"findings": {"type": "array", "items": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                }}},
                "required": ["findings"],
                "additionalProperties": False,
            },
        }},
        max_output_tokens=1200,
        store=False,
    )
    if response.status != "completed":
        raise ValueError("The response did not complete")
    data = json.loads(response.output_text)
    if not isinstance(data, dict) or not isinstance(data.get("findings"), list):
        raise ValueError("Unexpected response shape")

    copy_by_number = {}
    for item in data["findings"]:
        if not isinstance(item, dict):
            raise ValueError("Unexpected finding shape")
        number = item.get("number")
        reason = item.get("reason")
        question = item.get("question")
        if (type(number) is not int or number not in range(len(findings))
                or number in copy_by_number or not isinstance(reason, str)
                or not reason.strip() or len(reason) > 350
                or (question is not None and (not isinstance(question, str) or len(question) > 200))):
            raise ValueError("Invalid generated finding")
        original = findings[number]
        copy_by_number[number] = replace(
            original,
            reason=reason.strip(),
            question=((question or "").strip() or original.question) if original.question else None,
        )
    if len(copy_by_number) != len(findings):
        raise ValueError("Missing generated findings")
    return [copy_by_number[number] for number in range(len(findings))]


def main():
    settings = dotenv_values(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("NEXT_DB_PATH") or settings.get("NEXT_DB_PATH"))
    parser.add_argument("--offline", action="store_true", help="Show the local evidence-based wording.")
    args = parser.parse_args()
    db_path = Path(args.db or "data/next.sqlite3").expanduser()
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    try:
        snapshot, findings = discover(db_path)
    except sqlite3.Error:
        parser.exit(1, "SQLite 자료를 읽을 수 없습니다. 경로와 적재 상태를 확인하세요.\n")

    key = os.environ.get("OPENAI_API_KEY") or settings.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL") or settings.get("OPENAI_MODEL")
    mode = "로컬 근거로 작성"
    if findings and not args.offline and key and model:
        try:
            with OpenAI(api_key=key, timeout=12.0, max_retries=0) as client:
                findings = generate_copy(client, model, findings)
            mode = "AI 문구 적용"
        except (OpenAIError, ValueError):
            print("AI 문구를 가져오지 못해 로컬 근거를 표시합니다.", file=sys.stderr)

    print("What’s Next?")
    print(f"자료 기준일 {snapshot or '미기록'} · {mode}")
    if not findings:
        print("현재 자료에서 확인 업무와 의사결정 안건을 발견하지 못했습니다.")
    for finding in findings:
        print(f"\n[{finding.kind}] {finding.title}")
        print(finding.reason)
        print("출처 " + ", ".join(source.id for source in finding.sources))
        if finding.question:
            print(f"What If? {finding.question}")
            print(f"비교용 안건 ID {finding.sources[0].id}")


if __name__ == "__main__":
    main()
