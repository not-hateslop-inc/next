"""Streamlit interface for discovery, comparison, and conditional recommendations."""

import os
import re
import sqlite3
from contextlib import closing
from html import escape
from pathlib import Path
from urllib.parse import quote, urlsplit

import streamlit as st
from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

from how_about import explain, recommend
from import_data import ROOT, open_readonly
from what_if import DEMO_CAP, CostCheck, generate_alternatives, generate_analysis, prepare_comparison
from whats_next import discover


EXAMPLE_ASSUMPTIONS = {
    "workshop_review": (1_200_000, (800_000, 1_600_000)),
    "finance_snapshot": (1_500_000, (1_000_000, 1_800_000)),
    "networking_review": (500_000, (400_000, 700_000)),
}
WON_PER_MANWON = 10_000
MANWON_INPUT = re.compile(r"(?P<whole>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))(?:\.(?P<fraction>[0-9]{1,4}))?")


def load_sources(db_path):
    with closing(open_readonly(db_path)) as db:
        return dict(db.execute("""
            SELECT id, url FROM documents
            UNION ALL SELECT id, source_url FROM applicants
            UNION ALL SELECT id, source_url FROM financial_snapshots
            UNION ALL SELECT id, source_url FROM transactions
            UNION ALL SELECT id, source_url FROM policies
        """))


def show_sources(ids, urls):
    links = []
    for key in dict.fromkeys(ids):
        url = urls.get(key)
        if url and urlsplit(url).scheme == "https":
            safe_url = quote(url, safe=":/?=&%#@+;,~")
            links.append(f"[{key}]({safe_url})")
        else:
            links.append(f"`{key}`")
    if links:
        st.caption("출처  " + " · ".join(links))


def apply_ai(label, operation, key, model, *args):
    with st.spinner(label):
        try:
            with OpenAI(api_key=key, timeout=20.0, max_retries=0) as client:
                return operation(client, model, *args)
        except (OpenAIError, ValueError):
            st.warning("AI 응답을 확인하지 못했습니다. 현재 확인된 자료로 계속 진행할 수 있습니다.")
    return None


def format_manwon(amount):
    whole, fraction = divmod(abs(amount), WON_PER_MANWON)
    sign = "-" if amount < 0 else ""
    return f"{sign}{whole:,}.{fraction:04d}".rstrip("0").rstrip(".")


def parse_manwon(value):
    value = value.strip()
    if not value:
        return None
    match = MANWON_INPUT.fullmatch(value)
    if match is None:
        raise ValueError("0 이상의 금액을 소수 넷째 자리까지 입력하세요.")
    whole = int(match["whole"].replace(",", ""))
    fraction = int((match["fraction"] or "").ljust(4, "0"))
    return whole * WON_PER_MANWON + fraction


def set_cap(scenario, widget_key, amount):
    scenario["cap"] = amount
    st.session_state[widget_key] = format_manwon(amount)


def fill_example(scenario, widget_prefix, cap, costs):
    for field, amount in (("cap", cap), *enumerate(costs)):
        widget_key = f"{widget_prefix}:{field}"
        if not st.session_state.get(widget_key, "").strip():
            scenario[field] = amount
            st.session_state[widget_key] = format_manwon(amount)


def read_amount(label, scenario, field, widget_key, help_text=None):
    if widget_key not in st.session_state:
        amount = scenario[field]
        st.session_state[widget_key] = format_manwon(amount) if amount is not None else ""
    value = st.text_input(
        label, placeholder="미입력", key=widget_key, value=None, help=help_text,
    )
    try:
        amount = parse_manwon(value)
    except ValueError as exc:
        st.caption(str(exc))
        amount = None
    scenario[field] = amount
    return amount


def show_costs(comparison, issue_id):
    titles = tuple(option.title for option in comparison.alternatives)
    scenario_key = (issue_id, titles)
    scenarios = st.session_state.scenarios
    if scenario_key not in scenarios:
        defaults = comparison.default_costs or (None,) * len(titles)
        scenarios[scenario_key] = {
            "cap": DEMO_CAP if comparison.default_costs else None,
            **{index: amount for index, amount in enumerate(defaults)},
        }
    scenario = scenarios[scenario_key]
    widget_prefix = "manwon:" + repr((st.session_state.revision[1:], scenario_key))
    cap_key = f"{widget_prefix}:cap"

    cap = read_amount("비용 상한 (만 원)", scenario, "cap", cap_key, "예를 들어 150은 150만 원입니다.")
    if comparison.default_costs:
        with st.container(horizontal=True, gap="small"):
            for amount in (900_000, DEMO_CAP, 3_000_000):
                st.button(
                    f"{format_manwon(amount)}만 원", key=f"{widget_prefix}:set:{amount}",
                    help=f"비용 상한을 {format_manwon(amount)}만 원으로 설정",
                    on_click=set_cap, args=(scenario, cap_key, amount),
                )
    costs = []
    with st.container(key="option-cards"):
        columns = st.columns(len(titles), gap="small")
        for index, (column, option) in enumerate(zip(columns, comparison.alternatives, strict=True)):
            with column, st.container(border=True, key=f"cost-option-{index}", gap="small"):
                summary = f"<p>{escape(option.summary)}</p>" if option.summary else ""
                st.html(f'<header class="option-description"><h3>{escape(option.title)}</h3>{summary}</header>')
                cost = read_amount("비용 가정 (만 원)", scenario, index, f"{widget_prefix}:{index}")
                costs.append(cost)
                if cap is not None and cost is not None:
                    show_cost_status(cost, cap)
    if cap is None or any(cost is None for cost in costs):
        st.caption("비용 상한과 각 방법의 예상 비용을 입력하면 얼마가 남거나 넘는지 볼 수 있어요.")
        example = EXAMPLE_ASSUMPTIONS.get(comparison.finding.origin)
        if example and len(example[1]) == len(titles):
            st.button(
                "예시 금액 넣기", key=f"{widget_prefix}:example",
                help="비어 있는 칸에만 시연용 가정을 넣습니다. 실행 전 실제 견적과 승인 예산을 확인하세요.",
                on_click=fill_example, args=(scenario, widget_prefix, *example),
            )
    return tuple(costs), cap


def show_cost_status(cost, cap):
    check = CostCheck(cost, cap)
    status, tone = ("상한 이내", "fits") if check.fits else ("상한 초과", "over")
    amount = format_manwon(abs(check.remaining))
    difference = f"{amount}만 원 {'여유' if check.fits else '초과'}" if check.remaining else "상한과 같음"
    st.html(f'<p class="option-status"><b class="{tone}">{status}</b><span>{difference}</span></p>')


def show_stage(title, subtitle):
    st.html(f'<header class="stage-head"><h2>{escape(title)}</h2><p>{escape(subtitle)}</p></header>')


def show_pending(message):
    st.html(f'<p class="stage-pending">{escape(message)}</p>')


def show_discovery_note(heading, body):
    st.html(f'<section class="discovery-section"><h3>{escape(heading)}</h3>'
            f'<p class="discovery-reason">{escape(body)}</p></section>')


@st.dialog("세 부서 비교와 출처", width="large")
def show_comparison_details(comparison, costs, urls, ai_applied=False):
    if ai_applied:
        st.caption("AI가 교육 효과와 운영 부담 설명을 정리했습니다.")
    if comparison.budget_period:
        if comparison.next_period_budget_rows:
            st.write(f"{comparison.budget_period} 예산 항목이 있습니다. 안건별 편성과 승인은 확인이 필요합니다.")
        else:
            st.write(f"{comparison.budget_period} 예산 편성은 이 자료에서 확인되지 않습니다.")
        if comparison.finance_source:
            show_sources((comparison.finance_source,), urls)
    if comparison.prior_workshop_cost is not None:
        st.write(f"과거 사내 워크숍 실제 출금 {format_manwon(comparison.prior_workshop_cost)}만 원")
        show_sources((comparison.benchmark_event, *comparison.prior_workshop_sources), urls)
    elif comparison.benchmark_event:
        st.write("과거 사내 워크숍의 실제 출금 합계를 확인할 자료가 부족합니다.")
        show_sources((comparison.benchmark_event,), urls)

    tabs = st.tabs([option.title for option in comparison.alternatives])
    for tab, option, cost in zip(tabs, comparison.alternatives, costs, strict=True):
        with tab:
            st.markdown("**교육·지식관리**")
            st.write(option.education)
            show_sources(option.education_sources, urls)
            st.markdown("**재무·회계**")
            st.write(f"추가 비용 가정 {format_manwon(cost)}만 원" if cost is not None else "추가 비용 가정 미입력")
            st.caption("실제 예산 편성과 승인 여부는 실행 전에 확인합니다.")
            st.markdown("**운영·기획**")
            st.write(option.operations)
            show_sources(option.operations_sources, urls)
            st.markdown("**대안 실행 전 확인**")
            st.write(option.condition)


@st.dialog("판단 근거와 실행 조건", width="medium")
def show_recommendation_details(comparison, result, costs, cap, issue_id, urls, key, model):
    st.write(result.reason)
    for check in result.checks:
        st.write(f"• {check}")
    show_sources(result.sources, urls)
    if not result.title or not key or not model:
        return
    explanation_key = (issue_id, costs, cap, result)
    if st.button("AI 판단 설명", key=f"explain:{issue_id}"):
        explanation = apply_ai("판단 이유를 정리하는 중입니다.", explain, key, model, comparison, result)
        if explanation:
            st.session_state.explanation = (explanation_key, explanation)
    cached_key, explanation = st.session_state.get("explanation", (None, None))
    if cached_key == explanation_key:
        st.info(explanation)


def show_recommendation(comparison, costs, cap, issue_id, urls, key, model):
    result = recommend(comparison, costs, cap)
    tone = "" if result.title else "hold"
    selected = f"<div>{escape(result.title)}</div>" if result.title else ""
    st.html(f'<div class="decision-card {tone}" role="status"><strong>{result.status}</strong>{selected}</div>')
    st.markdown("**왜 이 안인가요?**" if result.title else "**왜 보류했나요?**")
    st.write(result.reason.partition(". ")[0].rstrip(".") + "." if result.title else result.reason)
    if result.title:
        cost = next(cost for option, cost in zip(comparison.alternatives, costs, strict=True)
                    if option.title == result.title)
        check = CostCheck(cost, cap)
        st.caption(f"비용 가정 {format_manwon(cost)}만 원 · 상한 {format_manwon(cap)}만 원 · "
                   f"{format_manwon(check.remaining)}만 원 여유")
    if result.checks:
        st.markdown("**다음에 할 일**")
        for check in result.checks:
            st.html(f'<p class="preview-line">{escape(check)}</p>')
    if st.button(f"판단 근거 {len(result.sources)}건", key=f"recommendation-details:{issue_id}"):
        show_recommendation_details(comparison, result, costs, cap, issue_id, urls, key, model)


def show_brand(snapshot, ai_configured):
    mode = "AI 설정됨" if ai_configured else "로컬 분석"
    label = f"자료 기준일 {escape(snapshot)}" if snapshot else "자료 점검 대기"
    st.html(f"""
        <header class="brand-header">
          <div class="brand-copy">
            <h1>헤슬냥이</h1>
            <p><strong>기업 의사결정 치트시트</strong></p>
          </div>
          <div class="workspace-meta">
            <strong>{label}</strong>
            <span>{mode}</span>
          </div>
        </header>
    """)


def main():
    st.set_page_config(page_title="헤슬냥이 | 기업 의사결정 치트시트", layout="wide")
    st.html(ROOT / "dashboard.css")
    settings = dotenv_values(ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY") or settings.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL") or settings.get("OPENAI_MODEL")
    db_path = Path(os.environ.get("NEXT_DB_PATH") or settings.get("NEXT_DB_PATH") or "data/next.sqlite3").expanduser()
    if not db_path.is_absolute():
        db_path = ROOT / db_path

    try:
        metadata = db_path.stat()
        revision = (str(db_path), metadata.st_ino, metadata.st_mtime_ns)
    except OSError:
        show_brand(None, bool(key and model))
        st.error("로컬 자료를 열 수 없습니다. `python import_data.py`로 DB를 생성하고 경로를 확인하세요.")
        return

    if st.session_state.get("revision") != revision:
        st.session_state.update(
            revision=revision, discovery=None, comparisons={}, scenarios={},
            explanation=(None, None), judgments=set(),
        )
        st.session_state.pop("active_issue", None)
    discovery = st.session_state.setdefault("discovery", None)
    judgments = st.session_state.setdefault("judgments", set())
    snapshot, findings, urls = discovery if discovery is not None else (None, (), {})
    show_brand(snapshot, bool(key and model))
    with st.container(key="dashboard"):
        discovery_panel, comparison_panel, recommendation_panel = st.columns([1, 1.38, 1], gap="medium")

    issue_id, finding = None, None
    with discovery_panel, st.container(border=True, key="discovery-panel", gap="small"):
        show_stage("What’s Next?", "놓친 업무와 결정할 안건을 찾습니다.")
        if discovery is None:
            show_pending("안건 찾기를 누르면 자료에서 확인할 업무와 의사결정 안건을 골라냅니다.")
            if st.button("안건 찾기", type="primary", width="stretch"):
                try:
                    snapshot, findings = discover(db_path)
                    urls = load_sources(db_path)
                except (OSError, sqlite3.Error):
                    st.error("자료를 점검할 수 없습니다. 로컬 DB 상태를 확인하세요.")
                else:
                    st.session_state.discovery = (snapshot, findings, urls)
                    st.session_state.pop("active_issue", None)
                    st.rerun()
        decisions = {item.sources[0].id: item for item in findings if item.question}
        follow_ups = [item for item in findings if not item.question]
        if decisions:
            issue_id = st.radio(
                f"의사결정 안건 {len(decisions)}건", list(decisions), index=None, key="active_issue",
                format_func=lambda value: decisions[value].title,
            )
            if issue_id is not None:
                finding = decisions[issue_id]
                show_discovery_note("왜 이 안건이 나왔나요?", finding.reason)
                show_sources((source.id for source in finding.sources), urls)
                st.html(f'<p class="discovery-reason">{escape(finding.question)}</p>')
        elif discovery is not None:
            st.info("현재 자료에서 의사결정 안건을 발견하지 못했습니다.")
        if follow_ups:
            st.markdown(f"**확인 업무 {len(follow_ups)}건**")
            for item in follow_ups:
                show_discovery_note(item.title, item.reason)
                show_sources((source.id for source in item.sources), urls)

    comparison, costs, cap = None, (), None
    with comparison_panel, st.container(border=True, key="comparison-panel", gap="small"):
        show_stage("What If?", "대안을 비교하고 비용을 다시 계산합니다.")
        if issue_id is not None:
            try:
                comparison = prepare_comparison(db_path, issue_id)
            except (sqlite3.Error, ValueError):
                st.warning("이 안건의 비교 근거를 불러오지 못했습니다.")
        else:
            show_pending("왼쪽에서 안건을 선택하면 대안과 비용을 비교할 수 있습니다.")
        if comparison:
            cached = st.session_state.comparisons
            previous = cached.get(issue_id)
            if previous and (not comparison.alternatives or
                             tuple(option.title for option in previous.alternatives)
                             == tuple(option.title for option in comparison.alternatives)):
                comparison = previous
            if not comparison.alternatives:
                st.caption("이 안건의 비교안을 구성할 근거가 필요합니다.")
                if key and model and st.button("AI 대안 생성", key=f"ai_compare:{issue_id}"):
                    updated = apply_ai("조회된 근거로 대안을 검토하는 중입니다.",
                                       generate_alternatives, key, model, comparison)
                    if updated:
                        cached[issue_id] = updated
                        st.rerun()

            if comparison.alternatives:
                costs, cap = show_costs(comparison, issue_id)
                with st.container(horizontal=True, vertical_alignment="center"):
                    if st.button("세 부서 비교와 출처"):
                        show_comparison_details(comparison, costs, urls)
                    if key and model and st.button(
                        "AI로 장단점 정리",
                        key=f"ai_rewrite:{issue_id}",
                        help="교육 효과와 운영 부담 설명을 정리합니다. 비용 판정은 입력한 금액으로 계산합니다.",
                    ):
                        updated = apply_ai("조회된 근거로 대안을 검토하는 중입니다.",
                                           generate_analysis, key, model, comparison)
                        if updated:
                            cached[issue_id] = updated
                            comparison = updated
                            show_comparison_details(comparison, costs, urls, ai_applied=True)

    with recommendation_panel, st.container(border=True, key="recommendation-panel", gap="small"):
        show_stage("How About?", "어떤 안을 고를지와 다음에 할 일을 알려줍니다.")
        if comparison and comparison.alternatives:
            judgment_key = (issue_id, tuple(option.title for option in comparison.alternatives))
            if judgment_key in judgments:
                show_recommendation(comparison, costs, cap, issue_id, urls, key, model)
            else:
                ready = cap is not None and all(cost is not None for cost in costs)
                show_pending("판단 보기를 누르면 어떤 안이 맞는지와 그 이유를 볼 수 있습니다." if ready
                             else "What If?에서 비용 상한과 대안별 비용을 먼저 입력하세요.")
                if st.button("판단 보기", type="primary", width="stretch", disabled=not ready):
                    judgments.add(judgment_key)
                    st.rerun()
        else:
            show_pending("대안 비교가 준비되면 판단을 요청할 수 있습니다.")


if __name__ == "__main__":
    main()
