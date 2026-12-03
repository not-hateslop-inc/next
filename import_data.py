"""Build a local SQLite snapshot from the two read-only Markdown inputs."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parent
APPLICATION_ID = 0x4E455854
MD_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
EDUCATION_PERIODS = ("2025-H2", "2026-H1", "2026-H2")
EDUCATION_TABLE = "정기 교육 세션 DB"


@dataclass(frozen=True)
class Table:
    name: str
    section: str
    header: str
    key_pattern: str
    source_label: str
    tab_id: int | None = None


TABLES = (
    Table("financial_snapshots", "예산", "반기", r"\d{4}-H[12]", "회계 데이터 원본", 588724716),
    Table("budgets", "예산", "예산 ID", r"BUD-.+", "회계 데이터 원본", 588724716),
    Table("transactions", "거래내역", "거래 ID", r"TXN-.+", "회계 데이터 원본", 1052694386),
    Table("claims", "정산요청", "정산 ID", r"CLM-.+", "회계 데이터 원본", 1334794307),
    Table("payments", "지급예정", "지급예정 ID", r"PAY-.+", "회계 데이터 원본", 1303548427),
    Table("policies", "권한기준", "규칙 ID", r"POL-.+", "회계 데이터 원본", 819857610),
    Table("recruitment_totals", "채용 현황", "반기", r"\d{4} [상하]반기|합계", "채용 Excel 원본"),
    Table("applicants", "지원자 기록", "지원자 ID", r"APP-.+", "채용 Excel 원본"),
    Table("calendar_events", "공통 캘린더 일정", "시작일", r"\d{4}-\d{2}-\d{2}", "공통 캘린더"),
)

INTEGER_COLUMNS = {
    "기초 잔액", "예상 수입", "실제 수입", "실제 지출", "잔액", "승인된 미지급액",
    "지급 반영 잔액", "검토 전 요청액", "편성액", "집행액", "잔여 예산",
    "미지급 반영 잔여 예산", "금액", "요청액", "승인액", "예정액", "우선순위",
    "지원", "합격", "불합격", "지원 철회",
}

SCHEMA = """
CREATE TABLE source_files (
    id TEXT PRIMARY KEY, file_name TEXT NOT NULL, sha256 TEXT NOT NULL,
    snapshot_date TEXT, observed_date TEXT
) STRICT;
CREATE TABLE source_links (
    source_id TEXT NOT NULL REFERENCES source_files(id),
    source_line INTEGER NOT NULL, label TEXT NOT NULL, url TEXT NOT NULL,
    PRIMARY KEY (source_id, source_line, url, label)
) STRICT;
CREATE TABLE documents (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL,
    evidence_level TEXT NOT NULL CHECK (evidence_level IN ('index', 'summary')),
    event_id TEXT, record_date TEXT, period TEXT, url TEXT,
    source_id TEXT NOT NULL REFERENCES source_files(id), source_line INTEGER NOT NULL
) STRICT;
CREATE INDEX documents_event_id ON documents (event_id);
CREATE VIRTUAL TABLE document_search USING fts5(
    title, body, content='documents', content_rowid='rowid', tokenize='trigram'
);
CREATE TABLE document_mentions (
    document_id TEXT NOT NULL REFERENCES documents(id), referenced_id TEXT NOT NULL,
    PRIMARY KEY (document_id, referenced_id)
) STRICT;
CREATE INDEX document_mentions_referenced_id ON document_mentions (referenced_id);
CREATE TABLE notion_education_index (
    document_id TEXT PRIMARY KEY REFERENCES documents(id),
    notion_page_id TEXT NOT NULL UNIQUE, title TEXT NOT NULL, url TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES source_files(id), source_line INTEGER NOT NULL
) STRICT;
"""


def read_source(db, source_id, path):
    raw = path.read_bytes()
    content = raw.decode("utf-8-sig").replace("\r\n", "\n")
    dates = {
        date.fromisoformat(value).isoformat()
        for value in re.findall(r"기준일(?:은|\s*[:·])?\s*(\d{4}-\d{2}-\d{2})", content)
    }
    if len(dates) != 1:
        raise ValueError(f"Expected one snapshot date in {path.name}")
    db.execute(
        "INSERT INTO source_files (id, file_name, sha256, snapshot_date) VALUES (?, ?, ?, ?)",
        (source_id, unicodedata.normalize("NFC", path.name), hashlib.sha256(raw).hexdigest(), dates.pop()),
    )
    links = {}
    for line_number, line in enumerate(content.splitlines(), 1):
        for label, url in MD_LINK.findall(line):
            links.setdefault(label, url)
            db.execute("INSERT OR IGNORE INTO source_links VALUES (?, ?, ?, ?)", (source_id, line_number, label, url))
    return content, links


def csv_blocks(content):
    pattern = re.compile(r"^(#{2,3}) +([^\n]+)$|^```csv\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
    blocks = {}
    heading = None
    for match in pattern.finditer(content):
        if match[1]:
            heading = re.sub(r"^\d+\. | \d+개$", "", match[2].strip())
            continue
        if heading is None or heading in blocks:
            raise ValueError(f"Unexpected CSV block near {heading}")
        blocks[heading] = (content.count("\n", 0, match.start(3)), match[3])
    return blocks


def quote_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def normalize_cell(column, value):
    if value == "":
        return None
    if column in INTEGER_COLUMNS:
        if value in ("-", "—"):
            return None
        return int(value.replace(",", ""))
    return value


def import_table(db, table, block, links):
    offset, csv_text = block
    reader = csv.reader(io.StringIO(csv_text), strict=True)
    header = next((row for row in reader if row and row[0] == table.header), None)
    if not header or len(set(header)) != len(header) or not all(header):
        raise ValueError(f"Missing or invalid header for {table.name}")

    columns = ", ".join(
        f"{quote_identifier(column)} {'INTEGER' if column in INTEGER_COLUMNS else 'TEXT'}"
        for column in header
    )
    db.execute(f"""
        CREATE TABLE {table.name} (
            id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES source_files(id),
            source_line INTEGER NOT NULL, source_url TEXT NOT NULL, raw_json TEXT NOT NULL,
            {columns}
        ) STRICT
    """)
    params = ", ".join("?" for _ in range(len(header) + 5))
    url = links[table.source_label]
    if table.tab_id is not None:
        url = url.split("#", 1)[0].split("?", 1)[0] + f"#gid={table.tab_id}"

    previous_line = reader.line_num
    rows = []
    for row in reader:
        line = offset + previous_line + 1
        previous_line = reader.line_num
        if not row or not re.fullmatch(table.key_pattern, row[0]):
            continue
        if len(row) > len(header):
            raise ValueError(f"{table.name}, source line {line}: more cells than headers")
        fields = dict(zip(header, row + [""] * (len(header) - len(row)), strict=True))
        record_id = f"calendar:{line}" if table.name == "calendar_events" else row[0]
        rows.append((
            record_id, "appendix", line, url, json.dumps(fields, ensure_ascii=False),
            *(normalize_cell(column, value) for column, value in fields.items()),
        ))
    if not rows:
        raise ValueError(f"No rows found for {table.name}")
    db.executemany(f"INSERT INTO {table.name} VALUES ({params})", rows)
    for column in ("관련 일정 ID", "EVT-ID", "예산 ID", "연결 거래 ID", "시작일", "반기"):
        if column in header and column != table.header:
            db.execute(f"CREATE INDEX {table.name}_col_{header.index(column)} ON {table.name} ({quote_identifier(column)})")
    return len(rows)


def insert_document(db, document_id, kind, title, body, source, line, *,
                    level="index", event_id=None, record_date=None, period=None, url=None):
    db.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (document_id, kind, title, body, level, event_id, record_date, period, url, source, line),
    )


def import_documents(db, context, appendix, links):
    section = ""
    for line, text in enumerate(context.splitlines(), 1):
        if text.startswith("### "):
            section = text[4:]
        if re.match(r"^\| (?:EVT|OPS)-\d+ \|", text):
            key, link, reference, body = (cell.strip() for cell in text.strip().strip("|").split("|"))
            title, url = MD_LINK.fullmatch(link).groups()
            if key.startswith("EVT-"):
                insert_document(db, key, "event", title, body, "context", line,
                                record_date=date.fromisoformat(reference).isoformat(), url=url)
            else:
                event_id = reference if re.fullmatch(r"EVT-\d+", reference) else None
                insert_document(db, key, "operations", title, body, "context", line,
                                event_id=event_id, url=url)
        elif section.startswith("정기 교육 세션") and re.match(r"^\| \d{2} \|", text):
            number, *cells = (cell.strip() for cell in text.strip().strip("|").split("|"))
            for period, cell in zip(EDUCATION_PERIODS, cells, strict=True):
                if cell == "—":
                    continue
                month_day, title = cell.split(maxsplit=1)
                insert_document(db, f"EDU-{period}-{number}", "education_session", title, "",
                                "context", line, period=period, url=links[EDUCATION_TABLE],
                                record_date=date.fromisoformat(f"{period[:4]}-{month_day}").isoformat())
        elif section in {"본문에서 확인한 운영 사례", "확인한 교육·지식 문서"} and text.startswith("- **"):
            title = text.split("**", 2)[1]
            kind = "operations_summary" if section.startswith("본문") else "education_summary"
            doc_id = f"context:{line}"
            insert_document(db, doc_id, kind, title, text, "context", line, level="summary")
            refs = set(re.findall(r"\b(?:OPS|EVT)-\d{3}\b|\bEDU-\d{4}-H[12]-\d{2}\b", text))
            for first, last in re.findall(r"OPS-(\d{3})~(\d{3})", text):
                refs.update(f"OPS-{i:03}" for i in range(int(first), int(last) + 1))
            db.executemany("INSERT INTO document_mentions VALUES (?, ?)", [(doc_id, ref) for ref in sorted(refs)])

    for line, text in enumerate(appendix.splitlines(), 1):
        if text.startswith("- [edu-"):
            title, url = MD_LINK.search(text).groups()
            repo = url.removeprefix("https://github.com/").rstrip("/")
            insert_document(db, f"github:{repo}", "education_repository", title, "", "appendix", line, url=url)


def import_notion_education_index(db, path):
    raw = path.read_bytes()
    stream = io.StringIO(raw.decode("utf-8-sig"))
    observed = date.fromisoformat(stream.readline().removeprefix("# Observed ").strip()).isoformat()
    source = "notion_education_index"
    db.execute(
        "INSERT INTO source_files (id, file_name, sha256, observed_date) VALUES (?, ?, ?, ?)",
        (source, path.name, hashlib.sha256(raw).hexdigest(), observed),
    )
    reader = csv.DictReader(stream, delimiter="\t", strict=True)
    if reader.fieldnames != ["document_id", "notion_page_id", "title"]:
        raise ValueError("Unexpected Notion index header")
    for row in reader:
        page_id = row["notion_page_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", page_id or ""):
            raise ValueError(f"Invalid Notion page ID at line {reader.line_num + 1}")
        line = reader.line_num + 1
        url = f"https://app.notion.com/p/{page_id}"
        document_id = row["document_id"]
        if document_id:
            updated = db.execute(
                "UPDATE documents SET url = ? WHERE id = ? AND kind = 'education_session'",
                (url, document_id),
            )
            if updated.rowcount != 1:
                raise ValueError(f"Notion index references an unknown education session: {document_id}")
            title = db.execute("SELECT title FROM documents WHERE id = ?", (document_id,)).fetchone()[0]
        else:
            document_id = f"notion:{page_id}"
            title = row["title"]
            if not title:
                raise ValueError(f"Missing Notion document title at line {line}")
            insert_document(db, document_id, "education_document", title, "", source, line, url=url)
        db.execute("INSERT INTO notion_education_index VALUES (?, ?, ?, ?, ?, ?)",
                   (document_id, page_id, title, url, source, line))


def open_readonly(path):
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def build_database(context_path, appendix_path, output_path, notion_index_path=None):
    output = Path(output_path).expanduser()
    inputs = [Path(path).expanduser().resolve(strict=True) for path in (context_path, appendix_path)]
    notion_index = Path(notion_index_path).expanduser().resolve(strict=True) if notion_index_path else None
    if output.is_symlink() or output.resolve() in [*inputs, notion_index] or inputs[0] == inputs[1]:
        raise ValueError("Use two different Markdown inputs and a separate database file")
    if output.exists():
        with closing(open_readonly(output)) as existing:
            if existing.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
                raise ValueError(f"Refusing to replace an unrelated database: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".next-", suffix=".sqlite3", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with closing(sqlite3.connect(temp_path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            db.execute("PRAGMA user_version = 2")
            context, links = read_source(db, "context", inputs[0])
            appendix, appendix_links = read_source(db, "appendix", inputs[1])
            if db.execute("SELECT count(DISTINCT snapshot_date) FROM source_files").fetchone()[0] != 1:
                raise ValueError("The Markdown snapshot dates differ")
            links.update(appendix_links)
            blocks = csv_blocks(appendix)
            counts = {table.name: import_table(db, table, blocks[table.section], links) for table in TABLES}
            import_documents(db, context, appendix, links)
            if notion_index is not None:
                import_notion_education_index(db, notion_index)
                counts["notion_education_index"] = db.execute("SELECT count(*) FROM notion_education_index").fetchone()[0]
            db.execute("INSERT INTO document_search(document_search) VALUES ('rebuild')")
            counts.update(db.execute("SELECT kind, count(*) FROM documents GROUP BY kind"))
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("SQLite integrity check failed")
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    return counts


def main():
    settings = dotenv_values(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default=os.environ.get("NEXT_CONTEXT_PATH") or settings.get("NEXT_CONTEXT_PATH"))
    parser.add_argument("--appendix", default=os.environ.get("NEXT_APPENDIX_PATH") or settings.get("NEXT_APPENDIX_PATH"))
    parser.add_argument("--notion-index", default=os.environ.get("NEXT_NOTION_INDEX_PATH") or settings.get("NEXT_NOTION_INDEX_PATH"))
    parser.add_argument("--output", default=os.environ.get("NEXT_DB_PATH") or settings.get("NEXT_DB_PATH") or ROOT / "data/next.sqlite3")
    args = parser.parse_args()
    if not args.context or not args.appendix:
        parser.error("Set --context and --appendix or NEXT_CONTEXT_PATH and NEXT_APPENDIX_PATH")
    try:
        counts = build_database(args.context, args.appendix, args.output, args.notion_index)
    except (OSError, ValueError, sqlite3.Error, csv.Error, KeyError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")
    print(f"SQLite snapshot: {Path(args.output).expanduser().resolve()}")
    for kind, count in counts.items():
        print(f"{kind}: {count}")


if __name__ == "__main__":
    main()
