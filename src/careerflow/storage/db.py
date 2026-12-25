"""SQLite persistence for job deduplication, matched applications, and run telemetry."""

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from careerflow.schemas import RunMetrics


def _normalize_key(url: str, company: str, role: str) -> str:
    """Create a stable deduplication key from normalized URL, company, and role."""
    clean_url = url.strip().rstrip("/").lower()
    raw = f"{clean_url}|{company.strip().lower()}|{role.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class CareerFlowDB:
    """Lightweight SQLite repository for CareerFlow state and telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS seen_jobs (
                    job_hash TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    company TEXT NOT NULL,
                    role TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS applications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    company TEXT NOT NULL,
                    role TEXT NOT NULL,
                    url TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    decision TEXT NOT NULL,
                    resume_pdf_path TEXT,
                    grounding_passed INTEGER NOT NULL DEFAULT 1,
                    notion_page_url TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_metrics (
                    run_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    company TEXT NOT NULL,
                    role TEXT NOT NULL,
                    url TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    decision TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Migrate older run_metrics tables if 'draft_status' column exists instead of 'status'
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(run_metrics)").fetchall()}
            if "draft_status" in cols and "status" not in cols:
                conn.execute("ALTER TABLE run_metrics RENAME COLUMN draft_status TO status")

    def is_job_seen(self, url: str, company: str = "", role: str = "") -> bool:
        """Return True if a job with this URL or (company, role) has already been processed."""
        clean_url = url.strip().rstrip("/").lower()
        clean_company = company.strip().lower()
        clean_role = role.strip().lower()
        with self._connect() as conn:
            if clean_company and clean_role:
                row = conn.execute(
                    """
                    SELECT 1 FROM seen_jobs
                    WHERE LOWER(RTRIM(url, '/')) = ?
                       OR (LOWER(TRIM(company)) = ? AND LOWER(TRIM(role)) = ?)
                    LIMIT 1
                    """,
                    (clean_url, clean_company, clean_role),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM seen_jobs WHERE LOWER(RTRIM(url, '/')) = ? LIMIT 1",
                    (clean_url,),
                ).fetchone()
            return row is not None

    def mark_job_seen(self, url: str, company: str, role: str) -> None:
        """Record a job as seen so future batch runs skip duplicates."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO seen_jobs (job_hash, url, company, role, first_seen_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (_normalize_key(url, company, role), url.strip(), company.strip(), role.strip(), now),
            )

    def clear_seen_jobs(self) -> int:
        """Clear all seen_jobs entries and return the number of rows removed."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM seen_jobs")
            return int(cursor.rowcount or 0)

    def save_application(
        self,
        *,
        run_id: str,
        company: str,
        role: str,
        url: str,
        score: int,
        decision: str,
        resume_pdf_path: str | None,
        grounding_passed: bool,
        notion_page_url: str | None,
        status: str,
    ) -> int:
        """Persist a matched job application and its tailored ATS resume metadata."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO applications (
                    run_id, company, role, url, score, decision,
                    resume_pdf_path, grounding_passed, notion_page_url, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    company,
                    role,
                    url,
                    score,
                    decision,
                    resume_pdf_path,
                    int(grounding_passed),
                    notion_page_url,
                    status,
                    now,
                ),
            )
            return int(cursor.lastrowid or 0)

    def update_application_notion(
        self, app_row_id: int, notion_page_url: str, status: str = "SYNCED_TO_NOTION"
    ) -> None:
        """Update an application record after syncing to Notion."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE applications SET notion_page_url = ?, status = ? WHERE id = ?",
                (notion_page_url, status, app_row_id),
            )

    def list_applications(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent matched applications ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM applications ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_run_metric(self, metric: RunMetrics) -> None:
        """Store telemetry for a completed pipeline run."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO run_metrics (
                    run_id, query, company, role, url, score, decision,
                    status, latency_ms, estimated_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metric.run_id,
                    metric.query,
                    metric.company,
                    metric.role,
                    metric.url,
                    metric.score,
                    metric.decision,
                    metric.status,
                    metric.latency_ms,
                    metric.estimated_cost_usd,
                    metric.created_at,
                ),
            )

    def list_run_metrics(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent run metrics."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM run_metrics ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_metrics_summary(self) -> dict[str, Any]:
        """Return aggregate run statistics."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN decision = 'APPROVED' THEN 1 ELSE 0 END) AS approved_runs,
                    AVG(score) AS avg_score,
                    AVG(latency_ms) AS avg_latency_ms,
                    SUM(estimated_cost_usd) AS total_cost_usd
                FROM run_metrics
                """
            ).fetchone()
            return dict(row) if row else {}
