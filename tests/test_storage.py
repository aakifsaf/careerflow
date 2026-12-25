"""Tests for SQLite deduplication, applications, and run metrics."""

from datetime import UTC, datetime
from pathlib import Path

from careerflow.schemas import RunMetrics
from careerflow.storage.db import CareerFlowDB


def test_job_deduplication_by_url_and_company_role(tmp_path: Path) -> None:
    db = CareerFlowDB(tmp_path / "test.db")
    url = "https://boards.greenhouse.io/acme/jobs/42/"
    assert db.is_job_seen(url, "Acme", "GenAI Engineer") is False

    db.mark_job_seen(url, "Acme", "GenAI Engineer")
    assert db.is_job_seen("https://boards.greenhouse.io/acme/jobs/42") is True
    assert db.is_job_seen("https://other.url/1", "acme", "genai engineer") is True


def test_run_metrics_summary(tmp_path: Path) -> None:
    db = CareerFlowDB(tmp_path / "test.db")
    db.record_run_metric(
        RunMetrics(
            run_id="run1",
            query="GenAI Engineer",
            company="Acme",
            role="GenAI Engineer",
            url="https://boards.greenhouse.io/acme/jobs/42",
            score=88,
            decision="APPROVED",
            status="SYNCED_TO_NOTION",
            latency_ms=1250,
            estimated_cost_usd=0.0012,
            created_at=datetime.now(UTC).isoformat(),
        )
    )
    summary = db.get_metrics_summary()
    assert summary["total_runs"] == 1
    assert summary["approved_runs"] == 1
    assert summary["avg_score"] == 88.0
