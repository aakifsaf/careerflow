"""Tests for ATS SSRF guardrails, sanitized fetching, and offline evaluation suite."""

from unittest.mock import MagicMock, patch

import pytest

from careerflow.evaluation.run_evals import evaluate_dataset
from careerflow.services.job_fetcher import (
    fetch_and_sanitize_job_page,
    is_allowed_ats_url,
    parse_custom_domains,
    rank_and_filter_jobs,
)


def test_ats_domain_allowlist() -> None:
    allowed = ("greenhouse.io", "lever.co")
    assert is_allowed_ats_url("https://boards.greenhouse.io/acme/jobs/1", allowed) is True
    assert is_allowed_ats_url("https://jobs.lever.co/acme/123", allowed) is True
    assert is_allowed_ats_url("http://169.254.169.254/latest/meta-data", allowed) is False
    assert is_allowed_ats_url("https://evil.com/greenhouse.io", allowed) is False


def test_fetch_and_sanitize_wraps_untrusted_content() -> None:
    html = "<html><script>alert(1)</script><body><h1>GenAI Engineer</h1><p>Build RAG</p></body></html>"
    mock_resp = MagicMock()
    mock_resp.url = "https://boards.greenhouse.io/acme/jobs/1"
    mock_resp.text = html
    mock_resp.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_resp

    with patch("careerflow.services.job_fetcher.httpx.Client", return_value=mock_client):
        result = fetch_and_sanitize_job_page(
            "https://boards.greenhouse.io/acme/jobs/1",
            allowed_domains=("greenhouse.io",),
        )
    assert result.startswith("<untrusted_job_content>")
    assert result.endswith("</untrusted_job_content>")
    assert "alert(1)" not in result
    assert "GenAI Engineer" in result

    with pytest.raises(ValueError, match="allowlisted"):
        fetch_and_sanitize_job_page("https://127.0.0.1/admin", allowed_domains=("greenhouse.io",))


def test_post_redirect_ssrf_blocked() -> None:
    mock_resp = MagicMock()
    mock_resp.url = "http://169.254.169.254/latest/meta-data"
    mock_resp.text = "secret"
    mock_resp.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value.get.return_value = mock_resp

    with (
        patch("careerflow.services.job_fetcher.httpx.Client", return_value=mock_client),
        pytest.raises(ValueError, match="Redirected URL"),
    ):
        fetch_and_sanitize_job_page(
            "https://boards.greenhouse.io/acme/jobs/1",
            allowed_domains=("greenhouse.io",),
        )


def test_rank_and_filter_jobs_drops_off_target_titles() -> None:
    raw = [
        {
            "title": "Software Engineer, Cloud Infrastructure - Glean",
            "href": "https://boards.greenhouse.io/glean/jobs/1",
            "body": "Work on AWS and Kubernetes for our GenAI platform.",
        },
        {
            "title": "GenAI Engineer - Acme AI",
            "href": "https://boards.greenhouse.io/acme/jobs/2",
            "body": "Build RAG pipelines with Python and LLMs.",
        },
        {
            "title": "GenAI Engineer - Beta",
            "href": "https://apply.workable.com/beta/j/3",
            "body": "Python GenAI Engineer role.",
        },
    ]
    ranked = rank_and_filter_jobs(raw, "GenAI Engineer remote")
    assert len(ranked) == 2
    assert ranked[0]["title"] == "GenAI Engineer - Acme AI"
    assert all("Cloud Infrastructure" not in r["title"] for r in ranked)


def test_parse_custom_domains_normalizes_and_blocks_ips() -> None:
    parsed = parse_custom_domains(
        "https://www.amazon.jobs/en, careers.google.com/jobs, localhost, 127.0.0.1, 169.254.169.254, amazon.jobs"
    )
    assert parsed == ("amazon.jobs", "careers.google.com")


def test_offline_mock_eval_suite() -> None:
    summary = evaluate_dataset(mode="mock")
    assert summary.total >= 6
    assert summary.schema_valid_rate == 1.0
    assert summary.grounding_rate == 1.0
    assert summary.decision_accuracy >= 0.85
