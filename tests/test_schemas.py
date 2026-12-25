"""Tests for Pydantic v2 contracts and decomposed rubric gating."""

import pytest

from careerflow.schemas import FitAnalysis, JobPosting


def test_job_posting_validates_http_url() -> None:
    job = JobPosting(
        company="Acme AI",
        role="GenAI Engineer",
        url="https://boards.greenhouse.io/acme/jobs/123",
        location="Bengaluru",
        description="Build production RAG systems with Python and Pydantic.",
        source_ats="Greenhouse",
    )
    assert job.company == "Acme AI"

    with pytest.raises(ValueError, match="http"):
        JobPosting(
            company="Acme AI",
            role="GenAI Engineer",
            url="ftp://invalid.url/job",
            description="Build production RAG systems with Python and Pydantic.",
        )

    for bad_name in ("Not Found", "Placeholder Company", "Not Specified"):
        with pytest.raises(ValueError, match="Placeholder"):
            JobPosting(
                company=bad_name,
                role="Software Engineer",
                url="https://boards.greenhouse.io/acme/jobs/123",
                description="Build production RAG systems with Python and Pydantic.",
            )


def test_fit_analysis_decomposed_rubric_and_hard_reject() -> None:
    fit = FitAnalysis(
        eligibility_score=30,
        tech_stack_score=25,
        role_alignment_score=10,
        location_score=10,
        hard_rejected=False,
        score=0,  # Intentionally stale; enforce_threshold recomputes 30+25+10+10 = 75
        decision="REJECTED",
        matched_skills=["python"],
        missing_skills=["kubernetes"],
        evidence=["Built Python APIs"],
        rationale="Meets exact threshold.",
    )
    aligned = fit.enforce_threshold(75)
    assert aligned.score == 75
    assert aligned.decision == "APPROVED"

    below = fit.model_copy(update={"location_score": 9}).enforce_threshold(75)
    assert below.score == 74
    assert below.decision == "REJECTED"

    hard_rejected = fit.model_copy(
        update={"hard_rejected": True, "hard_reject_reason": "Requires 3+ years experience"}
    ).enforce_threshold(75)
    assert hard_rejected.score == 0
    assert hard_rejected.decision == "REJECTED"
