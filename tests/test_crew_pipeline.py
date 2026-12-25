"""End-to-end mocked tests for run_job_pipeline() across REJECTED and APPROVED paths."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from careerflow.agents.crew_factory import run_job_pipeline
from careerflow.config import Settings
from careerflow.schemas import (
    CandidateProfile,
    FitAnalysis,
    JobPosting,
    NotionSyncResult,
    ResumeExperience,
    TailoredResumeContent,
)
from careerflow.storage.db import CareerFlowDB


def _make_settings(tmp_path: Path) -> Settings:
    resume = tmp_path / "resume.pdf"
    resume.write_bytes(b"%PDF-1.4 mock")
    return Settings(
        google_api_key="test_key",
        notion_api_key="secret_test",
        notion_database_id="db_test",
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        resumes_dir=tmp_path / "data" / "resumes",
        db_path=tmp_path / "data" / "careerflow.db",
        resume_path=resume,
    )


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        name="Aakif S",
        email="aakif@example.org",
        skills=["python", "django", "postgresql"],
        years_experience=1.0,
        highlights=["Built Django REST APIs at Unityr Tech Labs"],
        raw_text="Aakif S\nSkills: Python, Django, PostgreSQL\nUnityr Tech Labs - Backend Intern",
    )


def test_run_job_pipeline_rejected_skips_tailor_and_notion(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    db = CareerFlowDB(cfg.db_path)

    job = JobPosting(
        company="Palantir",
        role="Senior Infra Engineer",
        url="https://jobs.lever.co/palantir/1",
        location="Seattle",
        description="Requires 5+ years Go and Kubernetes.",
        source_ats="Lever",
    )
    fit = FitAnalysis(
        eligibility_score=10,
        tech_stack_score=10,
        role_alignment_score=5,
        location_score=0,
        hard_rejected=True,
        hard_reject_reason="Requires 5+ years experience",
        score=25,
        decision="REJECTED",
        matched_skills=["python"],
        missing_skills=["go", "kubernetes"],
        evidence=["Graduating 2027"],
        rationale="Experience gap.",
    )

    with (
        patch("careerflow.agents.crew_factory.load_candidate_profile", return_value=_sample_profile()),
        patch("careerflow.agents.crew_factory.JobSearchTool._run", return_value='[{"title":"SWE","href":"https://jobs.lever.co/palantir/1","body":"Go"}]'),
        patch("careerflow.agents.crew_factory._run_scout_and_profiler", return_value=(job, fit.enforce_threshold(75), 1200)),
    ):
        res = run_job_pipeline(query="Software Engineer", db=db, settings=cfg, preloaded_seen_urls=set())

    assert res.fit.score == 0
    assert res.fit.decision == "REJECTED"
    assert res.status == "SKIPPED_LOW_MATCH"
    assert res.tailored_resume is None
    assert res.notion_sync is None
    assert db.is_job_seen("https://jobs.lever.co/palantir/1") is True


def test_run_job_pipeline_approved_builds_pdf_and_syncs_notion(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    db = CareerFlowDB(cfg.db_path)

    job = JobPosting(
        company="Zoho",
        role="Python Developer",
        url="https://boards.greenhouse.io/zoho/jobs/99",
        location="Chennai",
        description="Build Django REST APIs and PostgreSQL services.",
        source_ats="Greenhouse",
    )
    fit = FitAnalysis(
        eligibility_score=30,
        tech_stack_score=35,
        role_alignment_score=15,
        location_score=15,
        hard_rejected=False,
        score=95,
        decision="APPROVED",
        matched_skills=["python", "django", "postgresql"],
        missing_skills=[],
        evidence=["Built Django REST APIs at Unityr Tech Labs"],
        rationale="Strong fresher backend match.",
    )
    tailored_content = TailoredResumeContent(
        summary="Backend Python & Django developer with PostgreSQL expertise.",
        core_skills=["Python", "Django", "PostgreSQL"],
        experience=[
            ResumeExperience(
                company="Unityr Tech Labs",
                role="Backend Intern",
                duration="2025",
                bullets=["Engineered Django REST APIs backed by PostgreSQL."],
            )
        ],
    )

    mock_crew_out = MagicMock()
    mock_crew_out.token_usage.total_tokens = 800

    with (
        patch("careerflow.agents.crew_factory.load_candidate_profile", return_value=_sample_profile()),
        patch("careerflow.agents.crew_factory.JobSearchTool._run", return_value='[{"title":"Python Developer","href":"https://boards.greenhouse.io/zoho/jobs/99","body":"Django"}]'),
        patch("careerflow.agents.crew_factory._run_scout_and_profiler", return_value=(job, fit, 1500)),
        patch("careerflow.agents.crew_factory.Crew.kickoff", return_value=mock_crew_out),
        patch("careerflow.agents.crew_factory._extract_pydantic", return_value=tailored_content),
        patch(
            "careerflow.agents.crew_factory.NotionJobTrackerClient.create_job_entry",
            return_value=NotionSyncResult(synced=True, page_id="p_1", page_url="https://notion.so/p_1", message="ok"),
        ),
    ):
        res = run_job_pipeline(query="Python Developer", db=db, settings=cfg, preloaded_seen_urls=set())

    assert res.fit.score == 95
    assert res.status == "SYNCED_TO_NOTION"
    assert res.tailored_resume is not None
    assert res.tailored_resume.grounding_passed is True
    assert res.tailored_resume.pdf_path is not None
    assert Path(res.tailored_resume.pdf_path).exists()
    assert len(db.list_applications()) == 1
