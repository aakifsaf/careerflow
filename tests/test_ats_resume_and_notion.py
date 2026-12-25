"""Tests for tailored ATS resume grounding, PDF rendering, Notion sync, and applications DB."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from pypdf import PdfReader

from careerflow.schemas import (
    FitAnalysis,
    JobPosting,
    ResumeExperience,
    TailoredResume,
    TailoredResumeContent,
)
from careerflow.services.ats_resume_builder import (
    render_ats_resume_pdf,
    verify_tailored_resume_grounding,
)
from careerflow.services.notion_client import NotionJobTrackerClient
from careerflow.storage.db import CareerFlowDB


def test_grounding_guardrail_catches_hallucinations() -> None:
    base_resume = "Aakif S. Skills: Python, Django, PostgreSQL, Docker. Experience at Unityr Tech Labs."
    valid = TailoredResumeContent(
        summary="Backend engineer specializing in Python, Django, and PostgreSQL.",
        core_skills=["Python", "Django", "PostgreSQL"],
        experience=[
            ResumeExperience(
                company="Unityr Tech Labs",
                role="Backend Intern",
                duration="2025",
                bullets=["Built Django REST APIs."],
            )
        ],
    )
    ok, claims = verify_tailored_resume_grounding(valid, base_resume)
    assert ok is True
    assert claims == []

    hallucinated = TailoredResumeContent(
        summary="Staff engineer with 10 years of Rust and Kubernetes experience.",
        core_skills=["Python", "Rust"],
        experience=[
            ResumeExperience(
                company="OpenAI Fake Corp",
                role="Staff Engineer",
                duration="2024",
                bullets=["Built Rust kernels."],
            )
        ],
    )
    ok2, claims2 = verify_tailored_resume_grounding(hallucinated, base_resume)
    assert ok2 is False
    assert any("OpenAI Fake Corp" in c for c in claims2)
    assert any("Rust" in c for c in claims2)


def test_render_ats_resume_pdf_produces_parseable_pdf(tmp_path: Path) -> None:
    tailored = TailoredResume(
        candidate_name="Aakif S",
        email="aakifsulthan@gmail.com",
        target_role="Python/Django Developer",
        target_company="Acme Corp",
        summary="Backend engineer experienced in Python, Django REST Framework, and PostgreSQL.",
        core_skills=["Python", "Django", "PostgreSQL", "Docker"],
        experience=[
            ResumeExperience(
                company="Unityr Tech Labs",
                role="Backend Developer",
                duration="2025",
                bullets=["Engineered REST APIs with OAuth 2.0 and JWT."],
            )
        ],
        projects=["Project Nostromo - Linux/Docker automation"],
        education=["B.E. Computer Science (2023-2027)"],
        certifications=["Python Full Stack Developer - ICT Academy"],
    )
    out = tmp_path / "acme_python_ats.pdf"
    render_ats_resume_pdf(tailored, out)
    assert out.exists()

    extracted = "\n".join((p.extract_text() or "") for p in PdfReader(str(out)).pages)
    assert "Aakif S" in extracted
    assert "Unityr Tech Labs" in extracted
    assert "PostgreSQL" in extracted


def test_notion_client_creates_page_and_handles_errors() -> None:
    job = JobPosting(
        company="Acme Corp",
        role="Python/Django Developer",
        url="https://boards.greenhouse.io/acme/jobs/1",
        description="Build scalable Django APIs and PostgreSQL services.",
        source_ats="Greenhouse",
    )
    fit = FitAnalysis(
        eligibility_score=30,
        tech_stack_score=33,
        role_alignment_score=15,
        location_score=10,
        score=88,
        decision="APPROVED",
        matched_skills=["python", "django", "postgresql"],
        missing_skills=[],
        evidence=["Built Django REST APIs at Unityr Tech Labs"],
        rationale="Strong backend alignment.",
    )
    client = NotionJobTrackerClient(api_key="secret_test", database_id="db_123")

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"id": "page_abc", "url": "https://notion.so/page_abc"}
    mock_resp.raise_for_status.return_value = None
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.return_value = mock_resp

    with patch("careerflow.services.notion_client.httpx.Client", return_value=mock_http):
        res = client.create_job_entry(job=job, fit=fit, tailored_resume=None)
    assert res.synced is True
    assert res.page_id == "page_abc"
    assert res.page_url == "https://notion.so/page_abc"


def test_notion_cross_db_dedup_fetch() -> None:
    client = NotionJobTrackerClient(api_key="secret_test", database_id="db_primary")
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "results": [
            {
                "properties": {
                    "Role Title": {"type": "title", "title": [{"plain_text": "Software Engineer"}]},
                    "Company": {"type": "rich_text", "rich_text": [{"plain_text": "Zoho"}]},
                    "Apply URL": {"type": "url", "url": "https://careers.zoho.com/jobs/1"},
                }
            }
        ]
    }
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.return_value = mock_resp

    with patch("careerflow.services.notion_client.httpx.Client", return_value=mock_http):
        rows = client.fetch_existing_jobs(["db_primary", "db_internships"])
    assert len(rows) == 2
    assert rows[0] == ("https://careers.zoho.com/jobs/1", "Zoho", "Software Engineer")


def test_notion_pagination_and_dynamic_schema() -> None:
    client = NotionJobTrackerClient(api_key="secret_test", database_id="db_primary")
    page1 = MagicMock()
    page1.raise_for_status.return_value = None
    page1.json.return_value = {
        "results": [
            {
                "properties": {
                    "Role Title": {"type": "title", "title": [{"plain_text": "Backend Dev"}]},
                    "Company": {"type": "rich_text", "rich_text": [{"plain_text": "Freshworks"}]},
                    "Apply URL": {"type": "url", "url": "https://freshworks.com/jobs/1"},
                }
            }
        ],
        "has_more": True,
        "next_cursor": "cur_2",
    }
    page2 = MagicMock()
    page2.raise_for_status.return_value = None
    page2.json.return_value = {
        "results": [
            {
                "properties": {
                    "Role Title": {"type": "title", "title": [{"plain_text": "Frontend Dev"}]},
                    "Company": {"type": "rich_text", "rich_text": [{"plain_text": "Zoho"}]},
                    "Apply URL": {"type": "url", "url": "https://zoho.com/jobs/2"},
                }
            }
        ],
        "has_more": False,
    }
    mock_http = MagicMock()
    mock_http.__enter__.return_value.post.side_effect = [page1, page2]

    with patch("careerflow.services.notion_client.httpx.Client", return_value=mock_http):
        rows = client.fetch_existing_jobs(["db_primary"])
    assert len(rows) == 2
    assert rows[1][1] == "Zoho"


def test_db_applications_crud(tmp_path: Path) -> None:
    db = CareerFlowDB(tmp_path / "apps.db")
    row_id = db.save_application(
        run_id="r1",
        company="Acme",
        role="Python Developer",
        url="https://boards.greenhouse.io/acme/jobs/9",
        score=85,
        decision="APPROVED",
        resume_pdf_path="data/resumes/acme_python_ats.pdf",
        grounding_passed=True,
        notion_page_url=None,
        status="ATS_RESUME_READY",
    )
    db.update_application_notion(row_id, "https://notion.so/p1")
    apps = db.list_applications()
    assert len(apps) == 1
    assert apps[0]["status"] == "SYNCED_TO_NOTION"
    assert apps[0]["notion_page_url"] == "https://notion.so/p1"
