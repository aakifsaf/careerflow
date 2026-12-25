"""Centralized configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="CAREERFLOW_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    notion_api_key: str | None = Field(default=None, validation_alias="NOTION_API_KEY")
    notion_database_id: str | None = Field(default=None, validation_alias="NOTION_DATABASE_ID")
    notion_secondary_database_id: str | None = Field(
        default=None, validation_alias="NOTION_SECONDARY_DATABASE_ID"
    )
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    match_threshold: int = Field(default=75, ge=0, le=100)
    experience_level: str = "Fresher / 0-1 year (2026-2027 grad)"
    preferred_locations: str = "Chennai, Coimbatore, Bengaluru, Remote (India)"
    search_recency: str = "w"  # 'd' (24h), 'w' (7d), 'm' (30d), or '' (any)
    include_indian_fresher_portals: bool = True
    include_top_job_sites: bool = True
    include_it_career_portals: bool = True
    custom_search_domains: tuple[str, ...] = ()
    max_jobs_per_run: int = Field(default=5, ge=1, le=20)
    request_timeout_s: float = Field(default=15.0, ge=1.0, le=60.0)

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    resumes_dir: Path = PROJECT_ROOT / "data" / "resumes"
    db_path: Path = PROJECT_ROOT / "data" / "careerflow.db"
    resume_path: Path = PROJECT_ROOT / "resume.pdf"

    ats_domains: tuple[str, ...] = (
        "greenhouse.io",
        "boards.greenhouse.io",
        "job-boards.greenhouse.io",
        "lever.co",
        "jobs.lever.co",
        "ashbyhq.com",
        "jobs.ashbyhq.com",
        "workable.com",
        "apply.workable.com",
        "smartrecruiters.com",
        "myworkdayjobs.com",
        "icims.com",
    )
    job_board_domains: tuple[str, ...] = (
        "jobcode.in",
        "freshersrecruitment.co.in",
        "naukri.com",
        "instahyre.com",
        "wellfound.com",
        "internshala.com",
        "unstop.com",
        "cutshort.io",
        "foundit.in",
    )
    it_career_domains: tuple[str, ...] = (
        "careers.tcs.com",
        "careers.infosys.com",
        "careers.wipro.com",
        "hcltech.com",
        "techmahindra.com",
        "ltimindtree.com",
        "careers.cognizant.com",
        "accenture.com",
        "capgemini.com",
        "ibm.com",
        "careers.zohocorp.com",
        "freshworks.com",
        "persistent.com",
        "mphasis.com",
        "coforge.com",
        "kpit.com",
        "tataelxsi.com",
    )

    @property
    def allowed_ats_domains(self) -> tuple[str, ...]:
        """Return all allowlisted domains across ATS, job boards, IT portals, and user custom domains."""
        return (
            *self.ats_domains,
            *self.job_board_domains,
            *self.it_career_domains,
            *self.custom_search_domains,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
