"""Strict Pydantic v2 data contracts for CareerFlow agents and tools."""

from typing import Literal

from pydantic import BaseModel, EmailStr, Field, field_validator

PLACEHOLDER_TEXT_VALUES = frozenset(
    {"not found", "not specified", "placeholder", "placeholder company", "unknown", "n/a", "none", "null"}
)


class CandidateProfile(BaseModel):
    """Structured representation of the candidate's resume."""

    name: str = Field(min_length=1, description="Candidate full name extracted from resume.")
    email: EmailStr | None = Field(default=None, description="Candidate email if present.")
    skills: list[str] = Field(default_factory=list, description="Technical and domain skills.")
    years_experience: float | None = Field(default=None, ge=0.0, le=60.0)
    highlights: list[str] = Field(
        default_factory=list,
        description="Top quantified achievements or project highlights.",
    )
    raw_text: str = Field(min_length=1, description="Full extracted text of the resume.")


class JobPosting(BaseModel):
    """Structured job posting extracted from an ATS page or search result."""

    company: str = Field(min_length=1)
    role: str = Field(min_length=1)
    url: str = Field(min_length=8)
    location: str = Field(default="Remote / Unspecified")
    role_type: str = Field(default="Full-Time")
    experience_required: str = Field(default="0-1 years")
    posted_date: str | None = Field(default=None, description="YYYY-MM-DD if known.")
    description: str = Field(min_length=10, description="Sanitized job description summary.")
    source_ats: str = Field(default="unknown", description="ATS or portal name (e.g. Greenhouse, jobcode.in).")

    @field_validator("company", "role")
    @classmethod
    def _reject_placeholder_names(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned.lower() in PLACEHOLDER_TEXT_VALUES:
            raise ValueError(f"Placeholder value is not allowed: {cleaned}")
        return cleaned

    @field_validator("url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("Job URL must start with http:// or https://")
        if "example.com" in cleaned.lower() or "example.org" in cleaned.lower():
            raise ValueError(f"Placeholder URL is not allowed: {cleaned}")
        return cleaned


class FitAnalysis(BaseModel):
    """Decomposed, rubric-based fit evaluation between CandidateProfile and JobPosting."""

    eligibility_score: int = Field(ge=0, le=30, description="0-30: fresher/0-1 yr eligibility fit.")
    tech_stack_score: int = Field(ge=0, le=40, description="0-40: core tech stack overlap.")
    role_alignment_score: int = Field(ge=0, le=15, description="0-15: target role alignment.")
    location_score: int = Field(ge=0, le=15, description="0-15: preferred location match.")
    hard_rejected: bool = Field(
        default=False,
        description="True if role requires 2+ yrs exp, senior/lead, non-SWE, or unrelated stack.",
    )
    hard_reject_reason: str | None = Field(default=None)
    score: int = Field(ge=0, le=100, description="Total score (computed deterministically from rubric).")
    decision: Literal["APPROVED", "REJECTED"]
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(
        default_factory=list,
        description="Specific resume facts supporting the match score.",
    )
    rationale: str = Field(min_length=5, description="Concise explanation of the decision.")

    def enforce_threshold(self, threshold: int = 75) -> "FitAnalysis":
        """Deterministically compute total score from rubric sub-scores and align decision."""
        computed_score = (
            0
            if self.hard_rejected
            else min(
                100,
                self.eligibility_score
                + self.tech_stack_score
                + self.role_alignment_score
                + self.location_score,
            )
        )
        expected: Literal["APPROVED", "REJECTED"] = "APPROVED" if computed_score >= threshold else "REJECTED"
        return self.model_copy(update={"score": computed_score, "decision": expected})


class ResumeExperience(BaseModel):
    """Single work or project experience entry in a tailored ATS resume."""

    company: str = Field(min_length=1)
    role: str = Field(min_length=1)
    duration: str = Field(default="")
    bullets: list[str] = Field(default_factory=list)


class TailoredResumeContent(BaseModel):
    """LLM-generated tailored ATS-friendly resume sections grounded in the base resume."""

    summary: str = Field(min_length=20)
    core_skills: list[str] = Field(default_factory=list)
    experience: list[ResumeExperience] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


class TailoredResume(TailoredResumeContent):
    """Complete tailored ATS resume with deterministic metadata and grounding check results."""

    candidate_name: str
    email: EmailStr | None = None
    target_role: str
    target_company: str
    pdf_path: str | None = None
    grounding_passed: bool = True
    ungrounded_claims: list[str] = Field(default_factory=list)


class NotionSyncResult(BaseModel):
    """Result of syncing a matched job and tailored resume to a Notion database."""

    synced: bool
    page_id: str | None = None
    page_url: str | None = None
    message: str


class RunMetrics(BaseModel):
    """Telemetry record for a single job evaluation/application run."""

    run_id: str
    query: str
    company: str
    role: str
    url: str
    score: int = Field(ge=0, le=100)
    decision: Literal["APPROVED", "REJECTED"]
    status: str
    latency_ms: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0, default=0.0)
    created_at: str
