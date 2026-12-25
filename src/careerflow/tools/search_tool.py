"""ATS job search and page-fetching tools with deduplication."""

import json
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from careerflow.config import get_settings
from careerflow.services.job_fetcher import fetch_and_sanitize_job_page, search_ats_jobs
from careerflow.storage.db import CareerFlowDB


class ATSSearchInput(BaseModel):
    """Input schema for JobSearchTool."""

    query: str = Field(min_length=2, description="Target job role or keywords, e.g. 'GenAI Engineer'.")


class JobPageFetchInput(BaseModel):
    """Input schema for JobPageFetchTool."""

    url: str = Field(min_length=8, description="Direct ATS job posting URL.")


class JobSearchTool(BaseTool):
    """Search ATS, job boards, IT portals, and custom domains while filtering seen URLs."""

    name: str = "JobSearchTool"
    description: str = "Search configured job portals and filter out previously processed URLs."
    args_schema: type[BaseModel] = ATSSearchInput
    db: Any = None
    include_fresher_portals: bool = True
    timelimit: str | None = "w"
    domains: tuple[str, ...] | None = None
    seen_urls: set[str] = Field(default_factory=set)

    def _run(self, query: str) -> str:
        results = search_ats_jobs(
            query,
            max_results=20,
            include_fresher_portals=self.include_fresher_portals,
            timelimit=self.timelimit,
            domains=self.domains,
        )
        filtered = []
        for r in results:
            norm_url = r["href"].strip().rstrip("/").lower()
            if norm_url in self.seen_urls:
                continue
            if isinstance(self.db, CareerFlowDB) and self.db.is_job_seen(r["href"]):
                continue
            filtered.append(r)

        if not filtered:
            return "No relevant unseen ATS job postings found for this query."
        return json.dumps(filtered[:8], indent=2)


class JobPageFetchTool(BaseTool):
    """Fetch and sanitize a job posting page."""

    name: str = "JobPageFetchTool"
    description: str = "Fetch sanitized text from an allowlisted job posting URL."
    args_schema: type[BaseModel] = JobPageFetchInput
    allowed_domains: tuple[str, ...] | None = None

    def _run(self, url: str) -> str:
        settings = get_settings()
        domains = self.allowed_domains or settings.allowed_ats_domains
        try:
            return fetch_and_sanitize_job_page(
                url=url,
                allowed_domains=domains,
                timeout_s=settings.request_timeout_s,
            )
        except Exception as exc:
            return f"Failed to fetch job page: {exc}"
