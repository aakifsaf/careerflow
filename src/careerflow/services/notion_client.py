"""Notion Database REST client with pagination, dynamic schema mapping, and cross-DB dedup."""

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from careerflow.schemas import FitAnalysis, JobPosting, NotionSyncResult, TailoredResume

logger = logging.getLogger(__name__)

NOTION_PAGES_URL = "https://api.notion.com/v1/pages"
NOTION_DB_URL = "https://api.notion.com/v1/databases/{database_id}"
NOTION_DB_QUERY_URL = "https://api.notion.com/v1/databases/{database_id}/query"
NOTION_VERSION = "2022-06-28"


def _paragraph_block(text: str) -> dict[str, Any]:
    return {
        "object": "block",
        "type": "paragraph",
        "paragraph": {
            "rich_text": [{"type": "text", "text": {"content": text[:1900]}}],
        },
    }


def _heading_block(text: str) -> dict[str, Any]:
    return {
        "object": "block",
        "type": "heading_2",
        "heading_2": {
            "rich_text": [{"type": "text", "text": {"content": text[:200]}}],
        },
    }


def _extract_plain_text(prop: dict[str, Any] | None) -> str:
    if not prop:
        return ""
    ptype = prop.get("type")
    if ptype in {"title", "rich_text"}:
        return "".join(chunk.get("plain_text", "") for chunk in prop.get(ptype, []))
    if ptype == "url":
        return str(prop.get("url") or "")
    return ""


class NotionJobTrackerClient:
    """Client for querying existing Notion entries and syncing new matched jobs."""

    def __init__(self, api_key: str, database_id: str, timeout_s: float = 15.0) -> None:
        self.api_key = api_key
        self.database_id = database_id
        self.timeout_s = timeout_s
        self._db_properties: dict[str, str] | None = None

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Notion-Version": NOTION_VERSION,
            "Content-Type": "application/json",
        }

    def _get_database_properties(self, client: httpx.Client) -> dict[str, str] | None:
        """Inspect target Notion database property names and types (cached per client)."""
        if self._db_properties is not None:
            return self._db_properties
        try:
            resp = client.get(
                NOTION_DB_URL.format(database_id=self.database_id),
                headers=self._headers(),
            )
            resp.raise_for_status()
            props = resp.json().get("properties", {})
            if isinstance(props, dict) and props:
                self._db_properties = {
                    name: str(meta.get("type", "")) for name, meta in props.items() if isinstance(meta, dict)
                }
                return self._db_properties
        except Exception as exc:
            logger.debug("Could not inspect Notion schema (falling back to defaults): %s", exc)
        return None

    def fetch_existing_jobs(
        self,
        database_ids: list[str] | None = None,
        max_pages: int = 10,
    ) -> list[tuple[str, str, str]]:
        """Query Notion databases with cursor pagination and return (url, company, role) tuples."""
        targets = [db_id for db_id in (database_ids or [self.database_id]) if db_id]
        existing: list[tuple[str, str, str]] = []

        with httpx.Client(timeout=self.timeout_s) as client:
            for db_id in targets:
                next_cursor: str | None = None
                for _ in range(max_pages):
                    try:
                        body: dict[str, Any] = {"page_size": 100}
                        if next_cursor:
                            body["start_cursor"] = next_cursor
                        resp = client.post(
                            NOTION_DB_QUERY_URL.format(database_id=db_id),
                            headers=self._headers(),
                            json=body,
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        for page in data.get("results", []):
                            props = page.get("properties", {})
                            role = _extract_plain_text(props.get("Role Title") or props.get("Name"))
                            company = _extract_plain_text(props.get("Company"))
                            url = _extract_plain_text(props.get("Apply URL") or props.get("URL"))
                            if url or (company and role):
                                existing.append((url.strip(), company.strip(), role.strip()))
                        if not data.get("has_more") or not data.get("next_cursor"):
                            break
                        next_cursor = str(data["next_cursor"])
                    except Exception as exc:
                        logger.warning("Failed to query Notion database %s for dedup: %s", db_id, exc)
                        break
        return existing

    def _build_properties(
        self,
        job: JobPosting,
        fit: FitAnalysis,
        db_schema: dict[str, str] | None,
    ) -> dict[str, Any]:
        """Build Notion properties payload adapted to the target database schema when known."""
        today_iso = datetime.now(UTC).date().isoformat()
        title_value = f"{job.role} @ {job.company}"[:180]

        candidate_props: dict[str, Any] = {
            "Name": {"title": [{"text": {"content": title_value}}]},
            "Company": {"rich_text": [{"text": {"content": job.company[:180]}}]},
            "Location": {"rich_text": [{"text": {"content": job.location[:120]}}]},
            "Role Type": {"select": {"name": job.role_type[:50]}},
            "Experience": {"rich_text": [{"text": {"content": job.experience_required[:80]}}]},
            "Match Score": {"number": fit.score},
            "Match Reason": {"rich_text": [{"text": {"content": f"{fit.score}% match — {fit.rationale}"[:1900]}}]},
            "Status": {"select": {"name": "Ready to Apply" if fit.decision == "APPROVED" else "Rejected"}},
            "ATS": {"select": {"name": job.source_ats[:50]}},
            "URL": {"url": job.url},
            "Added Date": {"date": {"start": today_iso}},
            "Matched Skills": {"multi_select": [{"name": s[:80]} for s in fit.matched_skills[:10]]},
        }
        if job.posted_date:
            candidate_props["Posted Date"] = {"date": {"start": job.posted_date}}

        if not db_schema:
            return candidate_props

        # Adapt title & URL aliases if user's database uses Role Title / Apply URL
        adapted: dict[str, Any] = {}
        title_col = next((col for col, ptype in db_schema.items() if ptype == "title"), "Name")
        adapted[title_col] = {
            "title": [{"text": {"content": job.role[:180] if title_col == "Role Title" else title_value}}]
        }
        url_col = "Apply URL" if "Apply URL" in db_schema else ("URL" if "URL" in db_schema else None)
        if url_col:
            adapted[url_col] = {"url": job.url}

        for key, val in candidate_props.items():
            if key in {"Name", "URL"}:
                continue
            if key in db_schema:
                adapted[key] = val
        return adapted

    def create_job_entry(
        self,
        *,
        job: JobPosting,
        fit: FitAnalysis,
        tailored_resume: TailoredResume | None = None,
    ) -> NotionSyncResult:
        """Create a Notion database page with decomposed rubric score, metadata, and tailored resume."""
        children: list[dict[str, Any]] = [
            _heading_block("Rubric Fit Analysis"),
            _paragraph_block(
                f"Total: {fit.score}% ({fit.decision}) | "
                f"Eligibility: {fit.eligibility_score}/30 | "
                f"Tech Stack: {fit.tech_stack_score}/40 | "
                f"Role: {fit.role_alignment_score}/15 | "
                f"Location: {fit.location_score}/15"
            ),
            _paragraph_block(f"Rationale: {fit.rationale}"),
            _paragraph_block(f"Matched Skills: {', '.join(fit.matched_skills) or 'None'}"),
            _paragraph_block(f"Missing Skills: {', '.join(fit.missing_skills) or 'None'}"),
        ]
        for ev in fit.evidence[:5]:
            children.append(_paragraph_block(f"- {ev}"))

        if tailored_resume is not None:
            children.append(_heading_block("Tailored ATS Resume"))
            children.append(
                _paragraph_block(
                    f"Grounding Check: {'PASSED' if tailored_resume.grounding_passed else 'WARNINGS'}"
                )
            )
            children.append(_paragraph_block(f"Summary: {tailored_resume.summary}"))
            children.append(_paragraph_block(f"Core Skills: {', '.join(tailored_resume.core_skills)}"))
            for exp in tailored_resume.experience:
                bullets = "\n".join(f"• {b}" for b in exp.bullets)
                children.append(_paragraph_block(f"{exp.role} — {exp.company} ({exp.duration})\n{bullets}"))

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                db_schema = self._get_database_properties(client)
                properties = self._build_properties(job, fit, db_schema)
                payload: dict[str, Any] = {
                    "parent": {"database_id": self.database_id},
                    "properties": properties,
                    "children": children[:95],
                }
                resp = client.post(NOTION_PAGES_URL, headers=self._headers(), json=payload)
                resp.raise_for_status()
                data = resp.json()
            return NotionSyncResult(
                synced=True,
                page_id=str(data.get("id", "")),
                page_url=data.get("url"),
                message="Synced to Notion database.",
            )
        except Exception as exc:
            logger.warning("Notion sync failed: %s", exc)
            return NotionSyncResult(
                synced=False,
                message=f"Notion sync failed: {exc}",
            )
