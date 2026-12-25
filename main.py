"""CLI entrypoint for running the CareerFlow job discovery and ATS resume pipeline."""

import argparse

from careerflow.agents.crew_factory import (
    NoJobsFoundError,
    collect_notion_seen_urls,
    run_job_pipeline,
)
from careerflow.config import get_settings
from careerflow.services.job_fetcher import parse_custom_domains
from careerflow.storage.db import CareerFlowDB


def main() -> None:
    """Run batch job discovery, >=75% rubric fit gating, ATS resume tailoring, and Notion sync."""
    parser = argparse.ArgumentParser(description="Run CareerFlow job application pipeline.")
    parser.add_argument("--query", default="GenAI Engineer remote", help="Target role search query.")
    parser.add_argument("--batch", type=int, default=1, help="Number of unseen jobs to process.")
    parser.add_argument("--experience", default=None, help="Target experience band.")
    parser.add_argument("--locations", default=None, help="Preferred locations.")
    parser.add_argument("--recency", choices=["d", "w", "m", "any"], default=None, help="Search recency.")
    parser.add_argument("--domains", default=None, help="Comma-separated custom websites to search.")
    parser.add_argument(
        "--no-notion",
        action="store_true",
        help="Skip Notion database sync and save locally only.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    updates: dict[str, object] = {}
    if args.experience:
        updates["experience_level"] = args.experience
    if args.locations:
        updates["preferred_locations"] = args.locations
    if args.recency:
        updates["search_recency"] = "" if args.recency == "any" else args.recency
    if args.domains:
        updates["custom_search_domains"] = parse_custom_domains(args.domains)
    run_cfg = cfg.model_copy(update=updates) if updates else cfg

    db = CareerFlowDB(run_cfg.db_path)
    seen_urls = collect_notion_seen_urls(run_cfg, db) if not args.no_notion else set()

    for idx in range(max(1, args.batch)):
        try:
            result = run_job_pipeline(
                query=args.query,
                db=db,
                settings=run_cfg,
                sync_to_notion=not args.no_notion,
                preloaded_seen_urls=seen_urls,
            )
        except NoJobsFoundError as exc:
            print(f"\n=== Run {idx + 1}/{args.batch} ===")
            print(f"Skipped: {exc}")
            continue
        print(f"\n=== Run {idx + 1}/{args.batch} ===")
        print(f"Company      : {result.job.company}")
        print(f"Role         : {result.job.role} ({result.job.location})")
        print(
            f"Match Score  : {result.fit.score}% ({result.fit.decision}) "
            f"[Elig:{result.fit.eligibility_score}/30 Tech:{result.fit.tech_stack_score}/40 "
            f"Role:{result.fit.role_alignment_score}/15 Loc:{result.fit.location_score}/15]"
        )
        print(f"Status       : {result.status}")
        if result.tailored_resume:
            print(f"ATS Resume   : {result.tailored_resume.pdf_path}")
            print(f"Grounding OK : {result.tailored_resume.grounding_passed}")
        if result.notion_sync:
            print(f"Notion Sync  : {result.notion_sync.message}")
        print(f"Latency      : {result.latency_ms} ms")


if __name__ == "__main__":
    main()
