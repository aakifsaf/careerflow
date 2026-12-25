"""CareerFlow Streamlit Command Center: Clean SaaS UI/UX for ATS scouting & tailoring."""

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")

import streamlit as st

from careerflow.agents.crew_factory import (
    NoJobsFoundError,
    PipelineResult,
    collect_notion_seen_urls,
    run_job_pipeline,
)
from careerflow.config import Settings, get_settings
from careerflow.services.job_fetcher import parse_custom_domains
from careerflow.services.notion_client import NotionJobTrackerClient
from careerflow.services.pdf_parser import load_candidate_profile
from careerflow.storage.db import CareerFlowDB

MAX_RESUME_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _render_sidebar(settings: Settings, db: CareerFlowDB) -> None:
    """Render a slim sidebar focused on system status and candidate profile."""
    with st.sidebar:
        st.header("CareerFlow")
        st.caption("ATS Scouting & Resume Engine")

        gemini_status = "🟢 Gemini Ready" if settings.google_api_key else "🔴 Gemini Key Missing"
        notion_status = (
            "🟢 Notion Connected"
            if (settings.notion_api_key and settings.notion_database_id)
            else "🔵 Local SQLite Mode"
        )
        st.caption(f"{gemini_status}  •  {notion_status}")

        st.divider()
        st.subheader("Candidate Profile")
        uploaded_pdf = st.file_uploader(
            "Update resume.pdf",
            type=["pdf"],
            help="Single source of truth for fit scoring and tailored ATS resumes.",
        )
        if uploaded_pdf is not None:
            raw_bytes = uploaded_pdf.getbuffer()
            if len(raw_bytes) > MAX_RESUME_UPLOAD_BYTES:
                st.error("Uploaded PDF exceeds the 10 MB limit.")
            else:
                settings.resume_path.write_bytes(raw_bytes)
                st.toast("Resume updated!", icon="📄")

        if settings.resume_path.exists():
            try:
                profile = load_candidate_profile(settings.resume_path, allowed_root=settings.project_root)
                with st.container(border=True):
                    st.markdown(f"**{profile.name}**")
                    st.caption(f"{len(profile.skills)} skills detected")
                    with st.expander("View detected skills"):
                        st.write(", ".join(profile.skills) or "No standard skills matched")
            except Exception as exc:
                st.error(f"Could not parse resume.pdf: {exc}")
        else:
            st.warning("Upload `resume.pdf` to enable scouting.")

        st.divider()
        if st.button("Reset Seen Jobs Cache", use_container_width=True):
            removed = db.clear_seen_jobs()
            st.toast(f"Cleared {removed} cached job(s).", icon="🗑️")


def _render_result_card(
    res: PipelineResult,
    idx: int,
    settings: Settings,
    db: CareerFlowDB,
) -> None:
    """Render a scannable, bordered card for a live-evaluated job."""
    is_approved = res.fit.decision == "APPROVED"
    status_icon = "✅" if is_approved else "❌"
    header = f"{status_icon} {res.job.company} — {res.job.role}  •  {res.fit.score}% Match"

    with st.expander(header, expanded=(idx == 0)):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            st.progress(res.fit.score / 100, text=f"Fit Score: {res.fit.score}% ({res.fit.decision})")
            st.caption(
                f"Location: **{res.job.location}** • Source: **{res.job.source_ats}** • "
                f"Latency: **{res.latency_ms / 1000:.1f}s** • Est. Cost: **${res.estimated_cost_usd:.5f}**"
            )
        with top_right:
            st.link_button("Open Job", res.job.url, use_container_width=True)

        if res.fit.hard_rejected:
            st.error(
                f"Hard-Rejected: {res.fit.hard_reject_reason or 'Did not meet mandatory eligibility/stack rules.'}"
            )

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Eligibility", f"{res.fit.eligibility_score}/30")
        r2.metric("Tech Stack", f"{res.fit.tech_stack_score}/40")
        r3.metric("Role Fit", f"{res.fit.role_alignment_score}/15")
        r4.metric("Location", f"{res.fit.location_score}/15")

        col_match, col_gap = st.columns(2)
        with col_match:
            st.markdown("**Matched Skills**")
            st.write(", ".join(res.fit.matched_skills) if res.fit.matched_skills else "_None_")
        with col_gap:
            st.markdown("**Missing / Gap Skills**")
            st.write(", ".join(res.fit.missing_skills) if res.fit.missing_skills else "_None_")

        st.markdown(f"**Rationale:** {res.fit.rationale}")
        if res.fit.evidence:
            with st.expander("Grounded resume evidence"):
                for item in res.fit.evidence:
                    st.markdown(f"- {item}")

        if res.tailored_resume is not None:
            tr = res.tailored_resume
            st.divider()
            st.markdown("#### Tailored ATS-Friendly Resume")
            if tr.grounding_passed:
                st.success("Grounding Verified — all companies and skills match your base resume.")
            else:
                st.warning(f"Grounding Warnings: {', '.join(tr.ungrounded_claims)}")

            t_sum, t_exp, t_proj = st.tabs(["Summary & Skills", "Experience", "Projects & Education"])
            with t_sum:
                st.write(tr.summary)
                st.caption(f"**Core Skills:** {', '.join(tr.core_skills)}")
            with t_exp:
                for exp in tr.experience:
                    st.markdown(f"**{exp.role}** — {exp.company} ({exp.duration})")
                    for bullet in exp.bullets:
                        st.markdown(f"- {bullet}")
            with t_proj:
                for proj in tr.projects:
                    st.markdown(f"- {proj}")
                if tr.education:
                    st.markdown("**Education:** " + " | ".join(tr.education))

            act_dl, act_notion = st.columns(2)
            with act_dl:
                if tr.pdf_path and Path(tr.pdf_path).exists():
                    st.download_button(
                        label="Download ATS Resume (PDF)",
                        data=Path(tr.pdf_path).read_bytes(),
                        file_name=Path(tr.pdf_path).name,
                        mime="application/pdf",
                        key=f"dl_{res.run_id}_{idx}",
                        use_container_width=True,
                        type="primary",
                    )
            with act_notion:
                if res.notion_sync and res.notion_sync.synced:
                    st.success(f"Synced to Notion ({res.notion_sync.page_id[:8]}...)")
                elif settings.notion_api_key and settings.notion_database_id:
                    if st.button(
                        "Sync to Notion",
                        key=f"notion_{res.run_id}_{idx}",
                        use_container_width=True,
                    ):
                        notion = NotionJobTrackerClient(
                            settings.notion_api_key, settings.notion_database_id
                        )
                        sync_res = notion.create_job_entry(job=res.job, fit=res.fit, tailored_resume=tr)
                        res.notion_sync = sync_res
                        if sync_res.synced and res.application_row_id is not None:
                            db.update_application_notion(res.application_row_id, sync_res.page_url or "")
                            st.rerun()
                        else:
                            st.error(sync_res.message)
                else:
                    st.caption("Configure `NOTION_API_KEY` & `NOTION_DATABASE_ID` in `.env` to enable sync.")


def _render_recent_saved_matches(apps: list[dict[str, Any]]) -> None:
    """Render recent approved matches from SQLite so the main workspace is immediately useful."""
    st.subheader("Recent Qualified Matches")
    if not apps:
        st.caption("No qualified matches saved yet. Run a search above to generate tailored ATS resumes.")
        return

    for app in apps[:5]:
        with st.container(border=True):
            c_info, c_score, c_actions = st.columns([4, 1.5, 2.5])
            with c_info:
                st.markdown(f"**{app['role']}** — {app['company']}")
                st.caption(f"Status: `{app['status']}` • Grounding: `{'PASS' if app['grounding_passed'] else 'WARN'}`")
            with c_score:
                st.metric("Match", f"{app['score']}%")
            with c_actions:
                b1, b2 = st.columns(2)
                with b1:
                    st.link_button("Job Post", app["url"], use_container_width=True)
                with b2:
                    pdf_str = app.get("resume_pdf_path")
                    if pdf_str and Path(pdf_str).exists():
                        st.download_button(
                            "ATS PDF",
                            data=Path(pdf_str).read_bytes(),
                            file_name=Path(pdf_str).name,
                            mime="application/pdf",
                            key=f"hist_dl_{app['id']}",
                            use_container_width=True,
                        )
                    elif app.get("notion_page_url"):
                        st.link_button("Notion", app["notion_page_url"], use_container_width=True)


def main() -> None:
    """Render the CareerFlow Streamlit dashboard."""
    settings = get_settings()
    db = CareerFlowDB(settings.db_path)

    st.set_page_config(page_title="CareerFlow HQ", page_icon="🚀", layout="wide")
    if "run_results" not in st.session_state:
        st.session_state["run_results"] = []

    _render_sidebar(settings, db)

    st.title("🚀 CareerFlow Command Center")
    st.caption("ATS Job Discovery  •  Weighted Rubric Gating  •  Grounded ATS Resume PDF  •  Notion Sync")

    # Bordered KPI cards
    summary = db.get_metrics_summary()
    k1, k2, k3, k4 = st.columns(4)
    with k1, st.container(border=True):
        st.metric("Jobs Scouted", summary.get("total_runs") or 0)
    with k2, st.container(border=True):
        st.metric("Approved Matches", summary.get("approved_runs") or 0)
    with k3, st.container(border=True):
        st.metric("Avg Match Score", f"{(summary.get('avg_score') or 0):.0f}%")
    with k4, st.container(border=True):
        st.metric("Est. LLM Spend", f"${(summary.get('total_cost_usd') or 0):.4f}")

    tab_scout, tab_history = st.tabs(["⚡ Scout & Tailor", "📊 History & Telemetry"])

    with tab_scout:
        # Primary Search Command Bar in main workspace
        with st.container(border=True):
            c_role, c_exp, c_loc, c_btn = st.columns([2.6, 2, 2.2, 1.4], vertical_alignment="bottom")
            with c_role:
                search_query = st.text_input(
                    "Target Role",
                    value="Python Django Developer",
                    placeholder="e.g. Full-Stack Developer, GenAI Engineer",
                )
            with c_exp:
                experience_level = st.selectbox(
                    "Experience Band",
                    options=[
                        "Fresher / 0-1 year (2027 grad)",
                        "Junior / 1-3 years",
                        "Mid-Level / 3+ years",
                    ],
                    index=0,
                )
            with c_loc:
                preferred_locations = st.text_input(
                    "Preferred Locations",
                    value=settings.preferred_locations,
                )
            with c_btn:
                can_run = bool(
                    settings.google_api_key and settings.resume_path.exists() and search_query.strip()
                )
                run_clicked = st.button(
                    "Scout Jobs",
                    type="primary",
                    disabled=not can_run,
                    use_container_width=True,
                )

            with st.expander("Advanced Search & Rubric Options"):
                a1, a2, a3, a4 = st.columns(4)
                with a1:
                    recency_label = st.selectbox(
                        "Posting Recency",
                        options=["Last 24-48h", "Last 7 days", "Any time"],
                        index=1,
                    )
                with a2:
                    match_threshold = st.slider(
                        "Min Match (%)",
                        min_value=50,
                        max_value=95,
                        value=settings.match_threshold,
                        step=5,
                    )
                with a3:
                    target_count = st.slider("Jobs per Batch", min_value=1, max_value=10, value=1)
                with a4:
                    cooldown_s = st.slider("Cooldown (s)", min_value=2, max_value=30, value=4)

                t1, t2, t3 = st.columns(3)
                with t1:
                    include_top_job_sites = st.checkbox(
                        "Top Job & Fresher Sites (Naukri, Instahyre, Wellfound, Internshala, Jobcode)",
                        value=settings.include_top_job_sites,
                    )
                with t2:
                    include_it_career_portals = st.checkbox(
                        "Top IT Career Portals (TCS, Infosys, Wipro, Zoho, Freshworks, IBM, etc.)",
                        value=settings.include_it_career_portals,
                    )
                with t3:
                    sync_notion = st.toggle(
                        "Auto-sync approved matches to Notion",
                        value=bool(settings.notion_api_key and settings.notion_database_id),
                    )

                custom_websites_input = st.text_input(
                    "Custom Websites to Search (comma-separated domains)",
                    value="",
                    placeholder="e.g. careers.google.com, amazon.jobs, flipkartcareers.com",
                    help="Add any company career portal or job board domain to include in this search.",
                )

        if not settings.google_api_key:
            st.error("Add `GOOGLE_API_KEY` to `.env` to run agents.")
        elif not settings.resume_path.exists():
            st.warning("Upload `resume.pdf` in the sidebar to begin.")

        recency_map = {"Last 24-48h": "d", "Last 7 days": "w", "Any time": ""}
        search_recency = recency_map[recency_label]

        if run_clicked and can_run:
            custom_domains = parse_custom_domains(custom_websites_input)
            run_settings = settings.model_copy(
                update={
                    "match_threshold": match_threshold,
                    "experience_level": experience_level,
                    "preferred_locations": preferred_locations,
                    "search_recency": search_recency,
                    "include_indian_fresher_portals": include_top_job_sites,
                    "include_top_job_sites": include_top_job_sites,
                    "include_it_career_portals": include_it_career_portals,
                    "custom_search_domains": custom_domains,
                }
            )
            new_results: list[PipelineResult] = []
            preloaded_seen = collect_notion_seen_urls(run_settings, db) if sync_notion else set()
            with st.status(f"Scouting ATS portals for '{search_query}'...", expanded=True) as status_box:
                for idx in range(target_count):
                    status_box.write(f"Evaluating unseen job {idx + 1} of {target_count}...")
                    try:
                        res = run_job_pipeline(
                            query=search_query.strip(),
                            resume_path=settings.resume_path,
                            db=db,
                            settings=run_settings,
                            sync_to_notion=sync_notion,
                            preloaded_seen_urls=preloaded_seen,
                        )
                        new_results.append(res)
                        status_box.write(
                            f"→ **{res.job.company}** ({res.job.role}): **{res.fit.score}% ({res.fit.decision})**"
                        )
                    except NoJobsFoundError as exc:
                        status_box.write(f"ℹ️ {exc}")
                    except Exception as exc:
                        status_box.write(f"⚠️ Run #{idx + 1} failed: {exc}")
                    if idx + 1 < target_count:
                        time.sleep(cooldown_s)
                status_box.update(label="Scouting complete!", state="complete", expanded=False)

            st.session_state["run_results"] = new_results + st.session_state["run_results"]
            st.rerun()

        results: list[PipelineResult] = st.session_state["run_results"]
        if results:
            st.subheader("Current Session Results")
            f_col, c_col = st.columns([4, 1])
            with f_col:
                filter_choice = st.radio(
                    "Filter Results",
                    options=["All", "Approved Only", "Rejected Only"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
            with c_col:
                if st.button("Clear Session", use_container_width=True):
                    st.session_state["run_results"] = []
                    st.rerun()

            filtered = [
                r for r in results
                if filter_choice == "All"
                or (filter_choice == "Approved Only" and r.fit.decision == "APPROVED")
                or (filter_choice == "Rejected Only" and r.fit.decision == "REJECTED")
            ]
            for idx, res in enumerate(filtered):
                _render_result_card(res, idx, settings, db)

        _render_recent_saved_matches(db.list_applications(limit=5))

    with tab_history:
        apps = db.list_applications(limit=50)
        st.subheader("Matched Applications & Tailored Resumes")
        if apps:
            st.dataframe(
                apps,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "url": st.column_config.LinkColumn("Job URL"),
                    "notion_page_url": st.column_config.LinkColumn("Notion Page"),
                    "score": st.column_config.ProgressColumn("Match %", min_value=0, max_value=100, format="%d%%"),
                },
            )
        else:
            st.caption("No approved applications recorded yet.")

        st.subheader("Run Telemetry")
        runs = db.list_run_metrics(limit=50)
        if runs:
            st.dataframe(
                runs,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "url": st.column_config.LinkColumn("Job URL"),
                    "score": st.column_config.ProgressColumn("Match %", min_value=0, max_value=100, format="%d%%"),
                },
            )
        else:
            st.caption("No pipeline runs recorded yet.")


if __name__ == "__main__":
    main()
