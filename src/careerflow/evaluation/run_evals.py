"""Offline evaluation runner measuring schema validity, fit accuracy, and grounding."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from careerflow.config import get_settings
from careerflow.schemas import FitAnalysis

DATASET_PATH = Path(__file__).with_name("dataset.json")


@dataclass
class EvalSummary:
    """Aggregate evaluation metrics across the golden dataset."""

    total: int
    schema_valid_rate: float
    decision_accuracy: float
    score_mae: float
    grounding_rate: float


def deterministic_baseline_scorer(resume_skills: list[str], job_skills: list[str], threshold: int = 70) -> FitAnalysis:
    """Deterministic skill-overlap baseline used in mock/CI evaluation mode."""
    resume_set = {s.lower() for s in resume_skills}
    job_set = {s.lower() for s in job_skills}
    matched = sorted(resume_set & job_set)
    missing = sorted(job_set - resume_set)
    ratio = len(matched) / max(len(job_set), 1)
    tech_stack = min(40, int(round(ratio * 40)))
    eligibility = 30 if matched else 15
    role_align = 15 if matched else 5
    location = 15 if (matched and len(resume_set) >= 5) else (10 if matched else 5)
    total = eligibility + tech_stack + role_align + location
    decision: Literal["APPROVED", "REJECTED"] = "APPROVED" if total >= threshold else "REJECTED"
    return FitAnalysis(
        eligibility_score=eligibility,
        tech_stack_score=tech_stack,
        role_alignment_score=role_align,
        location_score=location,
        hard_rejected=False,
        score=total,
        decision=decision,
        matched_skills=matched,
        missing_skills=missing,
        evidence=[f"Verified resume skill: {s}" for s in matched[:3]] or ["No direct skill overlap found"],
        rationale=f"Matched {len(matched)}/{len(job_set)} required skills.",
    )


def evaluate_dataset(mode: str = "mock", threshold: int = 70) -> EvalSummary:
    """Run evaluation over dataset.json and compute quality metrics."""
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    schema_valid = 0
    correct_decisions = 0
    grounded = 0
    abs_errors: list[float] = []

    llm = None
    if mode == "live":
        from langchain_google_genai import ChatGoogleGenerativeAI

        settings = get_settings()
        llm = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            google_api_key=settings.google_api_key,
        ).with_structured_output(FitAnalysis)

    for case in cases:
        resume_skills = [s.lower() for s in case["resume_skills"]]
        try:
            if mode == "live" and llm is not None:
                prompt = (
                    f"Resume skills: {resume_skills}\n"
                    f"Job description: {case['job_description']}\n"
                    f"Score 0-100 and set decision='APPROVED' if score >= {threshold} else 'REJECTED'."
                )
                analysis: FitAnalysis = llm.invoke(prompt)
                analysis = analysis.enforce_threshold(threshold)
            else:
                analysis = deterministic_baseline_scorer(resume_skills, case["job_skills"], threshold)
            schema_valid += 1
        except (ValidationError, Exception):
            abs_errors.append(50.0)
            continue

        if analysis.decision == case["expected_decision"]:
            correct_decisions += 1

        midpoint = (case["expected_min_score"] + case["expected_max_score"]) / 2.0
        abs_errors.append(abs(analysis.score - midpoint))

        # Grounding check: every matched skill claimed must exist in resume_skills
        if all(skill.lower() in resume_skills for skill in analysis.matched_skills):
            grounded += 1

    total = len(cases)
    return EvalSummary(
        total=total,
        schema_valid_rate=round(schema_valid / total, 4),
        decision_accuracy=round(correct_decisions / total, 4),
        score_mae=round(sum(abs_errors) / total, 2),
        grounding_rate=round(grounded / total, 4),
    )


def main() -> None:
    """CLI entrypoint for running CareerFlow offline evaluations."""
    parser = argparse.ArgumentParser(description="Run CareerFlow offline evaluation suite.")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    args = parser.parse_args()

    summary = evaluate_dataset(mode=args.mode)
    print("=== CareerFlow Evaluation Report ===")
    print(f"Mode               : {args.mode}")
    print(f"Cases Evaluated    : {summary.total}")
    print(f"Schema Valid Rate  : {summary.schema_valid_rate * 100:.1f}%")
    print(f"Decision Accuracy  : {summary.decision_accuracy * 100:.1f}%")
    print(f"Score MAE          : {summary.score_mae:.2f}")
    print(f"Grounding Rate     : {summary.grounding_rate * 100:.1f}%")


if __name__ == "__main__":
    main()
