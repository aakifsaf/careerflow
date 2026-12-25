"""Grounding guardrail and single-column ATS-friendly PDF resume renderer."""

import re
from pathlib import Path

from fpdf import FPDF

from careerflow.schemas import TailoredResume, TailoredResumeContent


def _to_pdf_safe_text(text: str) -> str:
    """Normalize Unicode punctuation to clean ASCII/Latin-1 for standard ATS PDF fonts."""
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned[:40] or "role"


def verify_tailored_resume_grounding(
    tailored: TailoredResumeContent,
    raw_resume_text: str,
) -> tuple[bool, list[str]]:
    """Verify tailored companies and core skills exist in the candidate's base resume."""
    base_lower = raw_resume_text.lower()
    ungrounded: list[str] = []

    for exp in tailored.experience:
        company_clean = exp.company.strip().lower()
        tokens = [tok for tok in re.findall(r"[a-z0-9]+", company_clean) if len(tok) >= 3]
        if company_clean and company_clean not in base_lower and not any(tok in base_lower for tok in tokens):
            ungrounded.append(f"Unverified company: {exp.company}")

    for skill in tailored.core_skills:
        skill_clean = skill.strip().lower()
        if not skill_clean:
            continue
        # Check exact substring or primary token (e.g. 'django rest framework' -> 'django')
        primary_tokens = [tok for tok in re.findall(r"[a-z0-9+#.]+", skill_clean) if len(tok) >= 2]
        if skill_clean not in base_lower and not any(tok in base_lower for tok in primary_tokens):
            ungrounded.append(f"Unverified skill: {skill}")

    return (len(ungrounded) == 0, ungrounded)


def build_resume_filename(company: str, role: str) -> str:
    """Return a deterministic, filesystem-safe PDF filename."""
    return f"{_slugify(company)}_{_slugify(role)}_ats.pdf"


def render_ats_resume_pdf(tailored: TailoredResume, output_path: Path) -> Path:
    """Render a clean, single-column, ATS-parseable PDF resume."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    usable_w = pdf.epw

    def _write_block(text: str, height: float = 5) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, height, _to_pdf_safe_text(text), new_x="LMARGIN", new_y="NEXT")

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 8, _to_pdf_safe_text(tailored.candidate_name), new_x="LMARGIN", new_y="NEXT")

    contact_parts = [str(tailored.email)] if tailored.email else []
    contact_parts.append(f"Target Role: {tailored.target_role} ({tailored.target_company})")
    pdf.set_font("Helvetica", "", 10)
    _write_block(" | ".join(contact_parts), height=6)
    pdf.ln(3)

    def _section_header(title: str) -> None:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.cell(usable_w, 7, title, new_x="LMARGIN", new_y="NEXT")
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + usable_w, pdf.get_y())
        pdf.ln(2)

    # Summary
    _section_header("PROFESSIONAL SUMMARY")
    pdf.set_font("Helvetica", "", 10)
    _write_block(tailored.summary)
    pdf.ln(3)

    # Skills
    if tailored.core_skills:
        _section_header("TECHNICAL SKILLS")
        pdf.set_font("Helvetica", "", 10)
        _write_block(", ".join(tailored.core_skills))
        pdf.ln(3)

    # Experience
    if tailored.experience:
        _section_header("EXPERIENCE")
        for exp in tailored.experience:
            pdf.set_font("Helvetica", "B", 10)
            header_line = f"{exp.role} - {exp.company}"
            if exp.duration:
                header_line += f" ({exp.duration})"
            _write_block(header_line, height=6)
            pdf.set_font("Helvetica", "", 10)
            for bullet in exp.bullets:
                _write_block(f"- {bullet}")
            pdf.ln(2)

    # Projects
    if tailored.projects:
        _section_header("KEY PROJECTS")
        pdf.set_font("Helvetica", "", 10)
        for proj in tailored.projects:
            _write_block(f"- {proj}")
        pdf.ln(2)

    # Education & Certifications
    if tailored.education:
        _section_header("EDUCATION")
        pdf.set_font("Helvetica", "", 10)
        for edu in tailored.education:
            _write_block(f"- {edu}")
        pdf.ln(2)

    if tailored.certifications:
        _section_header("CERTIFICATIONS")
        pdf.set_font("Helvetica", "", 10)
        for cert in tailored.certifications:
            _write_block(f"- {cert}")

    pdf.output(str(output_path))
    return output_path
