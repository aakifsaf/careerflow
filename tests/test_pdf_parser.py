"""Tests for safe PDF extraction and CandidateProfile parsing."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from careerflow.services.pdf_parser import (
    extract_text_from_pdf,
    parse_candidate_profile,
    resolve_safe_pdf_path,
)


def test_parse_candidate_profile_extracts_fields() -> None:
    sample = (
        "Jane Doe\n"
        "jane.doe@example.org | GitHub\n"
        "GenAI Engineer with 4 years of experience in Python, LangChain, RAG, Pydantic, and Docker.\n"
        "- Reduced LLM latency by 35% using semantic caching and structured outputs.\n"
    )
    profile = parse_candidate_profile(sample)
    assert profile.name == "Jane Doe"
    assert profile.email == "jane.doe@example.org"
    assert profile.years_experience == 4.0
    assert {"python", "langchain", "rag", "pydantic", "docker"}.issubset(set(profile.skills))
    assert any("35%" in h for h in profile.highlights)


def test_resolve_safe_pdf_path_blocks_traversal(tmp_path: Path) -> None:
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF-1.4")

    with pytest.raises(PermissionError):
        resolve_safe_pdf_path(outside, allowed_root=allowed)


def test_extract_text_handles_none_pages(tmp_path: Path) -> None:
    pdf_file = tmp_path / "resume.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 dummy")

    blank_page = MagicMock()
    blank_page.extract_text.return_value = None
    text_page = MagicMock()
    text_page.extract_text.return_value = "Alice Smith\nPython Engineer"

    mock_reader = MagicMock()
    mock_reader.pages = [blank_page, text_page]

    with patch("careerflow.services.pdf_parser.PdfReader", return_value=mock_reader):
        text = extract_text_from_pdf(pdf_file, allowed_root=tmp_path)
    assert "Alice Smith" in text
