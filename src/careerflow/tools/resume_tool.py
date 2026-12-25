"""Path-restricted, cached PDF resume reader tool."""

from pathlib import Path

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from careerflow.config import get_settings
from careerflow.services.pdf_parser import load_candidate_profile


class PDFReadInput(BaseModel):
    """Input schema for PDFReadTool."""

    file_path: str = Field(default="resume.pdf", description="Path to the candidate resume PDF.")


class PDFReadTool(BaseTool):
    """Read and parse the candidate resume PDF into a structured JSON profile."""

    name: str = "PDFReadTool"
    description: str = "Reads the candidate's PDF resume safely and returns structured profile JSON."
    args_schema: type[BaseModel] = PDFReadInput

    def _run(self, file_path: str = "resume.pdf") -> str:
        settings = get_settings()
        candidate_path = Path(file_path)
        if not candidate_path.is_absolute():
            candidate_path = settings.project_root / candidate_path
        profile = load_candidate_profile(candidate_path, allowed_root=settings.project_root)
        return profile.model_dump_json(indent=2)
