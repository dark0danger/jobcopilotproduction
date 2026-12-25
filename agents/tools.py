"""Loading a case, and the read-only tools the agents use.

The tools are plain functions wrapped with @tool, so the logic under them can
be called from a test without a model in the way.
"""

import json
from pathlib import Path

from langchain_core.tools import tool

from core.models import CaseInput, JobPosting
from core.rules import extract_skills
from infra.config import get_settings


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def load_cases() -> list[CaseInput]:
    """The sample cases from data/sample_cases.json."""
    raw = json.loads(get_settings().sample_cases_path.read_text(encoding="utf-8"))
    return [CaseInput(**case) for case in raw]


def load_jobs() -> dict[str, JobPosting]:
    """Every job posting, keyed by ID."""
    raw = json.loads(get_settings().jobs_path.read_text(encoding="utf-8"))
    return {job["job_id"]: JobPosting(**job) for job in raw}


def _read_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{path} is empty.")
    return text


def load_case(user_input: str | list[str]) -> tuple[CaseInput, str, dict[str, JobPosting]]:
    """Resolve the command line input into a case, the CV text and the postings.

    `case0` picks a sample case. A path plus job IDs uses that CV instead:
    `python main.py --input data/cv.txt JOB-001 JOB-002`.
    """
    values = [user_input] if isinstance(user_input, str) else list(user_input)
    values = [value.strip() for value in values if value and value.strip()]
    if not values:
        raise ValueError("no input was given.")

    jobs = load_jobs()
    root = get_settings().sample_cases_path.parents[1]

    case = next((c for c in load_cases() if c.case_id.lower() == values[0].lower()), None)
    if case is not None:
        if len(values) > 1:
            raise ValueError("a sample case already knows its jobs; do not pass job IDs with it.")
        cv_path = (root / case.cv_path).resolve()
        if not cv_path.is_file():
            raise FileNotFoundError(f"the CV for {case.case_id} is missing: {cv_path}")
        selected = {}
        for job_id in case.job_ids:
            if job_id not in jobs:
                raise ValueError(f"{case.case_id} points at an unknown job ID: {job_id}")
            selected[job_id] = jobs[job_id]
        return case, _read_text(cv_path), selected

    cv_path = Path(values[0]).expanduser()
    if not cv_path.is_absolute():
        cv_path = (Path.cwd() / cv_path).resolve()
    if not cv_path.is_file():
        known = ", ".join(c.case_id for c in load_cases())
        raise ValueError(f"unknown case {values[0]!r}. Use one of: {known}. Or pass a CV path and job IDs.")

    job_ids = values[1:]
    if not job_ids:
        raise ValueError("pass at least one job ID after the CV path.")
    selected = {}
    for job_id in job_ids:
        if job_id not in jobs:
            raise ValueError(f"unknown job ID {job_id!r}. Known IDs: {', '.join(sorted(jobs))}")
        selected[job_id] = jobs[job_id]

    case = CaseInput(case_id="custom", cv_path=str(cv_path), job_ids=job_ids)
    return case, _read_text(cv_path), selected


def create_case_tools(cv_text: str, jobs: dict[str, JobPosting]) -> tuple:
    """Read-only tools for one run. They only see this run's CV and jobs."""

    @tool
    def read_cv() -> str:
        """Read the CV for this run."""
        return _dump({"cv": cv_text, "lines": len(cv_text.splitlines())})

    @tool
    def list_jobs() -> str:
        """List the jobs in this run with their IDs, titles and companies."""
        return _dump(
            [
                {"job_id": job.job_id, "title": job.title, "company": job.company}
                for job in jobs.values()
            ]
        )

    @tool
    def read_job(job_id: str) -> str:
        """Read one job description by its ID."""
        job = jobs.get(job_id.strip())
        if job is None:
            return f"ERROR: unknown job ID {job_id!r}. Use list_jobs to see the IDs."
        return _dump(
            {
                "job_id": job.job_id,
                "title": job.title,
                "company": job.company,
                "text": job.text,
            }
        )

    @tool
    def find_skills(text: str) -> str:
        """List the skills a text mentions, using the fixed skill list."""
        return _dump({"skills": extract_skills(text)})

    return read_cv, list_jobs, read_job, find_skills
