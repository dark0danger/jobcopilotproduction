"""Pipeline tests. They run the real graph and the real tools with the scripted model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agents.stage_tools import Workspace, create_stage_tools
from agents.supervisor import run_job_copilot
from agents.tools import load_case
from core.rules import match_score
from infra.config import get_settings
from infra.llm import ScriptedChatModel
from report import to_markdown

ROOT = Path(__file__).resolve().parents[1]


class LazyModel(ScriptedChatModel):
    """A model that answers but never calls a tool."""

    def _reply(self, messages):
        return AIMessage(content="Done.")


def _workspace(case_id: str = "case1"):
    case, cv_text, jobs = load_case(case_id)
    workspace = Workspace(case, cv_text, jobs)
    return workspace, create_stage_tools(workspace), cv_text, jobs


@pytest.mark.parametrize(
    "case_id,jobs",
    [("case0", 2), ("case1", 1), ("case2", 3)],
)
def test_pipeline_runs_every_case(case_id, jobs):
    result = run_job_copilot(case_id, llm=ScriptedChatModel())

    assert len(result.matches) == jobs
    assert len(result.letters) == jobs
    assert result.profile.skills

    for match in result.matches:
        expected = match_score(
            [(requirement.skill, requirement.must_have) for requirement in match.requirements],
            set(match.matched),
        )
        assert match.score == expected
        assert set(match.matched).isdisjoint(match.missing)

    missing = {skill for match in result.matches for skill in match.missing}
    assert {gap.skill for gap in result.gaps} == missing
    for gap in result.gaps:
        assert gap.demand == len(gap.related_job_ids)

    for letter in result.letters:
        match = next(item for item in result.matches if item.job_id == letter.job_id)
        assert set(letter.claims) <= set(match.matched)

    markdown = to_markdown(result)
    assert "Job Copilot report" in markdown
    for match in result.matches:
        assert match.title in markdown


def test_custom_cv_and_jobs(tmp_path, monkeypatch):
    cv = tmp_path / "cv.txt"
    cv.write_text(
        "Layla Nabil\nFrontend Engineer\n\n"
        "Frontend engineer with 2 years of experience building dashboards.\n\n"
        "Skills\n- TypeScript and React for the UI\n- Node.js for the small services\n"
        "- Docker for local runs\n",
        encoding="utf-8",
    )
    jobs = tmp_path / "jobs.json"
    jobs.write_text(
        json.dumps(
            [
                {
                    "job_id": "J-1",
                    "title": "Frontend Engineer",
                    "company": "Nile Apps",
                    "text": "Frontend Engineer at Nile Apps\n\nWhat we expect\n- React and TypeScript in production\n- Node.js on the server\n- Kubernetes is a plus\n",
                }
            ]
        ),
        encoding="utf-8",
    )
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps([{"case_id": "mine", "cv_path": str(cv), "job_ids": ["J-1"]}]),
        encoding="utf-8",
    )
    settings = get_settings()
    monkeypatch.setattr(settings, "sample_cases_path", cases)
    monkeypatch.setattr(settings, "jobs_path", jobs)

    result = run_job_copilot("mine", llm=ScriptedChatModel())

    assert result.profile.name == "Layla Nabil"
    assert result.profile.years_experience == 2
    assert {"react", "typescript", "node"} <= {evidence.skill for evidence in result.profile.skills}
    assert result.matches[0].missing == ["kubernetes"]
    assert result.gaps[0].skill == "kubernetes"


def test_profile_needs_a_quote_from_the_cv():
    workspace, tools, cv_text, jobs = _workspace()
    skill = "python"
    quote = "I have never touched this language"
    answer = tools["submit_profile"].invoke(
        {
            "name": "Omar Khaled",
            "headline": "AI Engineer",
            "years_experience": 4,
            "skills": [{"skill": skill, "quote": quote}],
            "strengths": [],
        }
    )
    assert answer.startswith("ERROR")
    assert workspace.profile is None


def test_profile_quote_has_to_mention_the_skill():
    workspace, tools, cv_text, jobs = _workspace()
    line = next(line for line in cv_text.splitlines() if "Docker" in line)
    answer = tools["submit_profile"].invoke(
        {
            "name": "Omar Khaled",
            "headline": "AI Engineer",
            "years_experience": 4,
            "skills": [{"skill": "kubernetes", "quote": line}],
            "strengths": [],
        }
    )
    assert answer.startswith("ERROR")
    assert "does not mention" in answer


def test_match_needs_a_profile_and_a_requirement_from_the_job():
    workspace, tools, cv_text, jobs = _workspace()
    answer = tools["submit_match"].invoke(
        {"job_id": "JOB-003", "requirements": [{"skill": "python", "must_have": True}], "summary": "ok"}
    )
    assert answer.startswith("ERROR")

    tools["submit_profile"].invoke(
        {
            "name": "Omar Khaled",
            "headline": "AI Engineer",
            "years_experience": 4,
            "skills": [{"skill": "python", "quote": next(l for l in cv_text.splitlines() if "Python" in l)}],
            "strengths": [],
        }
    )
    answer = tools["submit_match"].invoke(
        {
            "job_id": "JOB-003",
            "requirements": [{"skill": "rust", "must_have": True}],
            "summary": "ok",
        }
    )
    assert answer.startswith("ERROR")
    assert "does not mention" in answer
    assert "JOB-003" not in workspace.matches


def test_gaps_and_letters_are_checked():
    workspace, tools, cv_text, jobs = _workspace()
    answer = tools["submit_gaps"].invoke({"actions": []})
    assert answer.startswith("ERROR")

    tools["submit_profile"].invoke(
        {
            "name": "Omar Khaled",
            "headline": "AI Engineer",
            "years_experience": 4,
            "skills": [
                {"skill": "python", "quote": next(l for l in cv_text.splitlines() if "Python" in l)},
                {"skill": "docker", "quote": next(l for l in cv_text.splitlines() if "Docker" in l)},
            ],
            "strengths": [],
        }
    )
    job = jobs["JOB-003"]
    requirements = [
        {"skill": "python", "must_have": True},
        {"skill": "kubernetes", "must_have": True},
        {"skill": "terraform", "must_have": True},
        {"skill": "kafka", "must_have": True},
    ]
    tools["submit_match"].invoke({"job_id": job.job_id, "requirements": requirements, "summary": "close"})

    answer = tools["submit_gaps"].invoke(
        {"actions": [{"skill": "kubernetes", "description": "Run a service", "impact": 4, "effort": 2}]}
    )
    assert answer.startswith("ERROR")
    assert "no action" in answer

    answer = tools["submit_letters"].invoke(
        {
            "letters": [
                {
                    "job_id": job.job_id,
                    "body": "Dear team, I am applying for this role because the team builds the kind of services I like to work on.",
                    "claims": ["kubernetes"],
                }
            ]
        }
    )
    assert answer.startswith("ERROR")
    assert "not matched" in answer
    assert workspace.letters == {}


def test_a_run_that_never_saves_stops_with_the_stage_name():
    with pytest.raises(RuntimeError, match="profile_agent"):
        run_job_copilot("case1", llm=LazyModel(), max_attempts=2)


def test_cli_demo_writes_the_report(tmp_path):
    env = dict(os.environ, OUTPUTS_DIR=str(tmp_path), PYTHONPATH=str(ROOT))
    process = subprocess.run(
        [sys.executable, "main.py", "--demo", "--input", "case0"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert process.returncode == 0, process.stderr
    assert (tmp_path / "result.json").is_file()
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Job Copilot report" in report
    assert "Northwind Labs" in report


def test_relative_cv_path_uses_project_root(tmp_path, monkeypatch):
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps([{"case_id": "rel", "cv_path": "data/cv.txt", "job_ids": ["JOB-001"]}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(get_settings(), "sample_cases_path", cases)

    case, cv_text, jobs = load_case("rel")
    assert case.case_id == "rel"
    assert "Omar Khaled" in cv_text
    assert "JOB-001" in jobs


def test_scripted_letter_handles_no_matches():
    from langchain_core.messages import ToolMessage

    model = ScriptedChatModel()
    messages = [
        ToolMessage(
            content=json.dumps([{"job_id": "J1", "title": "Dev", "company": "Acme", "matched": [], "missing": ["rust"]}]),
            name="get_matches",
            tool_call_id="1",
        ),
        ToolMessage(
            content=json.dumps({"name": "Alex", "strengths": ["Shipped internal Python tools"]}),
            name="get_profile",
            tool_call_id="2",
        ),
    ]
    reply = model._letter_agent(messages)
    letter = reply.tool_calls[0]["args"]["letters"][0]
    assert letter["claims"] == []
    assert "Shipped internal Python tools" in letter["body"]
    assert "document assistant" not in letter["body"]


def test_scripted_agents_stop_on_tool_error():
    from langchain_core.messages import ToolMessage

    model = ScriptedChatModel()
    assert "ERROR" in model._profile_agent(
        [ToolMessage(content="ERROR: bad quote", name="submit_profile", tool_call_id="1")]
    ).content
    assert "ERROR" in model._match_agent(
        [ToolMessage(content="ERROR: unknown job", name="submit_match", tool_call_id="2")]
    ).content
    assert "ERROR" in model._gap_agent(
        [ToolMessage(content="ERROR: missing action", name="submit_gaps", tool_call_id="3")]
    ).content
    assert "ERROR" in model._letter_agent(
        [ToolMessage(content="ERROR: too short", name="submit_letters", tool_call_id="4")]
    ).content
