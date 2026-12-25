"""The supervisor graph and the run entrypoint."""

import time
import uuid

# pyrefly: ignore[missing-import]
import groq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
# pyrefly: ignore[missing-import]
from langgraph_supervisor import create_supervisor

from agents.stage_tools import Workspace
from agents.tools import load_case
from agents.workers import create_workers
from core.models import CaseInput, JobCopilotResult, JobPosting
from infra.config import get_settings
from infra.llm import get_llm

SUPERVISOR_PROMPT = """You are the supervisor of Job Copilot Production.
Send the work to these agents, one at a time, in this order:
1. profile_agent
2. match_agent
3. gap_agent
4. letter_agent
Each agent loads what it needs with its own tools. Never write, invent or repeat the CV or the
job text yourself, and never pass data when you transfer.
After letter_agent finishes, reply with one short sentence and stop."""


def build_graph(llm: BaseChatModel, workers: list):
    """Compile the supervisor workflow around the four agents."""
    workflow = create_supervisor(
        agents=workers,
        model=llm,
        prompt=SUPERVISOR_PROMPT,
        supervisor_name="jobcopilot_supervisor",
        output_mode="last_message",  # keeps the requests small
    )
    return workflow.compile()


def run_workspace(
    case: CaseInput,
    cv_text: str,
    jobs: dict[str, JobPosting],
    llm: BaseChatModel | None = None,
    max_attempts: int = 5,
) -> JobCopilotResult:
    """Run the pipeline on an already loaded CV and job map."""
    model = llm if llm is not None else get_llm()
    workspace = Workspace(case, cv_text, jobs)
    workers = create_workers(model, workspace, jobs)
    app = build_graph(model, workers)
    agents = {worker.name: worker for worker in workers}

    attempts = 0
    error: Exception | None = None
    reply = ""

    # The supervisor is a model, so check that every stage really saved its work.
    for attempt in range(max_attempts):
        attempts = attempt + 1
        missing = workspace.missing_stage()
        if missing is None:
            break
        # The first attempt goes through the supervisor. If a stage is still
        # missing after that, the specialist is called directly.
        runner = app if attempt == 0 else agents[missing]
        task = (
            f"Work through the {len(jobs)} job(s) in this case."
            if attempt == 0
            else "Do your stage now and save the result with your submit tool."
        )
        started = time.perf_counter()
        try:
            state = runner.invoke(
                {"messages": [HumanMessage(content=task)]},
                {"recursion_limit": get_settings().max_agent_steps * 5},
            )
            error = None
            reply = str(state["messages"][-1].content)[:500]
            print(f"Attempt {attempts} finished in {time.perf_counter() - started:.1f}s: {reply}", flush=True)
        except groq.RateLimitError as exc:
            error = exc
            if attempt < max_attempts - 1:
                time.sleep(20)
        except groq.BadRequestError as exc:
            # Groq occasionally rejects a malformed tool-call JSON from the model.
            if "tool_use_failed" in str(exc) and attempt < max_attempts - 1:
                error = exc
                print(f"Attempt {attempts} hit tool_use_failed, retrying {missing}...", flush=True)
                continue
            raise RuntimeError(
                "Groq rejected the request. Check the model name, the request size and the tool "
                f"schemas. Provider error: {exc}"
            ) from exc
        except Exception as exc:  # the graph raises for a lot of reasons, keep them readable
            raise RuntimeError(f"Job Copilot run failed: {exc}") from exc

    missing = workspace.missing_stage()
    if missing is not None:
        raise RuntimeError(f"The run stopped at {missing}. {error or ''} Last reply: {reply}".strip())

    if workspace.profile is None or workspace.gaps is None:
        raise RuntimeError("The run reached an inconsistent state: a stage is empty.")

    return JobCopilotResult(
        profile=workspace.profile,
        matches=list(workspace.matches.values()),
        gaps=workspace.gaps,
        letters=list(workspace.letters.values()),
        trace=workspace.trace,
        run_id=str(uuid.uuid4()),
    )


def run_job_copilot(
    user_input: str | list[str],
    llm: BaseChatModel | None = None,
    max_attempts: int = 5,
) -> JobCopilotResult:
    """Run the pipeline for one case and return the checked result."""
    case, cv_text, jobs = load_case(user_input)
    return run_workspace(case, cv_text, jobs, llm=llm, max_attempts=max_attempts)
