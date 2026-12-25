"""The four specialist agents.

Each one has a narrow job, its own tools and a prompt that says what it may
not do. The numbers are never theirs to decide.
"""

# pyrefly: ignore[missing-import]
import groq
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware
from langchain_core.language_models.chat_models import BaseChatModel

from agents.stage_tools import Workspace, create_stage_tools
from agents.tools import create_case_tools
from core.models import JobPosting

RULES = (
    "Use only what your tools return. Never invent a skill, a quote, a score or a number. "
    "If a tool answers with ERROR, fix the input and call it again. "
    "Saving the same result twice is safe. "
    "Do not say a stage is done unless its submit tool confirmed it. "
    "When it is saved, reply with one short sentence."
)

PROFILE_PROMPT = (
    "You are the CV reader. Call read_cv once. Pick the skills the CV really shows; "
    "find_skills gives you the ones from the fixed list. "
    "Then call submit_profile once with name, headline, years_experience, strengths and one "
    "entry per skill. The quote has to be copied from the CV as one continuous piece of a line, "
    "with no ellipsis and no tidying up, and it has to contain the skill. "
    "years_experience is a whole number; use 0 when the CV does not say."
)

MATCH_PROMPT = (
    "You are the job matcher. Call list_jobs, then for each job call read_job and submit_match "
    "before you move to the next one. "
    "requirements are the skills the posting asks for, using the posting's own words. "
    "Set must_have to false when the posting says the skill is a plus or nice to have. "
    "The summary is one sentence about the fit. Never write a score, Python calculates it."
)

GAP_PROMPT = (
    "You are the gap planner. Call get_matches, then call submit_gaps once with one action for "
    "every skill that is missing from at least one job, and nothing else. "
    "impact and effort are whole numbers from 1 to 5, relative to each other: impact is how much "
    "the skill is worth for these jobs, effort is how much work it takes to show it. "
    "Do not compute a priority, Python does that."
)

LETTER_PROMPT = (
    "You are the letter writer. Call get_matches and get_profile, and read_job if you need the "
    "detail. Then call submit_letters once with one short letter per job. "
    "claims are the matched skills you lean on in that letter, and only matched ones. "
    "Write in plain first person, no placeholders, no invented employers or dates."
)


def create_workers(
    llm: BaseChatModel,
    workspace: Workspace,
    jobs: dict[str, JobPosting],
) -> list:
    """Build the four agents for one run."""

    read_cv, list_jobs, read_job, find_skills = create_case_tools(workspace.cv_text, jobs)
    stage = create_stage_tools(workspace)

    def agent(name: str, tools: list, prompt: str):
        # Free-tier rate limits happen often; ChatGroq handles short retries first.
        retry = ModelRetryMiddleware(
            max_retries=2,
            retry_on=(groq.RateLimitError,),
            initial_delay=15.0,
            on_failure="error",
        )
        return create_agent(
            model=llm,
            tools=tools,
            name=name,
            system_prompt=f"{prompt} {RULES}",
            middleware=[retry],
        )

    return [
        agent(
            "profile_agent",
            [read_cv, find_skills, stage["submit_profile"]],
            PROFILE_PROMPT,
        ),
        agent(
            "match_agent",
            [list_jobs, read_job, stage["get_profile"], stage["submit_match"]],
            MATCH_PROMPT,
        ),
        agent(
            "gap_agent",
            [stage["get_matches"], stage["submit_gaps"]],
            GAP_PROMPT,
        ),
        agent(
            "letter_agent",
            [read_job, stage["get_profile"], stage["get_matches"], stage["submit_letters"]],
            LETTER_PROMPT,
        ),
    ]
