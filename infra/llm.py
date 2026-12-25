"""Model setup, plus the scripted model used by --demo and the tests.

`get_llm` returns a Groq chat model. `ScriptedChatModel` walks the same graph
and calls the same tools without a provider, so a run can be shown and tested
with no key. The script is built from the real files, not from fixed strings.
"""

import json
import os
import re
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from core.rules import extract_skills, mentions
from infra.config import Settings, get_settings

# The stage each submit tool belongs to, in the order the supervisor walks them.
STAGES = (
    ("profile_agent", "submit_profile"),
    ("match_agent", "submit_match"),
    ("gap_agent", "submit_gaps"),
    ("letter_agent", "submit_letters"),
)

# Effort the demo script assumes for a skill. A real run leaves this to the model.
DEMO_EFFORT = {
    "kubernetes": 4,
    "terraform": 3,
    "spark": 4,
    "kafka": 4,
    "airflow": 3,
    "java": 3,
    "gcp": 3,
    "azure": 3,
}


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Turn LangSmith tracing on when a key and the flag are both set."""
    cfg = settings or get_settings()
    if not (cfg.langsmith_tracing and cfg.langsmith_api_key):
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    return True


def get_groq_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the Groq chat model."""
    cfg = settings or get_settings()
    if not cfg.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Put it in .env, or run with --demo to use the scripted model."
        )

    # pyrefly: ignore[missing-import]
    from langchain_groq import ChatGroq

    configure_langsmith(cfg)
    kwargs = {
        "api_key": cfg.groq_api_key,
        "model": cfg.groq_model,
        "temperature": cfg.groq_temperature,
        "max_retries": cfg.groq_max_retries,
        "max_tokens": cfg.groq_max_tokens,
    }
    if cfg.groq_reasoning_effort:
        kwargs["reasoning_effort"] = cfg.groq_reasoning_effort
    return ChatGroq(**kwargs)


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """The model a real run uses."""
    return get_groq_llm(settings)


# ---------- scripted model ----------


def _call(name: str, args: dict) -> AIMessage:
    """One tool call, the way a model would ask for it."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex}])


def _results(messages: list[BaseMessage], name: str) -> list[str]:
    """Contents of the tool messages for one tool."""
    return [
        str(message.content)
        for message in messages
        if isinstance(message, ToolMessage) and message.name == name
    ]


def _payloads(messages: list[BaseMessage], name: str) -> list:
    """Parsed JSON from the tool messages for one tool, errors skipped."""
    parsed = []
    for content in _results(messages, name):
        try:
            parsed.append(json.loads(content))
        except (TypeError, ValueError):
            continue
    return parsed


def _since_handoff(messages: list[BaseMessage], agent: str) -> list[BaseMessage]:
    """Only what this agent has seen since the supervisor handed the work over."""
    marker = f"transfer_to_{agent}"
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ToolMessage) and message.name == marker:
            return messages[index + 1:]
    return messages


def _line_for(text: str, skill: str) -> str:
    """The first line of the CV or job that mentions the skill."""
    for line in text.splitlines():
        if mentions(line, skill):
            return line.strip(" -•\t")
    return ""


def _years(text: str) -> int:
    match = re.search(r"(\d{1,2})\+?\s*years", text, re.IGNORECASE)
    return int(match.group(1)) if match else 0


class ScriptedChatModel(BaseChatModel):
    """A model with a fixed script, for --demo and the tests.

    It looks at the tools it was given and at the tool results already in the
    conversation, then returns the next call. The calls are built from the real
    CV and job files, so the run goes through the same graph, the same tools and
    the same validation as a run with a key.
    """

    tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return type(self)(tool_names=[getattr(tool, "name", str(tool)) for tool in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(list(messages)))])

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        if "transfer_to_profile_agent" in self.tool_names:
            return self._supervisor(messages)
        for agent, submit_tool in STAGES:
            if submit_tool in self.tool_names:
                own = _since_handoff(messages, agent)
                return getattr(self, f"_{agent}")(own)
        return AIMessage(content="Nothing to do.")

    def _supervisor(self, messages: list[BaseMessage]) -> AIMessage:
        """Hand over to the four agents in order, once each."""
        for agent, _ in STAGES:
            tool = f"transfer_to_{agent}"
            if tool in self.tool_names and not _results(messages, tool):
                return _call(tool, {})
        return AIMessage(content="All four stages are saved.")

    def _profile_agent(self, messages: list[BaseMessage]) -> AIMessage:
        submitted = _results(messages, "submit_profile")
        if submitted:
            if submitted[-1].startswith("ERROR"):
                return AIMessage(content=submitted[-1])
            return AIMessage(content="Profile saved.")

        cv = _payloads(messages, "read_cv")
        if not cv:
            return _call("read_cv", {})

        text = cv[-1]["cv"]
        skills = []
        for skill in extract_skills(text):
            quote = _line_for(text, skill)
            if quote:
                skills.append({"skill": skill, "quote": quote})
        if not skills:
            return AIMessage(content="The CV does not mention a skill from the list.")

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        strengths = [line for line in lines if line.startswith(("-", "•"))][:3]
        return _call(
            "submit_profile",
            {
                "name": lines[0],
                "headline": lines[1] if len(lines) > 1 else "",
                "years_experience": _years(text),
                "skills": skills,
                "strengths": [line.strip("- •") for line in strengths],
            },
        )

    def _match_agent(self, messages: list[BaseMessage]) -> AIMessage:
        attempts = _results(messages, "submit_match")
        if attempts and attempts[-1].startswith("ERROR"):
            return AIMessage(content=attempts[-1])
        saved = {payload.get("job_id") for payload in _payloads(messages, "submit_match")}
        jobs = _payloads(messages, "list_jobs")
        if not jobs:
            return _call("list_jobs", {})

        for job in jobs[-1]:
            if job["job_id"] in saved:
                continue
            read = [payload for payload in _payloads(messages, "read_job") if payload.get("job_id") == job["job_id"]]
            if not read:
                return _call("read_job", {"job_id": job["job_id"]})

            text = read[-1]["text"]
            requirements = []
            for skill in extract_skills(text):
                line = _line_for(text, skill).lower()
                requirements.append({"skill": skill, "must_have": "plus" not in line and "nice to have" not in line})
            if not requirements:
                return AIMessage(content=f"The posting {job['job_id']} does not name a skill from the list.")

            return _call(
                "submit_match",
                {
                    "job_id": job["job_id"],
                    "requirements": requirements,
                    "summary": f"The posting asks for {len(requirements)} skills; the score comes from their weights.",
                },
            )

        return AIMessage(content="Matches saved.")

    def _gap_agent(self, messages: list[BaseMessage]) -> AIMessage:
        submitted = _results(messages, "submit_gaps")
        if submitted:
            if submitted[-1].startswith("ERROR"):
                return AIMessage(content=submitted[-1])
            return AIMessage(content="Gaps saved.")

        matches = _payloads(messages, "get_matches")
        if not matches:
            return _call("get_matches", {})

        demand: dict[str, int] = {}
        for match in matches[-1]:
            for skill in match["missing"]:
                demand[skill] = demand.get(skill, 0) + 1

        actions = [
            {
                "skill": skill,
                "description": f"Close the {skill} gap with a small project, then add one line about it to the CV.",
                "impact": 5 if count > 1 else 4,
                "effort": DEMO_EFFORT.get(skill, 2),
            }
            for skill, count in demand.items()
        ]
        return _call("submit_gaps", {"actions": actions})

    def _letter_agent(self, messages: list[BaseMessage]) -> AIMessage:
        submitted = _results(messages, "submit_letters")
        if submitted:
            if submitted[-1].startswith("ERROR"):
                return AIMessage(content=submitted[-1])
            return AIMessage(content="Letters saved.")

        matches = _payloads(messages, "get_matches")
        if not matches:
            return _call("get_matches", {})

        profile = _payloads(messages, "get_profile")
        if not profile:
            return _call("get_profile", {})

        name = profile[-1]["name"]
        strengths = profile[-1].get("strengths") or []
        highlight = f"From my CV: {strengths[0]}." if strengths else "I can pick up new tools quickly on real work."
        letters = []
        for match in matches[-1]:
            claims = match["matched"][:4]
            if len(claims) > 1:
                worked = ", ".join(claims[:-1]) + f" and {claims[-1]}"
                skills_line = f"I work with {worked}, and they line up well with what you need here."
            elif claims:
                skills_line = f"I work with {claims[0]}, and it lines up well with what you need here."
            else:
                skills_line = "This stack is newer for me, and I want to build it out with a practical team."
            body = (
                f"Dear {match['company']} team,\n\n"
                f"I am applying for the {match['title']} role. {skills_line} "
                f"{highlight}\n\n"
                f"Best,\n{name}"
            )
            letters.append({"job_id": match["job_id"], "body": body, "claims": claims})
        return _call("submit_letters", {"letters": letters})
