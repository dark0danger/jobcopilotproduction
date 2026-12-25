"""The shared workspace and the submit tools for the four stages.

The agents propose, these tools check the proposal, calculate what can be
calculated, and save the stage in one go. A rejected submission saves nothing,
so a half written stage never reaches the report.
"""

import json

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

from core.models import (
    AgentStepTrace,
    CandidateProfile,
    CaseInput,
    CoverLetter,
    GapAction,
    JobMatch,
    JobPosting,
    JobRequirement,
    SkillEvidence,
)
from core.rules import (
    canonical_skill,
    compute_priority,
    find_quote,
    match_score,
    mentions,
    rank_actions,
    verdict_for,
)

MIN_LETTER_CHARS = 80


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class SkillDraft(BaseModel):
    """What the agent thinks it saw in the CV."""

    skill: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1, description="Line copied from the CV")


class RequirementDraft(BaseModel):
    """One requirement the agent read in a job."""

    skill: str = Field(..., min_length=1)
    must_have: bool = Field(default=True)


class GapDraft(BaseModel):
    """One action the agent suggests for a missing skill."""

    skill: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    impact: int = Field(..., ge=1, le=5)
    effort: int = Field(..., ge=1, le=5)


class LetterDraft(BaseModel):
    """One letter the agent wrote."""

    job_id: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    claims: list[str] = Field(default_factory=list)


class Workspace:
    """What each stage saved. None means the stage has not finished."""

    def __init__(self, case: CaseInput, cv_text: str, jobs: dict[str, JobPosting]):
        self.case = case
        self.cv_text = cv_text
        self.jobs = jobs
        self.profile: CandidateProfile | None = None
        self.matches: dict[str, JobMatch] = {}
        self.gaps: list[GapAction] | None = None
        self.letters: dict[str, CoverLetter] = {}
        self.trace: list[AgentStepTrace] = []

    def missing_jobs(self) -> list[str]:
        """Jobs that have no match yet."""
        return [job_id for job_id in self.jobs if job_id not in self.matches]

    def missing_stage(self) -> str | None:
        """The first stage that still has work left."""
        if self.profile is None:
            return "profile_agent"
        if self.missing_jobs():
            return "match_agent"
        if self.gaps is None:
            return "gap_agent"
        if set(self.jobs) - set(self.letters):
            return "letter_agent"
        return None

    def log(self, speaker: str, content: str) -> str:
        """Record a stage result the tools confirmed, not the model's reasoning."""
        self.trace.append(AgentStepTrace(speaker=speaker, step_type="tool", content=content))
        print(f"[{speaker}] {content}", flush=True)
        return content

    def reset_after(self, stage: str) -> None:
        """A changed earlier stage makes the later ones stale."""
        if stage == "profile":
            self.matches.clear()
        if stage in ("profile", "match"):
            self.gaps = None
        self.letters.clear()


def create_stage_tools(workspace: Workspace) -> dict:
    """Build the submit and read tools for this run's workspace."""

    @tool
    def submit_profile(
        name: str,
        headline: str,
        years_experience: int,
        skills: list[SkillDraft],
        strengths: list[str],
    ) -> str:
        """Save the CV profile. Every skill needs a quote copied from the CV.

        skills: [{"skill": "python", "quote": "line from the CV"}]
        """
        if not skills:
            return "ERROR: no profile was saved. Send at least one skill."

        prepared: dict[str, SkillEvidence] = {}
        errors: list[str] = []

        for draft in skills:
            quote = find_quote(draft.quote, workspace.cv_text)
            if quote is None:
                errors.append(f"the quote for {draft.skill!r} is not in the CV")
                continue
            try:
                skill = canonical_skill(draft.skill)
            except ValueError:
                errors.append("a skill label was empty")
                continue
            if not (mentions(quote, draft.skill) or mentions(quote, skill)):
                errors.append(f"the quote for {skill!r} does not mention it")
                continue
            prepared.setdefault(skill, SkillEvidence(skill=skill, quote=quote))

        if errors:
            return "ERROR: no profile was saved. " + "; ".join(errors)

        try:
            workspace.profile = CandidateProfile(
                name=name,
                headline=headline,
                years_experience=years_experience,
                skills=list(prepared.values()),
                strengths=[item.strip() for item in strengths if item.strip()],
            )
        except ValidationError as error:
            return f"ERROR: no profile was saved. {error.errors()[0]['msg']}"
        workspace.reset_after("profile")
        return workspace.log("profile_agent", f"Saved a profile with {len(prepared)} skills.")

    @tool
    def get_profile() -> str:
        """Read the saved profile."""
        if workspace.profile is None:
            return "ERROR: the profile has not been saved yet."
        return _dump(workspace.profile.model_dump())

    @tool
    def submit_match(job_id: str, requirements: list[RequirementDraft], summary: str) -> str:
        """Save the requirements of one job. Python computes the score.

        Only requirements that appear in the job text are accepted. Do not write
        a score in the summary, the score is calculated here.
        """
        if workspace.profile is None:
            return "ERROR: no match was saved. Save the profile first."

        job = workspace.jobs.get(job_id.strip())
        if job is None:
            return f"ERROR: unknown job ID {job_id!r}. Use list_jobs to see the IDs."
        if not requirements:
            return f"ERROR: no match was saved for {job_id}. Send at least one requirement."

        prepared: dict[str, JobRequirement] = {}
        errors: list[str] = []

        for draft in requirements:
            try:
                skill = canonical_skill(draft.skill)
            except ValueError:
                errors.append("a requirement had an empty skill")
                continue
            if skill in prepared:
                continue
            if not (mentions(job.text, draft.skill) or mentions(job.text, skill)):
                errors.append(f"the job text does not mention {skill!r}")
                continue
            prepared[skill] = JobRequirement(skill=skill, must_have=bool(draft.must_have))

        if errors:
            return f"ERROR: no match was saved for {job_id}. " + "; ".join(errors)
        if not summary.strip():
            return f"ERROR: no match was saved for {job_id}. The summary is empty."

        profile_skills = {evidence.skill for evidence in workspace.profile.skills}
        matched = [skill for skill in prepared if skill in profile_skills]
        missing = [skill for skill in prepared if skill not in profile_skills]
        score = match_score(
            [(requirement.skill, requirement.must_have) for requirement in prepared.values()],
            set(matched),
        )

        try:
            workspace.matches[job.job_id] = JobMatch(
                job_id=job.job_id,
                title=job.title,
                company=job.company,
                requirements=list(prepared.values()),
                matched=matched,
                missing=missing,
                score=score,
                verdict=verdict_for(score),
                summary=summary.strip(),
            )
        except ValidationError as error:
            return f"ERROR: no match was saved for {job_id}. {error.errors()[0]['msg']}"
        workspace.reset_after("match")
        workspace.log(
            "match_agent",
            f"{job.job_id}: {score} ({verdict_for(score)}), missing {missing or 'nothing'}.",
        )
        return _dump(
            {
                "saved": True,
                "job_id": job.job_id,
                "score": score,
                "verdict": verdict_for(score),
                "matched": matched,
                "missing": missing,
            }
        )

    @tool
    def get_matches() -> str:
        """Read the saved matches, including the score and the missing skills."""
        if workspace.profile is None:
            return "ERROR: the profile has not been saved yet."
        missing = workspace.missing_jobs()
        if missing:
            return f"ERROR: the matching stage is incomplete. No match yet for: {missing}"
        return _dump([match.model_dump() for match in workspace.matches.values()])

    @tool
    def submit_gaps(actions: list[GapDraft]) -> str:
        """Save one action for every missing skill. Python computes demand and priority.

        An empty list is only valid when no skill is missing.
        """
        missing = workspace.missing_jobs()
        if missing:
            return f"ERROR: no actions were saved. The matching stage is incomplete: {missing}"

        missing_by_skill: dict[str, list[str]] = {}
        for match in workspace.matches.values():
            for skill in match.missing:
                missing_by_skill.setdefault(skill, []).append(match.job_id)

        if not actions:
            if missing_by_skill:
                return (
                    "ERROR: no actions were saved. These skills are missing from at least one job: "
                    f"{sorted(missing_by_skill)}"
                )
            workspace.gaps = []
            return workspace.log("gap_agent", "Saved 0 actions, every requirement is covered.")

        prepared: dict[str, GapAction] = {}
        errors: list[str] = []

        for draft in actions:
            try:
                skill = canonical_skill(draft.skill)
            except ValueError:
                errors.append("an action had an empty skill")
                continue
            if skill not in missing_by_skill:
                errors.append(f"{skill!r} is not missing from any job")
                continue
            if skill in prepared:
                errors.append(f"duplicate action for {skill!r}")
                continue
            if not draft.description.strip():
                errors.append(f"the action for {skill!r} has no description")
                continue

            job_ids = sorted(missing_by_skill[skill])
            try:
                prepared[skill] = GapAction(
                    action_id=f"GAP-{len(prepared) + 1:03d}",
                    skill=skill,
                    description=draft.description.strip(),
                    impact=draft.impact,
                    effort=draft.effort,
                    demand=len(job_ids),
                    priority_score=compute_priority(draft.impact, len(job_ids), draft.effort),
                    related_job_ids=job_ids,
                )
            except (ValidationError, ValueError) as error:
                errors.append(f"the action for {skill!r} is not valid: {error}")
                continue

        uncovered = set(missing_by_skill) - set(prepared)
        if uncovered:
            errors.append(f"missing skills with no action: {sorted(uncovered)}")
        if errors:
            return "ERROR: no actions were saved. " + "; ".join(errors)

        ranked = rank_actions(list(prepared.values()))
        workspace.gaps = [
            action.model_copy(update={"action_id": f"GAP-{index:03d}"})
            for index, action in enumerate(ranked, start=1)
        ]
        return workspace.log("gap_agent", f"Saved {len(workspace.gaps)} actions, ranked by priority.")

    @tool
    def submit_letters(letters: list[LetterDraft]) -> str:
        """Save one letter per job. A claim has to be a skill matched for that job."""
        missing = workspace.missing_jobs()
        if missing:
            return f"ERROR: no letters were saved. The matching stage is incomplete: {missing}"
        if not letters:
            return "ERROR: no letters were saved. Send one letter per job."

        prepared: dict[str, CoverLetter] = {}
        errors: list[str] = []

        for draft in letters:
            job_id = draft.job_id.strip()
            match = workspace.matches.get(job_id)
            if match is None:
                errors.append(f"unknown job ID {job_id!r}")
                continue
            if job_id in prepared:
                errors.append(f"duplicate letter for {job_id}")
                continue
            if len(draft.body.strip()) < MIN_LETTER_CHARS:
                errors.append(f"the letter for {job_id} is shorter than {MIN_LETTER_CHARS} characters")
                continue

            claims: list[str] = []
            for claim in draft.claims:
                try:
                    skill = canonical_skill(claim)
                except ValueError:
                    errors.append(f"the letter for {job_id} has an empty claim")
                    continue
                if skill not in match.matched:
                    errors.append(f"the letter for {job_id} claims {skill!r}, which is not matched for that job")
                    continue
                if skill not in claims:
                    claims.append(skill)

            if match.matched and not claims:
                errors.append(f"the letter for {job_id} claims no matched skill")
                continue

            try:
                prepared[job_id] = CoverLetter(job_id=job_id, body=draft.body.strip(), claims=claims)
            except ValidationError as error:
                errors.append(f"the letter for {job_id} is not valid: {error.errors()[0]['msg']}")
                continue

        uncovered = set(workspace.matches) - set(prepared)
        if uncovered:
            errors.append(f"jobs with no letter: {sorted(uncovered)}")
        if errors:
            return "ERROR: no letters were saved. " + "; ".join(errors)

        workspace.letters = prepared
        return workspace.log("letter_agent", f"Saved {len(prepared)} letters.")

    tools = (submit_profile, get_profile, submit_match, get_matches, submit_gaps, submit_letters)
    return {stage_tool.name: stage_tool for stage_tool in tools}
