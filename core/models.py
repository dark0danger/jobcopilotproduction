"""Pydantic models for the job hunt pipeline.

The agents fill these in, the stage tools check them, and the final result
checks that the stages agree with each other. A match cannot claim a skill the
profile does not have, a gap cannot be left out of the gap list, and a letter
cannot claim a skill that was not matched for that job.
"""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator

from core.rules import compute_priority, match_score, rank_actions, verdict_for

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CaseInput(BaseModel):
    """One sample case: a CV and the jobs to check it against."""

    case_id: NonEmptyStr = Field(..., description="Name used on the command line")
    cv_path: NonEmptyStr = Field(..., description="CV file, relative to the project root")
    job_ids: list[NonEmptyStr] = Field(..., min_length=1, description="Jobs to match")

    @model_validator(mode="after")
    def validate_unique_jobs(self):
        """A job should not be matched twice in one case."""
        if len(self.job_ids) != len(set(self.job_ids)):
            raise ValueError("job_ids must not contain duplicates.")
        return self


class JobPosting(BaseModel):
    """A job description from data/jobs.json."""

    job_id: NonEmptyStr
    title: NonEmptyStr
    company: NonEmptyStr
    text: NonEmptyStr


class SkillEvidence(BaseModel):
    """A skill the CV shows, with the line that proves it."""

    skill: NonEmptyStr = Field(..., description="Skill name, lowercase")
    quote: NonEmptyStr = Field(..., description="Line copied from the CV")


class CandidateProfile(BaseModel):
    """What the CV reader got out of the CV."""

    name: NonEmptyStr
    headline: str = Field(default="", description="One line about the person")
    years_experience: int = Field(default=0, ge=0, le=60)
    skills: list[SkillEvidence] = Field(..., min_length=1)
    strengths: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_skills(self):
        """The same skill twice would double count in the score."""
        skills = [evidence.skill for evidence in self.skills]
        if len(skills) != len(set(skills)):
            raise ValueError("a skill can only appear once in the profile.")
        return self


class JobRequirement(BaseModel):
    """One thing a job asks for."""

    skill: NonEmptyStr
    must_have: bool = Field(default=True, description="True for a hard requirement")


class JobMatch(BaseModel):
    """One job scored against the profile."""

    job_id: NonEmptyStr
    title: NonEmptyStr
    company: NonEmptyStr
    requirements: list[JobRequirement] = Field(..., min_length=1)
    matched: list[NonEmptyStr] = Field(default_factory=list)
    missing: list[NonEmptyStr] = Field(default_factory=list)
    score: float = Field(..., ge=0, le=100)
    verdict: Literal["strong", "possible", "weak"]
    summary: NonEmptyStr

    @model_validator(mode="after")
    def validate_score(self):
        """Check the score and the verdict against the requirements."""
        required = [requirement.skill for requirement in self.requirements]
        if len(required) != len(set(required)):
            raise ValueError("a requirement can only appear once per job.")

        if set(self.matched) & set(self.missing):
            raise ValueError("a skill cannot be both matched and missing.")
        if set(self.matched) | set(self.missing) != set(required):
            raise ValueError("matched and missing must together cover the requirements.")

        expected = match_score(
            [(requirement.skill, requirement.must_have) for requirement in self.requirements],
            set(self.matched),
        )
        if not math.isclose(self.score, expected, abs_tol=0.05):
            raise ValueError("score does not match the requirement weights.")
        if self.verdict != verdict_for(expected):
            raise ValueError("verdict does not match the score.")
        return self


class GapAction(BaseModel):
    """One thing to do about a missing skill."""

    action_id: NonEmptyStr
    skill: NonEmptyStr
    description: NonEmptyStr
    impact: int = Field(..., ge=1, le=5)
    effort: int = Field(..., ge=1, le=5)
    demand: int = Field(..., ge=1, description="Number of jobs that miss this skill")
    priority_score: float = Field(..., ge=0)
    related_job_ids: list[NonEmptyStr] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_priority(self):
        """Priority is calculated in code, so the stored number has to match."""
        if len(self.related_job_ids) != len(set(self.related_job_ids)):
            raise ValueError("related_job_ids must not contain duplicates.")
        if self.demand != len(self.related_job_ids):
            raise ValueError("demand must equal the number of related jobs.")
        expected = compute_priority(self.impact, self.demand, self.effort)
        if not math.isclose(self.priority_score, expected, abs_tol=0.005):
            raise ValueError("priority_score does not match impact * demand / effort.")
        return self


class CoverLetter(BaseModel):
    """A short letter for one job."""

    job_id: NonEmptyStr
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=80)]
    claims: list[NonEmptyStr] = Field(default_factory=list)

    @field_validator("claims")
    @classmethod
    def validate_unique_claims(cls, value: list[str]) -> list[str]:
        """Repeating a skill in the claims list adds nothing."""
        if len(value) != len(set(value)):
            raise ValueError("claims must not repeat a skill.")
        return value


class AgentStepTrace(BaseModel):
    """One stage event that the tools confirmed."""

    speaker: NonEmptyStr
    step_type: Literal["tool", "reasoning"]
    content: NonEmptyStr


class JobCopilotResult(BaseModel):
    """The whole run, checked across stages."""

    profile: CandidateProfile
    matches: list[JobMatch] = Field(..., min_length=1)
    gaps: list[GapAction] = Field(default_factory=list)
    letters: list[CoverLetter] = Field(default_factory=list)
    trace: list[AgentStepTrace] = Field(default_factory=list)
    run_id: str | None = None

    @model_validator(mode="after")
    def validate_result_consistency(self):
        """Make the four stages agree before the report is written."""
        job_ids = [match.job_id for match in self.matches]
        if len(job_ids) != len(set(job_ids)):
            raise ValueError("duplicate job IDs in matches.")

        letter_ids = [letter.job_id for letter in self.letters]
        if len(letter_ids) != len(set(letter_ids)):
            raise ValueError("duplicate job IDs in letters.")
        if set(letter_ids) != set(job_ids):
            raise ValueError("there must be one letter for every matched job.")

        match_by_id = {match.job_id: match for match in self.matches}
        profile_skills = {evidence.skill for evidence in self.profile.skills}
        for match in self.matches:
            ghost = set(match.matched) - profile_skills
            if ghost:
                raise ValueError(
                    f"match for {match.job_id} claims skills not in profile: {sorted(ghost)}"
                )
            wrongly_missing = set(match.missing) & profile_skills
            if wrongly_missing:
                raise ValueError(
                    f"match for {match.job_id} marks profile skills as missing: {sorted(wrongly_missing)}"
                )

        for letter in self.letters:
            match = match_by_id[letter.job_id]
            unproven = set(letter.claims) - set(match.matched)
            if unproven:
                raise ValueError(
                    f"letter for {letter.job_id} claims skills that are not matched: {sorted(unproven)}"
                )
            if match.matched and not letter.claims:
                raise ValueError(f"letter for {letter.job_id} claims no skill although the job matches some.")

        missing = {skill for match in self.matches for skill in match.missing}
        gap_skills = [gap.skill for gap in self.gaps]
        if len(gap_skills) != len(set(gap_skills)):
            raise ValueError("duplicate skills in gaps.")
        if set(gap_skills) != missing:
            raise ValueError(
                f"gaps must cover every missing skill. missing={sorted(missing)} "
                f"gaps={sorted(gap_skills)}"
            )

        for gap in self.gaps:
            expected_jobs = sorted(match.job_id for match in self.matches if gap.skill in match.missing)
            if sorted(gap.related_job_ids) != expected_jobs:
                raise ValueError(f"gap {gap.skill} does not list the jobs that miss it.")
            if gap.demand != len(expected_jobs):
                raise ValueError(f"gap {gap.skill} has the wrong demand.")

        if self.gaps != rank_actions(self.gaps):
            raise ValueError("gaps must be ranked by priority.")
        return self
