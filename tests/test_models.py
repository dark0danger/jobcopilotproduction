"""Tests for the schemas and the checks that run across stages."""

import pytest
from pydantic import ValidationError

from core.models import (
    CandidateProfile,
    CoverLetter,
    GapAction,
    JobCopilotResult,
    JobMatch,
    JobRequirement,
    SkillEvidence,
)

LETTER = (
    "Dear team, I am applying for this role. I work with python every day and I like small "
    "teams that ship."
)


def _profile() -> CandidateProfile:
    return CandidateProfile(
        name="Omar Khaled",
        headline="AI Engineer",
        years_experience=4,
        skills=[
            SkillEvidence(skill="python", quote="Python and SQL for services"),
            SkillEvidence(skill="docker", quote="Docker for packaging"),
        ],
    )


def _match() -> JobMatch:
    return JobMatch(
        job_id="JOB-001",
        title="ML Engineer",
        company="Northwind Labs",
        requirements=[
            JobRequirement(skill="python", must_have=True),
            JobRequirement(skill="kubernetes", must_have=True),
            JobRequirement(skill="terraform", must_have=False),
        ],
        matched=["python"],
        missing=["kubernetes", "terraform"],
        score=40.0,
        verdict="weak",
        summary="The stack is close but the infrastructure is missing.",
    )


def _gaps() -> list[GapAction]:
    return [
        GapAction(
            action_id="GAP-001",
            skill="kubernetes",
            description="Run a small service on a cluster.",
            impact=4,
            effort=2,
            demand=1,
            priority_score=2.0,
            related_job_ids=["JOB-001"],
        ),
        GapAction(
            action_id="GAP-002",
            skill="terraform",
            description="Write one module.",
            impact=3,
            effort=3,
            demand=1,
            priority_score=1.0,
            related_job_ids=["JOB-001"],
        ),
    ]


def _result() -> JobCopilotResult:
    return JobCopilotResult(
        profile=_profile(),
        matches=[_match()],
        gaps=_gaps(),
        letters=[CoverLetter(job_id="JOB-001", body=LETTER, claims=["python"])],
    )


def test_profile_rejects_a_skill_twice():
    with pytest.raises(ValidationError, match="once"):
        CandidateProfile(
            name="Omar",
            skills=[
                SkillEvidence(skill="python", quote="Python"),
                SkillEvidence(skill="python", quote="Python again"),
            ],
        )


def test_match_score_must_come_from_the_weights():
    data = _match().model_dump()
    data["score"] = 99.0
    with pytest.raises(ValidationError, match="score does not match"):
        JobMatch(**data)


def test_match_verdict_must_match_the_score():
    data = _match().model_dump()
    data["verdict"] = "strong"
    with pytest.raises(ValidationError, match="verdict"):
        JobMatch(**data)


def test_match_must_split_the_requirements():
    data = _match().model_dump()
    data["missing"] = ["kubernetes"]
    with pytest.raises(ValidationError, match="cover the requirements"):
        JobMatch(**data)


def test_gap_priority_is_checked():
    data = _gaps()[0].model_dump()
    data["priority_score"] = 50.0
    with pytest.raises(ValidationError, match="priority_score"):
        GapAction(**data)


def test_short_letter_is_rejected():
    with pytest.raises(ValidationError):
        CoverLetter(job_id="JOB-001", body="Too short.", claims=["python"])


def test_a_full_result_is_accepted():
    result = _result()
    assert result.gaps[0].skill == "kubernetes"


def test_gaps_must_cover_every_missing_skill():
    with pytest.raises(ValidationError, match="cover every missing skill"):
        JobCopilotResult(
            profile=_profile(),
            matches=[_match()],
            gaps=[_gaps()[0]],
            letters=[CoverLetter(job_id="JOB-001", body=LETTER, claims=["python"])],
        )


def test_gaps_must_be_ranked():
    with pytest.raises(ValidationError, match="ranked"):
        JobCopilotResult(
            profile=_profile(),
            matches=[_match()],
            gaps=list(reversed(_gaps())),
            letters=[CoverLetter(job_id="JOB-001", body=LETTER, claims=["python"])],
        )


def test_letter_cannot_claim_an_unmatched_skill():
    with pytest.raises(ValidationError, match="not matched"):
        JobCopilotResult(
            profile=_profile(),
            matches=[_match()],
            gaps=_gaps(),
            letters=[CoverLetter(job_id="JOB-001", body=LETTER, claims=["kubernetes"])],
        )


def test_every_job_needs_a_letter():
    with pytest.raises(ValidationError, match="one letter for every matched job"):
        JobCopilotResult(profile=_profile(), matches=[_match()], gaps=_gaps(), letters=[])


def test_match_verdict_checks_the_real_score():
    with pytest.raises(ValidationError, match="verdict"):
        JobMatch(
            job_id="JOB-001",
            title="ML Engineer",
            company="Northwind Labs",
            requirements=[
                JobRequirement(skill="python", must_have=True),
                JobRequirement(skill="sql", must_have=True),
                JobRequirement(skill="docker", must_have=True),
                JobRequirement(skill="aws", must_have=True),
            ],
            matched=["python", "sql", "docker"],
            missing=["aws"],
            score=74.96,
            verdict="possible",
            summary="Close to strong.",
        )


def test_blank_letter_is_rejected():
    with pytest.raises(ValidationError):
        CoverLetter(job_id="JOB-001", body=" " * 90, claims=["python"])


def test_match_cannot_claim_a_skill_outside_the_profile():
    match = _match().model_copy(
        update={
            "matched": ["python", "kubernetes"],
            "missing": ["terraform"],
            "score": 80.0,
            "verdict": "strong",
        }
    )
    with pytest.raises(ValidationError, match="not in profile"):
        JobCopilotResult(
            profile=_profile(),
            matches=[match],
            gaps=[_gaps()[1]],
            letters=[CoverLetter(job_id="JOB-001", body=LETTER, claims=["python"])],
        )


def test_match_cannot_mark_a_profile_skill_missing():
    match = _match().model_copy(
        update={
            "requirements": [
                JobRequirement(skill="python", must_have=True),
                JobRequirement(skill="docker", must_have=True),
            ],
            "matched": ["python"],
            "missing": ["docker"],
            "score": 50.0,
            "verdict": "possible",
        }
    )
    gap = GapAction(
        action_id="GAP-001",
        skill="docker",
        description="Use containers more.",
        impact=3,
        effort=2,
        demand=1,
        priority_score=1.5,
        related_job_ids=["JOB-001"],
    )
    with pytest.raises(ValidationError, match="profile skills as missing"):
        JobCopilotResult(
            profile=_profile(),
            matches=[match],
            gaps=[gap],
            letters=[CoverLetter(job_id="JOB-001", body=LETTER, claims=["python"])],
        )
