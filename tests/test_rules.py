"""Tests for the deterministic rules."""

import pytest

from core.rules import (
    canonical_skill,
    compute_priority,
    extract_skills,
    find_quote,
    match_score,
    mentions,
    rank_actions,
    verdict_for,
)


def test_extract_skills_uses_the_fixed_list():
    text = "Python, LangGraph and PostgreSQL. We also run Docker on AWS."
    assert extract_skills(text) == ["python", "docker", "aws", "postgresql", "langgraph"]


def test_extract_skills_does_not_match_inside_a_word():
    assert extract_skills("We use PostgreSQL daily.") == ["postgresql"]
    assert extract_skills("Nothing here.") == []
    assert extract_skills("") == []


def test_mentions_accepts_aliases_and_spacing():
    assert mentions("Kubernetes is a plus", "kubernetes")
    assert mentions("we run k8s in production", "kubernetes")
    assert mentions("Scikit  Learn models", "scikit-learn")
    assert not mentions("Docker everywhere", "kubernetes")


def test_canonical_skill_maps_aliases():
    assert canonical_skill("K8s") == "kubernetes"
    assert canonical_skill("Postgres") == "postgresql"
    assert canonical_skill("  Machine   Learning ") == "machine learning"
    assert canonical_skill("C++") == "c++"
    with pytest.raises(ValueError):
        canonical_skill("   ")


def test_match_score_weights_must_haves():
    requirements = [("python", True), ("kubernetes", False)]
    assert match_score(requirements, {"python"}) == 66.7
    assert match_score(requirements, {"python", "kubernetes"}) == 100.0
    assert match_score(requirements, set()) == 0.0
    with pytest.raises(ValueError):
        match_score([], set())


def test_verdict_buckets():
    assert verdict_for(88.9) == "strong"
    assert verdict_for(75.0) == "strong"
    assert verdict_for(63.2) == "possible"
    assert verdict_for(50.0) == "possible"
    assert verdict_for(49.9) == "weak"


def test_compute_priority_and_its_checks():
    assert compute_priority(5, 2, 4) == 2.5
    assert compute_priority(4, 1, 3) == 1.33
    for impact, demand, effort in ((9, 1, 2), (3, 0, 2), (3, 1, 0), (True, 1, 2)):
        with pytest.raises(ValueError):
            compute_priority(impact, demand, effort)


def test_rank_actions_orders_by_priority():
    class Action:
        def __init__(self, name, priority, demand, impact):
            self.name, self.priority_score, self.demand, self.impact = name, priority, demand, impact

    actions = [Action("a", 1.0, 1, 4), Action("b", 3.3, 2, 5), Action("c", 2.5, 2, 5)]
    assert [action.name for action in rank_actions(actions)] == ["b", "c", "a"]


def test_find_quote_ignores_case_and_spacing():
    text = "Built a document assistant on LangGraph and a vector store"
    assert find_quote("document assistant on langgraph", text) == "document assistant on LangGraph"
    assert find_quote("Python and SQL", "python   and sql for services") == "python   and sql"
    assert find_quote("not in the cv", text) is None


def test_find_quote_checks_word_boundaries():
    assert find_quote("sql", "PostgreSQL in production") is None
    assert find_quote("java", "JavaScript apps") is None
    assert find_quote("git", "digital products") is None
    assert find_quote("PostgreSQL", "PostgreSQL in production") == "PostgreSQL"
    assert find_quote("C++", "We use C++ daily") == "C++"


def test_mentions_does_not_confuse_c_with_cpp():
    assert not mentions("We use C++ daily", "c")
    assert not mentions("Built on C#", "c")
    assert mentions("We use C++ daily", "c++")
    assert mentions("Python+SQL stack", "python")
