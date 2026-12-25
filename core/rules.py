"""Deterministic rules for the job hunt.

The agents read text and propose. The numbers come from here. Skill spotting,
match scores, gap priorities and quote checks are plain Python, so a test can
run them in milliseconds and the model cannot invent a score.
"""

import math
import re

MUST_HAVE_WEIGHT = 2.0
NICE_TO_HAVE_WEIGHT = 1.0

STRONG_SCORE = 75.0
POSSIBLE_SCORE = 50.0

# Skills we can spot in a text without a model. Add your own here, the first
# name is the label the rest of the pipeline uses.
SKILL_ALIASES = {
    "python": ("python",),
    "sql": ("sql",),
    "fastapi": ("fastapi", "fast api"),
    "flask": ("flask",),
    "django": ("django",),
    "docker": ("docker", "containerization"),
    "kubernetes": ("kubernetes", "k8s"),
    "aws": ("aws", "amazon web services"),
    "gcp": ("gcp", "google cloud"),
    "azure": ("azure",),
    "terraform": ("terraform",),
    "git": ("git",),
    "github actions": ("github actions",),
    "ci/cd": ("ci/cd", "cicd", "continuous integration"),
    "linux": ("linux",),
    "postgresql": ("postgresql", "postgres"),
    "redis": ("redis",),
    "mongodb": ("mongodb", "mongo"),
    "spark": ("spark", "pyspark"),
    "airflow": ("airflow",),
    "kafka": ("kafka",),
    "pandas": ("pandas",),
    "numpy": ("numpy",),
    "pytorch": ("pytorch",),
    "tensorflow": ("tensorflow",),
    "scikit-learn": ("scikit-learn", "sklearn", "scikit learn"),
    "langchain": ("langchain",),
    "langgraph": ("langgraph",),
    "llamaindex": ("llamaindex", "llama index"),
    "rag": ("rag", "retrieval augmented generation"),
    "machine learning": ("machine learning",),
    "nlp": ("nlp", "natural language processing"),
    "streamlit": ("streamlit",),
    "react": ("react",),
    "typescript": ("typescript",),
    "javascript": ("javascript",),
    "node": ("node.js", "nodejs"),
    "java": ("java",),
    "tableau": ("tableau",),
    "power bi": ("power bi", "powerbi"),
}


def _alias_pattern(alias: str) -> str:
    """Regex for one alias: whole words, spaces and hyphens are interchangeable."""
    words = [re.escape(word) for word in alias.split()]
    return r"(?<![a-z0-9])" + r"[\s\-_/]*".join(words) + r"(?![a-z0-9])"


SKILL_PATTERNS = {
    skill: re.compile("|".join(_alias_pattern(alias) for alias in aliases), re.IGNORECASE)
    for skill, aliases in SKILL_ALIASES.items()
}


def extract_skills(text: str) -> list[str]:
    """Skills mentioned in a text, in the order of the skill list."""
    if not isinstance(text, str) or not text.strip():
        return []
    return [skill for skill, pattern in SKILL_PATTERNS.items() if pattern.search(text)]


def mentions(text: str, label: str) -> bool:
    """True when the text mentions this label, ignoring case and spacing.

    Aliases count, so a quote that says k8s still proves kubernetes.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    if not isinstance(label, str) or not label.strip():
        return False
    try:
        pattern = SKILL_PATTERNS.get(canonical_skill(label))
    except ValueError:
        return False
    if pattern is None:
        pattern = re.compile(_alias_pattern(" ".join(label.split())), re.IGNORECASE)
    return pattern.search(text) is not None


def canonical_skill(label: str) -> str:
    """Clean a submitted skill label, and map aliases onto the skill list."""
    text = " ".join((label or "").strip().lower().split())
    if not text:
        raise ValueError("a skill label cannot be empty.")
    for skill, pattern in SKILL_PATTERNS.items():
        if pattern.fullmatch(text):
            return skill
    cleaned = re.sub(r"[^a-z0-9+#./ -]", "", text).strip()
    return cleaned or text


def find_quote(quote: str, text: str) -> str | None:
    """Return the original text for a quote, ignoring case and extra spaces."""
    if not isinstance(quote, str) or not isinstance(text, str):
        return None
    wanted = quote.strip(" \"'.…“”")
    if not wanted:
        return None
    pattern = r"\s+".join(re.escape(word) for word in wanted.split())
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return match.group(0) if match else None


def match_score(requirements, profile_skills) -> float:
    """Weighted share of the requirements the profile covers, from 0 to 100.

    A must-have requirement counts twice, so a missing must-have hurts more
    than a missing nice-to-have. This is the only place the score is computed.
    """
    total = 0.0
    hit = 0.0
    for skill, must_have in requirements:
        weight = MUST_HAVE_WEIGHT if must_have else NICE_TO_HAVE_WEIGHT
        total += weight
        if skill in profile_skills:
            hit += weight
    if total <= 0:
        raise ValueError("a job needs at least one requirement to be scored.")
    return round(100.0 * hit / total, 1)


def verdict_for(score: float) -> str:
    """Three plain buckets, so the report does not depend on the model's mood."""
    if score >= STRONG_SCORE:
        return "strong"
    if score >= POSSIBLE_SCORE:
        return "possible"
    return "weak"


def compute_priority(impact: int, demand: int, effort: int) -> float:
    """Impact x demand / effort, with the same range checks the models use.

    Demand is the number of jobs that miss the skill, and it comes from the
    matches, not from the agent.
    """
    for name, value, high in (("Impact", impact, 5), ("Demand", demand, None), ("Effort", effort, 5)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer.")
        if value < 1 or (high is not None and value > high):
            raise ValueError(f"{name} is out of range.")
    return round((impact * demand) / effort, 2)


def rank_actions(actions) -> list:
    """Order gap actions by priority, then demand, then impact."""
    return sorted(actions, key=lambda action: (action.priority_score, action.demand, action.impact), reverse=True)


def is_finite(value: float) -> bool:
    """NaN and infinity cannot be ranked or printed, so the models reject them."""
    return isinstance(value, (int, float)) and math.isfinite(float(value))
