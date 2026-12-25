"""The markdown report, built from a checked result."""

from core.models import JobCopilotResult


def _cell(value: str) -> str:
    """Keep a value from breaking the table layout."""
    return str(value).replace("|", "/").replace("\n", " ").strip()


def to_markdown(result: JobCopilotResult) -> str:
    """Render the profile, the matches, the gaps and the letters."""
    profile = result.profile
    lines = [
        "# Job Copilot report",
        f"Run ID: {result.run_id or 'n/a'}",
        f"CV: {profile.name} ({profile.years_experience} years) - {profile.headline or 'no headline'}",
        "",
        "## Profile",
        f"Skills: {', '.join(evidence.skill for evidence in profile.skills)}",
    ]
    for strength in profile.strengths:
        lines.append(f"- {strength}")
    lines.append("")

    lines.extend(["## Jobs", "| Job | Company | Score | Verdict | Missing |", "|---|---|---|---|---|"])
    for match in result.matches:
        lines.append(
            f"| {_cell(match.title)} ({match.job_id}) | {_cell(match.company)} | {match.score} | "
            f"{match.verdict} | {_cell(', '.join(match.missing) or 'nothing')} |"
        )
    lines.append("")

    for match in result.matches:
        lines.extend([f"**{match.title} at {match.company}**", match.summary, ""])

    lines.append("## Gaps")
    if not result.gaps:
        lines.extend(["Nothing is missing, every requirement is covered.", ""])
    else:
        lines.extend(
            [
                "| # | Skill | Demand | Impact | Effort | Priority | Action |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for gap in result.gaps:
            lines.append(
                f"| {gap.action_id} | {_cell(gap.skill)} | {gap.demand} | {gap.impact} | {gap.effort} | "
                f"{gap.priority_score} | {_cell(gap.description)} |"
            )
        lines.append("")

    lines.append("## Letters")
    for letter in result.letters:
        match = next((item for item in result.matches if item.job_id == letter.job_id), None)
        title = f"{match.title} at {match.company}" if match else letter.job_id
        lines.extend([f"### {title}", letter.body, ""])

    return "\n".join(lines).rstrip() + "\n"
