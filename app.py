"""Streamlit UI for Job Copilot."""

import html

import streamlit as st

from agents.supervisor import run_workspace
from agents.tools import load_jobs
from core.models import CaseInput, JobCopilotResult, JobPosting
from infra.config import PROJECT_ROOT, get_settings
from infra.fetch import fetch_job_from_url, read_uploaded_cv
from infra.llm import ScriptedChatModel, get_llm
from report import to_markdown

DEFAULT_CV = PROJECT_ROOT / "data" / "cv.txt"
MODEL_OPTIONS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    return f"{num_bytes / 1024:.1f} KB"


def _verdict_palette(verdict: str) -> tuple[str, str, str]:
    return {
        "strong": ("#059669", "#ECFDF5", "#047857"),
        "possible": ("#D97706", "#FFFBEB", "#B45309"),
        "weak": ("#DC2626", "#FEF2F2", "#B91C1C"),
    }.get(verdict, ("#6B7280", "#F3F4F6", "#4B5563"))


def _priority_style(score: float) -> tuple[str, str, str]:
    if score >= 2.5:
        return "HIGH", "#EEF2FF", "#3730A3"
    if score >= 1.2:
        return "MEDIUM", "#F3F4F6", "#4B5563"
    return "LOW", "#F9FAFB", "#6B7280"


def _next_job_id(jobs: list[JobPosting]) -> str:
    existing = {job.job_id for job in jobs}
    index = len(jobs) + 1
    while f"JOB-{index:03d}" in existing:
        index += 1
    return f"JOB-{index:03d}"


def _init_state() -> None:
    if "cv_name" not in st.session_state:
        if DEFAULT_CV.is_file():
            raw = DEFAULT_CV.read_bytes()
            st.session_state.cv_name = DEFAULT_CV.name
            st.session_state.cv_size = len(raw)
            st.session_state.cv_text = raw.decode("utf-8").strip()
        else:
            st.session_state.cv_name = ""
            st.session_state.cv_size = 0
            st.session_state.cv_text = ""

    if "cv_upload_token" not in st.session_state:
        st.session_state.cv_upload_token = None

    if "jobs" not in st.session_state:
        try:
            st.session_state.jobs = list(load_jobs().values())
        except (OSError, ValueError):
            st.session_state.jobs = []

    if "result" not in st.session_state:
        st.session_state.result = None
    if "report_md" not in st.session_state:
        st.session_state.report_md = ""
    if "saved_paths" not in st.session_state:
        st.session_state.saved_paths = False


def _save_outputs(result: JobCopilotResult) -> str:
    settings = get_settings()
    markdown = to_markdown(result)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    settings.result_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    settings.report_path.write_text(markdown, encoding="utf-8")
    return markdown


def _section_label(text: str) -> None:
    st.html(
        '<div style="font-size:11px;font-weight:700;letter-spacing:0.06em;'
        f'color:#6B7280;text-transform:uppercase;margin:8px 0 2px;">{html.escape(text)}</div>'
    )


def _render_sidebar() -> tuple[bool, str, bool]:
    settings = get_settings()
    with st.sidebar:
        st.html(
            '<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
            '<div style="width:34px;height:34px;border-radius:9px;background:#2563EB;color:#fff;'
            'font-weight:700;font-size:14px;display:flex;align-items:center;justify-content:center;'
            'flex:0 0 auto;">JC</div>'
            '<div><div style="font-weight:700;font-size:15px;line-height:1.15;color:#111827;">'
            'Job Copilot</div>'
            '<div style="font-size:12px;color:#6B7280;">production</div></div>'
            '</div>'
        )

        _section_label("1. Your CV")
        if st.session_state.cv_name:
            name = html.escape(st.session_state.cv_name)
            size = html.escape(_format_size(st.session_state.cv_size))
            st.html(
                '<div style="display:flex;align-items:center;justify-content:space-between;'
                'background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;'
                'padding:9px 12px;font-size:13px;">'
                '<span style="display:flex;align-items:center;gap:8px;color:#111827;font-weight:500;'
                'min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">'
                '<span style="width:8px;height:8px;border-radius:999px;background:#10B981;flex:0 0 auto;"></span>'
                f'{name}</span>'
                f'<span style="color:#6B7280;font-size:12px;flex:0 0 auto;margin-left:8px;">{size}</span>'
                '</div>'
            )
        else:
            st.caption("No CV loaded yet.")

        uploaded = st.file_uploader(
            "Upload or replace CV",
            type=["txt", "md", "pdf"],
            label_visibility="collapsed",
            help="Upload a .txt, .md, or .pdf CV to replace the current one.",
        )
        if uploaded is not None:
            token = (uploaded.name, uploaded.size)
            if token != st.session_state.cv_upload_token:
                try:
                    data = uploaded.getvalue()
                    text = read_uploaded_cv(uploaded.name, data)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.cv_name = uploaded.name
                    st.session_state.cv_size = len(data)
                    st.session_state.cv_text = text
                    st.session_state.cv_upload_token = token
                    st.rerun()

        _section_label("2. Job posts")
        jobs: list[JobPosting] = st.session_state.jobs
        if not jobs:
            st.caption("No jobs added yet.")
            if st.button("Load sample jobs", icon=":material/refresh:", width="stretch"):
                st.session_state.jobs = list(load_jobs().values())
                st.rerun()
        else:
            with st.container(gap="xsmall"):
                for index, job in enumerate(jobs):
                    with st.container(border=True, key=f"job_item_{job.job_id}_{index}"):
                        with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                            st.html(
                                '<div style="font-size:13px;color:#111827;white-space:nowrap;'
                                'overflow:hidden;text-overflow:ellipsis;min-width:0;flex:1;">'
                                f'<span style="color:#6B7280;font-size:11px;font-weight:600;'
                                f'margin-right:6px;">{html.escape(job.job_id)}</span>'
                                f'{html.escape(job.title)}</div>'
                            )
                            if st.button(
                                "",
                                icon=":material/close:",
                                type="tertiary",
                                size="small",
                                key=f"rm_{job.job_id}_{index}",
                                help=f"Remove {job.job_id}",
                            ):
                                st.session_state.jobs.pop(index)
                                st.rerun()

        with st.expander("Add a job post", icon=":material/add:"):
            tab_url, tab_text = st.tabs(["From URL", "Paste text"])
            with tab_url:
                job_url = st.text_input("Job posting URL", placeholder="https://...")
                url_title = st.text_input("Title (optional)", key="url_title")
                url_company = st.text_input("Company (optional)", key="url_company")
                if st.button("Fetch & add", icon=":material/link:", width="stretch"):
                    try:
                        with st.spinner("Fetching job post..."):
                            title, company, text = fetch_job_from_url(job_url)
                        new_job = JobPosting(
                            job_id=_next_job_id(st.session_state.jobs),
                            title=(url_title.strip() or title),
                            company=(url_company.strip() or company),
                            text=text,
                        )
                    except (ValueError, RuntimeError) as error:
                        st.error(str(error))
                    else:
                        st.session_state.jobs.append(new_job)
                        st.rerun()

            with tab_text:
                p_title = st.text_input("Job title", placeholder="Backend Engineer", key="p_title")
                p_company = st.text_input("Company", placeholder="Acme Corp", key="p_company")
                p_text = st.text_area("Job description", height=130, key="p_text")
                if st.button("Add job", icon=":material/add_circle:", width="stretch"):
                    if not p_title.strip() or not p_company.strip() or not p_text.strip():
                        st.error("Fill in title, company and description.")
                    else:
                        st.session_state.jobs.append(
                            JobPosting(
                                job_id=_next_job_id(st.session_state.jobs),
                                title=p_title.strip(),
                                company=p_company.strip(),
                                text=p_text.strip(),
                            )
                        )
                        st.rerun()

        _section_label("Run settings")
        demo_default = not bool(settings.groq_api_key)
        demo = st.checkbox("Demo mode, no API key", value=demo_default)

        options = list(MODEL_OPTIONS)
        if settings.groq_model not in options:
            options.insert(0, settings.groq_model)
        default_idx = options.index(settings.groq_model)
        model_name = st.selectbox(
            "Model",
            options,
            index=default_idx,
            disabled=demo,
            label_visibility="collapsed",
        )

        run_clicked = st.button("Run analysis", type="primary", width="stretch")
        st.caption("Scores and priorities are computed in Python", text_alignment="center")
        return demo, model_name, run_clicked


def _render_metrics(result: JobCopilotResult) -> None:
    best = max(result.matches, key=lambda item: item.score)
    cards = [
        (str(len(result.matches)), "jobs scored"),
        (f"{best.score:.0f}%", f"best match, {best.title}"),
        (str(len(result.gaps)), "gaps to close"),
        (str(len(result.letters)), "letters ready"),
    ]
    with st.grid(4, gap="medium"):
        for value, caption in cards:
            st.html(
                '<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:12px;'
                'padding:16px 18px;height:100%;">'
                f'<div style="font-size:28px;font-weight:700;color:#111827;line-height:1.2;">'
                f'{html.escape(value)}</div>'
                f'<div style="font-size:12.5px;color:#6B7280;margin-top:4px;white-space:nowrap;'
                f'overflow:hidden;text-overflow:ellipsis;">{html.escape(caption)}</div>'
                '</div>'
            )


def _render_matches(result: JobCopilotResult) -> None:
    _section_label("Match per job")
    rows = []
    for match in sorted(result.matches, key=lambda item: item.score, reverse=True):
        must_haves = [req.skill for req in match.requirements if req.must_have]
        covered = sum(1 for skill in must_haves if skill in match.matched)
        bar_color, pill_bg, pill_fg = _verdict_palette(match.verdict)
        pct = max(0.0, min(match.score, 100.0))
        rows.append(
            '<tr>'
            '<td style="padding:14px 18px;border-bottom:1px solid #F3F4F6;">'
            f'<div style="font-weight:600;color:#111827;font-size:14px;">{html.escape(match.title)}</div>'
            f'<div style="color:#6B7280;font-size:12px;margin-top:2px;">'
            f'{html.escape(match.company)}, {html.escape(match.job_id)}</div>'
            '</td>'
            '<td style="padding:14px 18px;border-bottom:1px solid #F3F4F6;">'
            '<div style="display:flex;align-items:center;gap:12px;">'
            '<div style="width:120px;height:7px;border-radius:999px;background:#F1F5F9;overflow:hidden;">'
            f'<div style="width:{pct:.0f}%;height:100%;border-radius:999px;background:{bar_color};"></div>'
            '</div>'
            f'<span style="font-weight:700;color:#111827;font-size:13.5px;min-width:28px;">{match.score:.0f}</span>'
            '</div>'
            '</td>'
            '<td style="padding:14px 18px;border-bottom:1px solid #F3F4F6;">'
            f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;'
            f'background:{pill_bg};color:{pill_fg};font-size:12px;font-weight:600;">'
            f'{html.escape(match.verdict)}</span>'
            '</td>'
            '<td style="padding:14px 18px;border-bottom:1px solid #F3F4F6;color:#111827;font-size:13.5px;">'
            f'{covered} of {len(must_haves)}'
            '</td>'
            '</tr>'
        )
    st.html(
        '<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:12px;overflow:hidden;">'
        '<table style="width:100%;border-collapse:collapse;font-size:13.5px;" '
        'aria-label="Job match scores and must-have coverage">'
        '<thead><tr style="background:#F9FAFB;">'
        '<th style="text-align:left;font-size:11px;letter-spacing:0.05em;text-transform:uppercase;'
        'color:#6B7280;font-weight:600;padding:10px 18px;border-bottom:1px solid #E5E7EB;">Job</th>'
        '<th style="text-align:left;font-size:11px;letter-spacing:0.05em;text-transform:uppercase;'
        'color:#6B7280;font-weight:600;padding:10px 18px;border-bottom:1px solid #E5E7EB;">Score</th>'
        '<th style="text-align:left;font-size:11px;letter-spacing:0.05em;text-transform:uppercase;'
        'color:#6B7280;font-weight:600;padding:10px 18px;border-bottom:1px solid #E5E7EB;">Verdict</th>'
        '<th style="text-align:left;font-size:11px;letter-spacing:0.05em;text-transform:uppercase;'
        'color:#6B7280;font-weight:600;padding:10px 18px;border-bottom:1px solid #E5E7EB;">Must have covered</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _render_gaps(result: JobCopilotResult) -> None:
    _section_label("Gaps to close, in order")
    if not result.gaps:
        st.html(
            '<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:12px;padding:16px 18px;">'
            '<div style="font-weight:600;color:#111827;font-size:14px;">No gaps</div>'
            '<div style="color:#6B7280;font-size:13px;margin-top:2px;">'
            'Every requirement is covered by the CV.</div></div>'
        )
        return

    total_jobs = len(result.matches)
    items = []
    for idx, gap in enumerate(result.gaps, start=1):
        tag, bg, fg = _priority_style(gap.priority_score)
        asked = (
            f"Asked for in {gap.demand} of {total_jobs} jobs."
            if total_jobs > 1
            else "Asked for in this job."
        )
        border = "border-bottom:1px solid #F3F4F6;" if idx < len(result.gaps) else ""
        items.append(
            f'<div style="display:flex;gap:12px;align-items:flex-start;padding:14px 18px;{border}">'
            '<div style="width:24px;height:24px;border-radius:6px;background:#EFF6FF;color:#2563EB;'
            'font-weight:700;font-size:12px;display:flex;align-items:center;justify-content:center;'
            f'flex:0 0 auto;margin-top:2px;">{idx}</div>'
            '<div style="flex:1;min-width:0;">'
            f'<div style="font-weight:600;color:#111827;font-size:14px;">{html.escape(gap.skill.title())}</div>'
            f'<div style="color:#6B7280;font-size:12.5px;line-height:1.5;margin-top:2px;">'
            f'{html.escape(gap.description)} {asked}</div>'
            '</div>'
            f'<div style="font-size:10px;font-weight:700;letter-spacing:0.05em;padding:3px 8px;'
            f'border-radius:5px;background:{bg};color:{fg};flex:0 0 auto;">{tag}</div>'
            '</div>'
        )
    st.html(
        '<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-radius:12px;overflow:hidden;">'
        f'{"".join(items)}</div>'
    )


def _render_cover_letter(result: JobCopilotResult) -> None:
    _section_label("Cover letter")
    match_by_id = {match.job_id: match for match in result.matches}
    labels = {
        letter.job_id: (
            f"{match_by_id[letter.job_id].title}, {match_by_id[letter.job_id].company}"
            if letter.job_id in match_by_id
            else letter.job_id
        )
        for letter in result.letters
    }
    ordered_ids = [
        match.job_id
        for match in sorted(result.matches, key=lambda item: item.score, reverse=True)
        if any(letter.job_id == match.job_id for letter in result.letters)
    ]
    selected_id = ordered_ids[0]
    if len(ordered_ids) > 1:
        selected_id = st.selectbox(
            "Choose cover letter",
            ordered_ids,
            format_func=lambda job_id: labels[job_id],
            label_visibility="collapsed",
        )

    letter = next(item for item in result.letters if item.job_id == selected_id)
    with st.card(labels[selected_id], height="content") as card:
        with card.header_extras.popover("copy", icon=":material/content_copy:", size="small"):
            st.code(letter.body, language=None)
        st.html(
            '<div style="color:#374151;font-size:13.5px;line-height:1.65;white-space:pre-wrap;">'
            f'{html.escape(letter.body)}</div>'
        )


def _render_result(result: JobCopilotResult) -> None:
    _render_metrics(result)
    _render_matches(result)

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        _render_gaps(result)
    with right:
        _render_cover_letter(result)

    st.space("small")
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.session_state.saved_paths:
            st.caption("Saved to `outputs/report.md` and `outputs/result.json`")
        st.space("stretch")
        st.download_button(
            "report.md",
            data=st.session_state.report_md,
            file_name="report.md",
            mime="text/markdown",
            icon=":material/download:",
            size="small",
        )
        st.download_button(
            "result.json",
            data=result.model_dump_json(indent=2),
            file_name="result.json",
            mime="application/json",
            icon=":material/download:",
            size="small",
        )


def main() -> None:
    st.set_page_config(page_title="Job Copilot", page_icon=":material/work:", layout="wide")
    # Tighten only the sidebar job card padding so each row matches the compact chips.
    st.html(
        "<style>"
        '[class*="st-key-job_item_"] { padding: 6px 10px !important; }'
        "</style>"
    )
    _init_state()

    demo, model_name, run_clicked = _render_sidebar()

    st.title("Job Copilot", anchor=False)
    st.caption("CV in. Scored jobs, ranked gaps and one letter per job out.")

    if run_clicked:
        if not st.session_state.cv_text:
            st.error("Upload a CV first.")
        elif not st.session_state.jobs:
            st.error("Add at least one job post first.")
        else:
            job_map = {job.job_id: job for job in st.session_state.jobs}
            case = CaseInput(
                case_id="ui",
                cv_path=st.session_state.cv_name or "uploaded_cv.txt",
                job_ids=list(job_map),
            )
            try:
                if demo:
                    llm = ScriptedChatModel()
                else:
                    settings = get_settings()
                    cfg = settings.model_copy(update={"groq_model": model_name})
                    llm = get_llm(cfg)
                with st.spinner("Running the four agents..."):
                    result = run_workspace(case, st.session_state.cv_text, job_map, llm=llm)
                markdown = _save_outputs(result)
            except (ValueError, RuntimeError, OSError) as error:
                st.error(str(error))
            else:
                st.session_state.result = result
                st.session_state.report_md = markdown
                st.session_state.saved_paths = True

    if st.session_state.result is None:
        st.info(
            "Upload your CV, add job posts from a URL or pasted text, and click **Run analysis**.",
            icon=":material/arrow_back:",
        )
    else:
        _render_result(st.session_state.result)


if __name__ == "__main__":
    main()
