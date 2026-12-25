# Job Copilot production

A job hunt pipeline built as a supervisor and four agents on LangGraph and LangChain. Give it a CV and a few job posts: it reads the CV, scores every job, lists the skills that are missing, plans the gaps and writes a short letter for each job.

The scores and the priorities are calculated in Python. The model reads the text and proposes, it never gets to invent a number.

## How it works

```mermaid
flowchart TD
    A[CV and job posts] --> S[jobcopilot_supervisor]
    S --> P[profile_agent]
    P --> M[match_agent]
    M --> G[gap_agent]
    G --> L[letter_agent]
    L --> R[JobCopilotResult]
    P -.-> W[(workspace)]
    M -.-> W
    G -.-> W
    L -.-> W
```

The supervisor hands the work over one stage at a time. The agents do not pass data between each other, they read and write a shared workspace through their tools. After the graph finishes, the run checks that every stage really saved something, and calls the specialist directly if one did not.

| Agent | Job | Tools |
|---|---|---|
| `jobcopilot_supervisor` | Sends the work to the four agents in order | handoff tools |
| `profile_agent` | Reads the CV, keeps the skills with the line that proves them | `read_cv`, `find_skills`, `submit_profile` |
| `match_agent` | Reads each job, lists its requirements, submits the match | `list_jobs`, `read_job`, `get_profile`, `submit_match` |
| `gap_agent` | Turns the missing skills into ranked actions | `get_matches`, `submit_gaps` |
| `letter_agent` | Writes one short letter per job | `read_job`, `get_profile`, `get_matches`, `submit_letters` |

## The numbers come from code

Every score is deterministic, so two runs on the same files give the same report.

- Match score: the weighted share of the requirements the CV covers. A must-have counts twice, a nice-to-have once. `core/rules.py`
- Gap priority: `impact x demand / effort`. Demand is the number of jobs that miss the skill, and it comes from the matches. The agent only picks impact and effort.
- Verdict: 75 and up is `strong`, 50 and up is `possible`, below that is `weak`.

The stage tools check the text before anything is saved:

- A skill in the profile needs a whole-word quote that is really in the CV, and the quote has to mention that skill.
- A requirement in a match needs to appear in the job text, and matched skills have to be in the profile.
- A letter can only claim a skill that was matched for that job.
- Every missing skill needs one gap action, and every gap has to point at the jobs that miss it.

All of it is in Pydantic models, and `JobCopilotResult` checks the four stages against each other before the report is written. A stage that fails its checks saves nothing and tells the agent what to fix. If the supervisor misses a stage, hits a rate limit, or gets a malformed tool call (`tool_use_failed`), the run retries the missing stage directly (up to 5 attempts by default).

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/dark0danger/jobcopilotproduction.git
cd jobcopilotproduction
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env          # then put your GROQ_API_KEY in it
python main.py --input case0
```

The key is free from [console.groq.com](https://console.groq.com). The default model is `openai/gpt-oss-120b` with `GROQ_REASONING_EFFORT=low` (switch to `openai/gpt-oss-20b` if you run into rate limits, or check which models your key has access to in Groq Console).

Cases live in `data/sample_cases.json`: `case0` is two jobs, `case1` is one, `case2` is all three. You can also point it at your own files:

```bash
python main.py --input data/cv.txt JOB-001 JOB-003
```

`--trace` prints the stage events that the tools confirmed. The run writes `outputs/result.json` and `outputs/report.md`.

## Demo without a key

```bash
python main.py --demo --input case0 --trace
```

`--demo` swaps Groq for a scripted model that walks the same graph, calls the same tools and goes through the same checks. The script is built from the CV and job files, so the numbers in the demo are the real ones for those files.

## Web UI (Streamlit)

Install the optional UI extras (adds `streamlit` and `pypdf` for PDF CVs):

```bash
pip install -e ".[ui]"
streamlit run app.py
```

The app opens in your browser with a light theme from `.streamlit/config.toml`. From the sidebar you can upload or replace your CV (`.txt`, `.md`, or `.pdf`), remove or add job posts either from a URL or by pasting the description, toggle demo mode, pick a Groq model, and click **Run analysis**.

The results view shows four summary cards, a match table with score bars, verdicts, and must-have coverage, a ranked list of missing skills, and a cover letter panel with a copy button and downloads for `outputs/report.md` and `outputs/result.json`.

URL fetching reads schema.org `JobPosting` JSON-LD when a page includes it, and falls back to meta tags and body text. If a job site blocks requests or only renders with JavaScript, paste the job description instead.

## Tests

```bash
pytest -q
```

43 tests, no key needed:

- the rules: skill spotting, word-boundary quote checks, the score weights, the priority formula
- the models: a score or verdict that does not match the weights, a blank letter, a match that disagrees with the profile, a letter that claims too much, gaps that do not cover the missing skills
- the helpers: CV upload decoding and job page HTML/JSON-LD parsing
- the pipeline: every sample case end to end, a custom CV and job file, relative case paths, a stage that is rejected, a run where an agent never saves, scripted demo edge cases, and the command line

CI runs the tests and then the demo on every push.

## Layout

```
.streamlit/config.toml light theme for the Streamlit UI
agents/supervisor.py    the LangGraph supervisor graph and the run loop
agents/workers.py       the four agents and their prompts
agents/tools.py         loading a case, and the read-only tools
agents/stage_tools.py   the workspace and the submit tools that check each stage
core/models.py          the Pydantic schemas, including the checks across stages
core/rules.py           skill list, score, priority, quote matching
infra/config.py         settings from .env
infra/fetch.py          CV upload reading and job URL fetching
infra/llm.py            Groq setup, LangSmith, and the scripted model for the demo
data/                   a sample CV, three job posts and the sample cases
app.py                  Streamlit web UI
main.py                 command line
report.py               the markdown report
tests/
```

## Docker

```bash
docker compose build
docker compose run --rm jobcopilot --input case0
```

Pass `GROQ_API_KEY` (and any other setting from `.env.example`) in the shell or in `.env`, compose forwards them into the container.

## Limits

- Skill spotting uses a fixed list in `core/rules.py`. A skill that is not on the list can still be submitted by the agent, but it will not be suggested.
- The match is keyword based. Two years of Kubernetes on a side project scores the same as two years at work.
- The letters are a first draft. Read them before you send them.
- One CV per run. The CLI reads plain text; the web UI also handles `.md` and `.pdf` files via `pypdf`.
- URL fetching works on static HTML and JSON-LD job pages, not JavaScript-only pages.
