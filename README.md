# Job Copilot production

A job hunt pipeline built as a supervisor and four agents on LangGraph and LangChain. Give it a CV and a few job posts: it reads the CV, scores every job, lists the skills that are missing, plans the gaps and writes a short letter for each job.

The scores and the priorities are calculated in Python. The model reads the text and proposes, it never gets to invent a number.

Same use case as my earlier repos: [single agent](https://github.com/dark0danger/jobcopilotagent), [swarm and supervisor](https://github.com/dark0danger/jobcopilotswarm) and [research agent](https://github.com/dark0danger/jobcopilotresearch). This one is the production version of the idea.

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

- A skill in the profile needs a quote that is really in the CV, and the quote has to mention that skill.
- A requirement in a match needs to appear in the job text.
- A letter can only claim a skill that was matched for that job.
- Every missing skill needs one gap action, and every gap has to point at the jobs that miss it.

All of it is in Pydantic models, and `JobCopilotResult` checks the four stages against each other before the report is written. A stage that fails its checks saves nothing and tells the agent what to fix.

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/dark0danger/jobcopilotproduction.git
cd jobcopilotproduction
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # then put your GROQ_API_KEY in it
python main.py --input case0
```

The key is free from [console.groq.com](https://console.groq.com). The default model is `llama-3.3-70b-versatile`.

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

## Tests

```bash
pytest -q
```

30 tests, no key needed:

- the rules: skill spotting, the score weights, the priority formula, quote matching
- the models: a score that does not match the weights, a letter that claims too much, gaps that do not cover the missing skills
- the pipeline: every sample case end to end, a custom CV and job file, a stage that is rejected, a run where an agent never saves, and the command line

CI runs the tests and then the demo on every push.

## Layout

```
agents/supervisor.py    the LangGraph supervisor graph and the run loop
agents/workers.py       the four agents and their prompts
agents/tools.py         loading a case, and the read-only tools
agents/stage_tools.py   the workspace and the submit tools that check each stage
core/models.py          the Pydantic schemas, including the checks across stages
core/rules.py           skill list, score, priority, quote matching
infra/config.py         settings from .env
infra/llm.py            Groq setup, LangSmith, and the scripted model for the demo
data/                   a sample CV, three job posts and the sample cases
main.py                 command line
report.py               the markdown report
tests/
```

## Docker

```bash
docker compose build
docker compose run --rm jobcopilot --input case0
```

Pass `GROQ_API_KEY` in the shell or in `.env`, compose picks it up.

## Limits

- Skill spotting uses a fixed list in `core/rules.py`. A skill that is not on the list can still be submitted by the agent, but it will not be suggested.
- The match is keyword based. Two years of Kubernetes on a side project scores the same as two years at work.
- The letters are a first draft. Read them before you send them.
- One CV per run, and the CV is plain text.
