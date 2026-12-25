"""Command line entrypoint."""

import argparse
import sys

from agents.supervisor import run_job_copilot
from infra.config import get_settings
from report import to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Job Copilot on a CV and a set of jobs.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        metavar="INPUT",
        help="A sample case id (case0), or a CV path followed by job IDs",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use the scripted model instead of Groq, no key needed",
    )
    parser.add_argument("--trace", action="store_true", help="Print the saved stage events")
    args = parser.parse_args()

    # Windows consoles still default to a legacy encoding sometimes.
    try:
        if sys.stdout and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        pass

    single = len(args.input) == 1
    user_input = args.input[0] if single else args.input

    llm = None
    if args.demo:
        from infra.llm import ScriptedChatModel

        llm = ScriptedChatModel()
        print("demo: scripted run, no model calls\n")

    try:
        result = run_job_copilot(user_input, llm=llm)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")

    if args.trace:
        for number, step in enumerate(result.trace, 1):
            print(f"{number}. [{step.speaker}] ({step.step_type}): {step.content}")
        print()

    settings = get_settings()
    try:
        settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        settings.result_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        markdown = to_markdown(result)
        settings.report_path.write_text(markdown, encoding="utf-8")
    except OSError as error:
        parser.exit(1, f"Error: could not write the output files: {error}\n")

    print(markdown)
    print(f"Saved to {settings.outputs_dir}")


if __name__ == "__main__":
    main()
