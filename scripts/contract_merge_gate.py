"""Enforce every required Actions job and summarize red results."""

import html
import json
import os
from pathlib import Path
import re
import subprocess

FAILED_STATES = {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}
WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
ADVISORY_JOBS = {"merge-gate", "mutation", "opencode-plugin", "red-proofs-plan"}


def failed_results(needs: dict) -> dict[str, str]:
    return {
        name: job.get("result", "missing") for name, job in sorted(needs.items())
        if job.get("result") != "success"
    }


def ungated_jobs(workflow: str, needs: dict) -> dict[str, str]:
    """Jobs of the workflow that this gate neither waits for nor lists as advisory."""
    jobs = set(re.findall(r"^  ([\w-]+):", workflow.partition("\njobs:\n")[2], re.MULTILINE))
    if not jobs >= needs.keys():
        raise SystemExit("::error::The merge gate cannot read the job list of ci.yml.")
    return {name: "missing from needs" for name in sorted(jobs - needs.keys() - ADVISORY_JOBS)}


def attempt_jobs() -> list[dict]:
    repo = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    endpoint = f"repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100"
    result = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", endpoint],
        check=True, capture_output=True, encoding="utf-8", timeout=15,
    )
    return [job for page in json.loads(result.stdout) for job in page["jobs"]]


def label(value: str) -> str:
    return html.escape(" ".join(value.splitlines())).replace("`", "&#96;")


def render(failures: dict[str, str], jobs: list[dict], run_url: str) -> str:
    lines = ["## Merge gate", ""]
    if not failures:
        return "\n".join([*lines, "All required jobs passed.", ""])
    lines += ["Required jobs with unresolved results", ""]
    lines += [f"- `{label(name)}` ({label(result)})" for name, result in failures.items()]
    failed_jobs = [job for job in jobs if job["conclusion"] in FAILED_STATES]
    if failed_jobs:
        lines += ["", "### Failed steps in this attempt", "",
                  "This list can include advisory jobs. The required verdict is above.", ""]
    for job in failed_jobs:
        first = next((step["name"] for step in (job.get("steps") or ()) if step["conclusion"] in FAILED_STATES),
                     "No failed step recorded")
        url = f"{run_url}/job/{int(job['id'])}"
        lines.append(f"- `{label(job['name'])}` · {label(first)}. [Job log]({url})")
    lines += ["", f"[All jobs for this run]({run_url})", ""]
    return "\n".join(lines)


def main() -> int:
    needs = json.loads(os.environ["REQUIRED_JOBS"])
    if not needs:
        print("::error::No required job results were supplied to the merge gate.")
        return 1
    failures = failed_results(needs) | ungated_jobs(WORKFLOW.read_text(encoding="utf-8"), needs)
    jobs = []
    if failures:
        try:
            jobs = attempt_jobs()
        except (OSError, subprocess.SubprocessError, ValueError):
            print("::notice::Failed step details are unavailable. Open the linked workflow run.")
    run_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs"
    run_url += f"/{os.environ['GITHUB_RUN_ID']}"
    summary = render(failures, jobs, run_url)
    print(summary)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as file:
        file.write(summary + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
