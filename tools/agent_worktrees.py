"""Create isolated task checkouts and preflight KGLab merges. Never merge or push."""

import argparse
import subprocess
from pathlib import Path

from agent_brief import owned_paths, read_plan, wave_number

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = "integration/kglab"


def git(*args: str, cwd: Path = ROOT) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True)
    if result.returncode:
        raise SystemExit(result.stderr.strip() or result.stdout.strip() or f"git {args[0]} failed")
    return result.stdout.rstrip("\n")


def task_ref(key: str) -> str:
    """Prefer a local task branch, or a fetched teammate branch on the coordinator."""
    branch = f"agent/{key}"
    if git("branch", "--list", branch):
        return branch
    if git("branch", "-r", "--list", f"origin/{branch}"):
        return f"origin/{branch}"
    raise SystemExit(f"Missing {branch}. Create its worktree or fetch the reviewed branch.")


def start(key: str, base: str) -> None:
    path = ROOT.parent / f"{ROOT.name}-worktrees" / key
    branch = f"agent/{key}"
    if path.exists():
        if git("rev-parse", "--show-toplevel", cwd=path) != str(path) or git(
            "branch", "--show-current", cwd=path
        ) != branch:
            raise SystemExit(f"Unexpected checkout at {path}. Nothing was overwritten.")
        common = ("rev-parse", "--path-format=absolute", "--git-common-dir")
        if git(*common) != git(*common, cwd=path):
            raise SystemExit(f"{path} belongs to another repository.")
    else:
        if git("branch", "-r", "--list", f"origin/{branch}"):
            raise SystemExit(f"origin/{branch} already exists. Coordinate with its owner.")
        git("worktree", "add", "-b", branch, str(path), base)
    print(f"{branch}  {path}")


def check_paths(body: str, paths: set[str]) -> None:
    allowed = owned_paths(body)
    outside = sorted(
        p for p in paths if not any(p.startswith(a) if a.endswith("/") else p == a for a in allowed)
    )
    if outside:
        raise SystemExit(f"Outside the ticket's ownership: {outside}")


def scope(key: str, body: str) -> None:
    if git("branch", "--show-current") != f"agent/{key}":
        raise SystemExit(f"Run scope {key} inside the agent/{key} worktree.")
    base = git("merge-base", INTEGRATION, "HEAD")
    paths = set()
    for revisions in [(base, "HEAD"), ("--cached",), ()]:
        paths.update(git("diff", "--no-renames", "--name-only", "-z", *revisions).split("\0"))
    paths.update(git("ls-files", "--others", "--exclude-standard", "-z").split("\0"))
    paths.discard("")
    check_paths(body, paths)
    print(f"{key} scope OK ({len(paths)} changed paths).")


def preflight(key: str, body: str, integration: str) -> None:
    ref = task_ref(key)
    tip = git("rev-parse", ref)
    base = git("merge-base", integration, tip)
    if base == tip:
        raise SystemExit(f"{ref} has no pending commits. Check for empty or merged work.")
    path = git("for-each-ref", "--format=%(worktreepath)", f"refs/heads/agent/{key}")
    if path and git("status", "--porcelain", cwd=Path(path)):
        raise SystemExit(f"Uncommitted changes in {path}.")
    paths = set(git("diff", "--no-renames", "--name-only", "-z", base, tip).split("\0")) - {""}
    if not paths:
        raise SystemExit(f"No effective changes on {ref}.")
    check_paths(body, paths)
    git("diff", "--check", base, tip)
    git("merge-tree", "--write-tree", integration, tip)
    print(f"{ref}  {tip}  {len(paths)} paths, clean merge preview")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "scope", "check"])
    parser.add_argument("target", help="Task ID such as A01, or wave number for start/check")
    args = parser.parse_args()
    _, plan = read_plan()
    selected = {
        key: body for key, body in plan.items() if args.target in (key, str(wave_number(body)))
    }
    if not selected:
        parser.error("Unknown task or wave. See tools/agent_brief.py --list.")
    if args.action == "scope":
        if args.target not in plan:
            parser.error("scope requires a single ticket ID")
        scope(args.target, plan[args.target])
        return
    if git("branch", "--show-current") != INTEGRATION:
        parser.error(f"Run {args.action} in the {INTEGRATION} checkout.")
    if git("status", "--porcelain", "--untracked-files=no"):
        parser.error("Commit or set aside tracked integration edits before proceeding.")
    integration = git("rev-parse", "HEAD")
    wave = wave_number(next(iter(selected.values())))
    if args.action == "start" and wave:
        # --no-ff makes a completed task a merged side branch, unlike an empty branch.
        trunk = set(git("rev-list", "--first-parent", integration).splitlines())
        for key, body in plan.items():
            if wave_number(body) == wave - 1:
                tip = git("rev-parse", task_ref(key))
                if tip in trunk or git("merge-base", integration, tip) != tip:
                    parser.error(f"Merge reviewed {key} with --no-ff before wave {wave}.")
    for key, body in selected.items():
        if args.action == "start":
            start(key, integration)
        else:
            preflight(key, body, integration)


if __name__ == "__main__":
    main()
