"""Export single-task text files from the KGLab implementation plan."""

import argparse
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
PLAN = DOCS / "implementation-plan.md"
BRIEFS = DOCS / "agents"


def owned_paths(body: str) -> list[str]:
    """The backtick-delimited paths on the Own line are the write allowlist."""
    line = next(line for line in body.splitlines() if line.startswith("**Own** "))
    return re.findall(r"`([^`]+)`", line)


def wave_number(body: str) -> int:
    return int(body.split("\n\n")[1].split()[1])


def read_plan() -> tuple[str, dict[str, str]]:
    text = PLAN.read_text(encoding="utf-8")
    _, start, rest = text.partition("## Shared agent brief\n")
    shared, middle, rest = rest.partition("\n## Work orders\n")
    tasks, end, _ = rest.partition("\n## Release check\n")
    if not (start and middle and end and shared.strip() and tasks.strip()):
        raise ValueError(f"Missing plan sections in {PLAN}")

    orders: dict[str, str] = {}
    waves: dict[str, int] = {}
    for entry in tasks.strip().removeprefix("### ").split("\n### "):
        key, _, body = entry.partition("\n")
        wave = re.search(r"^Wave (\d+) · (medium|high|low|xhigh) · ", body, re.M)
        needs = re.search(r"^\*\*Needs\*\* (.+)\.$", body, re.M)
        if not (re.fullmatch(r"[AB]\d{2}", key) and wave and needs) or key in orders:
            raise ValueError(f"Malformed or duplicate ticket {key!r}")
        if "\n**Own** " not in body or "**Prove it.**" not in body:
            raise ValueError(f"Missing ownership or acceptance check for {key}")
        number = int(wave[1])
        if needs[1] != "none":
            for dep in needs[1].split(", "):
                if dep not in waves or waves[dep] >= number:
                    raise ValueError(f"{key} requires {dep} in an earlier wave")
        paths = owned_paths(body)
        if not paths:
            raise ValueError(f"No owned paths for {key}")
        for other, previous in orders.items():
            if waves[other] != number:
                continue
            for path in map(Path, paths):
                for prior in map(Path, owned_paths(previous)):
                    if path == prior or path in prior.parents or prior in path.parents:
                        raise ValueError(f"Overlap between {key} {path} and {other} {prior}")
        waves[key] = number
        orders[key] = body.strip()
    return shared.strip(), orders


def render(key: str, body: str, shared: str) -> str:
    return (
        f"# KGLab · Implement only {key}\n\n"
        f"Use branch `agent/{key}` in its own worktree. From the integration checkout, "
        f"run `python3 tools/agent_worktrees.py start {key}` to create or locate it. "
        f"Verify with `python3 tools/agent_worktrees.py scope {key}` in that worktree.\n\n"
        f"{body}\n\n## Shared agent brief\n\n{shared}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?", help="Print one assignment, e.g. A02")
    parser.add_argument("--list", action="store_true", help="List assignments in wave order")
    parser.add_argument("--all", type=Path, metavar="DIR", help="Write text files to a new directory")
    parser.add_argument("--sync", action="store_true", help="Regenerate tracked Markdown briefs")
    parser.add_argument("--check", action="store_true", help="Check Markdown briefs and ownership")
    args = parser.parse_args()
    if sum(map(bool, [args.ticket, args.list, args.all, args.sync, args.check])) != 1:
        parser.error("Choose one ticket, --list, --sync, --check or --all DIR")
    shared, orders = read_plan()
    if args.ticket:
        if args.ticket not in orders:
            parser.error(f"Unknown ticket {args.ticket!r}. Use --list to see assignments.")
        print(render(args.ticket, orders[args.ticket], shared), end="")
        return
    if args.all:
        if args.all.exists():
            parser.error(f"{args.all} already exists. Choose a new directory.")
        args.all.mkdir(parents=True)
    if args.sync:
        BRIEFS.mkdir(exist_ok=True)
    for key, body in orders.items():
        path = BRIEFS / f"{key}.md"
        brief = render(key, body, shared)
        if args.list:
            title, effort, needs = body.split("\n\n")[:3]
            print(key, effort, title.strip("*"), needs.replace("**", ""), sep="  ")
        elif args.all:
            (args.all / f"{key}.txt").write_text(brief, encoding="utf-8")
        elif args.sync:
            path.write_text(brief, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != brief:
            parser.error(f"Missing or stale {path.name}. Run --sync from integration.")
    if args.check:
        extra = {p.stem for p in BRIEFS.glob("[AB][0-9][0-9].md")} - orders.keys()
        if extra:
            parser.error(f"Obsolete briefs: {sorted(extra)}")
        print(f"{len(orders)} briefs match the plan. No same-wave ownership overlaps.")


if __name__ == "__main__":
    main()
