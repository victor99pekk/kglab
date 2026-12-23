# KGLab agent workflow

For the [implementation plan](docs/implementation-plan.md), work on **one task, one branch and one Git worktree per session**. Do not edit the coordinator checkout. This workflow applies to the A01–B10 assignments. Read your complete brief in `docs/agents/<ID>.md`.

## Start here

The coordinator runs these commands from the KGLab checkout on `integration/kglab`. The helpers use only Python 3.9+ and Git 2.38+ with `git merge-tree --write-tree`. Use Python 3.12 for KGLab development. These commands are local and do not push.

```bash
python3 tools/agent_brief.py --check
python3 tools/agent_worktrees.py start 0
git worktree list
```

The launcher creates four sibling worktrees under `../kglab-worktrees/` for a checkout named `kglab`. It prints the actual paths and reuses matching worktrees without resetting them. A single worker can run `python3 tools/agent_worktrees.py start A01` from the integration checkout instead. Always open the printed directory as the worker's project. Do not switch branches in another worker's directory.

| Wave | Maintainer A · session 1 | Maintainer A · session 2 | Maintainer B · session 3 | Maintainer B · session 4 | Suggested merge order |
|---|---|---|---|---|---|
| 0 | [A01](docs/agents/A01.md) | [A02](docs/agents/A02.md) | [B01](docs/agents/B01.md) | [B02](docs/agents/B02.md) | A02, B02, A01, B01 |
| 1 | [A03](docs/agents/A03.md) | [A04](docs/agents/A04.md) | [B03](docs/agents/B03.md) | [B04](docs/agents/B04.md) | A04, B03, B04, A03 |
| 2 | [A05](docs/agents/A05.md) | [A06](docs/agents/A06.md) | [B05](docs/agents/B05.md) | [B06](docs/agents/B06.md) | A06, B05, B06, A05 |
| 3 | [A07](docs/agents/A07.md) | [A08](docs/agents/A08.md) | [B07](docs/agents/B07.md) | [B08](docs/agents/B08.md) | A08, A07, B08, B07 |
| 4 | [A09](docs/agents/A09.md) | [A10](docs/agents/A10.md) | [B09](docs/agents/B09.md) | [B10](docs/agents/B10.md) | A09, A10, B09, B10 |

The four columns are parallel lanes. Each next row uses four **new** branches after the previous row is integrated. Keep the previous branch refs through the release. Each ticket's ID determines its branch name, for example `agent/A01`.

## Worker instructions

A sample prompt is “Implement A01 from docs/agents/A01.md in its assigned worktree. Run the tests and scope check. Commit only your work locally and report the SHA.”

1. Verify `git branch --show-current`, `git rev-parse --show-toplevel` and `git status --short`. If the ID or checkout is wrong, locate your worktree before editing. Stop on unexpected edits. Use the local environment in this worktree.
2. Follow the ticket's **Own** line. Backticked files are exact, and paths ending in a slash cover their directory. No edits to coordination files, lockfiles, exports or other tasks unless explicitly assigned. Request any shared contract correction from the coordinator. Keep new tests in the assigned files.
3. Run ticket tests and `python3 tools/agent_worktrees.py scope A01`, substituting your ID. It checks pending commits, staged, unstaged and untracked non-ignored paths. Stage only owned files by name, run `git diff --cached --check`, then make a local commit prefixed with the ID. Rerun scope and confirm your worktree is clean.
4. Return the ID, branch, path, SHA, changed behavior, tests, known limitations and any integration checks still owed. Do not merge, rebase, force-push, clean someone else's files or update a shared progress file.

## Cross-branch review before each merge

1. Fetch both maintainers’ branches. Compare the incoming diff with the latest integration merge and the related tasks. Check that the local branch matches the reviewed remote SHA. Check ownership, including any separately approved change to the plan.
2. Follow a real input through producer and consumer. Compare IDs, types, language handling, offsets, error behavior, provenance and stored output. Check that labels stay outside the pipeline and that existing callers still work. Prefer a shared implementation when two stages need the same rule.
3. Look for repeated document scans, redundant copies and linear lookups inside loops. If performance is in doubt, measure the same input at two sizes. Keep timing thresholds out of unit tests.
4. Test the proposed combination in a disposable checkout before merging. Include a negative case and run the actual components together. Add a regression for each mismatch. Run Ruff on the changed Python files and rerun affected tests after each merge. Record the reviewed commits, findings, fixes and test counts in the handoff.

## Coordinator instructions

Only the coordinator merges. Keep `main` unchanged until the complete release is accepted. Review each task diff and check incoming commits again after every integration change.

```bash
# From the integration checkout, after the agent has committed
python3 tools/agent_worktrees.py check A02
# Pin the SHA printed by check so a later agent commit cannot enter the merge
reviewed=$(git rev-parse agent/A02)
git diff --stat integration/kglab..."$reviewed"
git diff integration/kglab..."$reviewed"
# Confirm the same SHA passed the check, review and tests
git merge --no-ff --no-edit -m "Merge A02 into integration" "$reviewed"
```

- `check A02` rejects missing or empty work, dirty local worktrees, out-of-scope files, whitespace errors and a Git merge conflict against the current integration tip. `check 0` checks all four pending branches individually before the first merge. Use single IDs during partial integration. The check never merges or updates a branch. It cannot prove behavioral compatibility.
- If a task needs another result in the same wave, merge the prerequisite first. With the dependent agent paused and its work committed, the coordinator can run `git merge --no-edit integration/kglab` **in the dependent worktree**. Have the worker finish its combined tests, then repeat the review. Do not resolve conflicts by automatically preferring either side.
- Use `--no-ff` merges into integration. The launcher checks prior task tips are merged side branches, so squashing, deleting refs early or fast-forwarding can block the next wave. Run the [wave checkpoints](docs/implementation-plan.md#suggested-integration-checkpoints), then run `python3 tools/agent_worktrees.py start 1` for the next row. Repeat through wave 4.
- For two machines, share the same integration commit through your normal authorized Git workflow. Each maintainer starts **only their assigned IDs** on their own machine. Fetch the teammate's commits before review. With no local task branch, the helper accepts a fetched `origin/agent/<ID>` ref. Substitute that ref in `git rev-parse` above. When both refs exist, the helper reads the local one. If the coordinator already created an unused local worktree, confirm it is clean and has no independent work, then fast-forward it with e.g. `git -C ../kglab-worktrees/B01 merge --ff-only origin/agent/B01`. Stop on divergence and coordinate with the owner. Verify the SHA against the handoff. Synchronize both integration checkouts and all prior task refs between waves. No remote is required on a single machine.
- Keep task files in sync by editing the master plan only between waves and using `python3 tools/agent_brief.py --sync` followed by `--check`. Commit the plan and generated briefs together. The checker rejects overlapping file or directory ownership within a wave.

After the [release checks](docs/implementation-plan.md#release-check) pass, preview `git merge-tree --write-tree main integration/kglab`. Review the combined diff against the latest main. Integrate any new main changes and repeat verification before the final reviewed merge or pull request. Remove only clean, merged worktrees with `git worktree remove <path>` after handoff. No forced cleanup.
