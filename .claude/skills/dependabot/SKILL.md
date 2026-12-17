---
name: dependabot
description: Handle open dependabot PRs automatically. Finds the oldest open dependabot PR, classifies it, applies the version bump to the branch, merges main to eliminate conflicts, and posts a summary comment. Merging is left to the maintainer. Use this skill whenever the user says "handle dependabot PRs", "take care of dependabot", "process dependabot updates", "triage dependabot", "deal with dependabot", or anything similar about pending dependabot pull requests.
---

## Overview

Processes the oldest open dependabot PR and makes it ready for maintainer review. Applies the dependency bump to the branch first, then merges the latest main to ensure the branch is conflict-free.

**Dependency types:**
- **Direct**: declared in `pyproject.toml` — bump the version constraint and regenerate the lock file. If the package is in `[project].dependencies`, this is also a SPEC 0-governed bound: see 3b for the extra check before bumping, and for keeping `docs/getting-started/installation.md` in sync.
- **Indirect-python**: transitive dep, not in `pyproject.toml` — regenerate the lock file only.
- **GitHub Actions**: bump the action version in workflow files.

Merging is left to the maintainer.

---

## Workflow

### Step 1 — Discover open dependabot PRs

```bash
gh pr list --author app/dependabot --state open --json number,title,headRefName,url --jq 'sort_by(.number)'
```

Stop and report if no PRs are found. Select the one with the **lowest PR number** as the target.

### Step 2 — Classify the PR

Extract the package name (token after "Bump", lowercased). Search `pyproject.toml` (`[project].dependencies` and all `[dependency-groups]` keys) for that name (case-insensitive):

- **direct**: found — note the group (`project`, `dev`, `doc`, etc.) and current constraint (e.g. `>=0.0.53`).
- **indirect-python**: Python package, not found in `pyproject.toml`.
- **github-actions**: owner/action pattern (e.g. `actions/checkout`).

Print the classification and target version, then ask: *"Ready to process this PR?"* Wait for confirmation before touching any branch.

### Step 3 — Process the PR branch

#### 3a. Check out the branch

```bash
git fetch origin
git checkout <headRefName>
```

#### 3b. Apply the version bump

**Direct PR, `[dependency-groups] dev` or `doc`:** these aren't SPEC 0-governed — bump freely:

```bash
uv add --group dev "<package>>=<target-version>"   # or --group doc
make venv
```

**Direct PR, `[project].dependencies`:** CLAUDE.md requires these lower bounds to track the SPEC 0 floor, never older than it — but SPEC 0 is a floor, not a ceiling, so a bound that already sits at or above the floor is not a drift to "fix". Before bumping, fetch <https://scientific-python.org/specs/spec-0000/> and read its support-window chart for `<package>`: find the oldest minor version whose support window still covers today.

**Current `pyproject.toml` constraint already at or above that floor:** the bump isn't required by SPEC 0. Don't touch `pyproject.toml`, `uv.lock`, or `installation.md`. Close the dependabot PR without merging instead:

```bash
gh pr close <number> --comment "Not merging: \`pyproject.toml\`'s current \`<package><old-constraint>\` already satisfies SPEC 0's floor for this quarter (\`>=<spec0-floor>\`). This skill only raises \`[project].dependencies\` floors when SPEC 0 requires it. Closing without merging."
```

Skip the rest of Step 3 for this PR and go straight to Step 4.

**Current `pyproject.toml` constraint older than that floor:** bump it to restore compliance:

```bash
uv add "<package>>=<target-version>"
make venv
```

CLAUDE.md also requires `docs/getting-started/installation.md` to list the same lower bound as `pyproject.toml`. Each runtime dependency has exactly one bullet there of the form `- [<package>](<url>) >= <version>`; find the bullet starting with `- [<package>]` and replace the version after `>= ` with `<target-version>`, leaving the link text and URL unchanged. Note in the Step 3g comment that this is a documented minimum-version change and the maintainer should consider a `CHANGELOG.md` entry under `[Next release]` (do not add the entry yourself).

Preserve the existing constraint operator in all cases.

**Indirect-python PR:** no `pyproject.toml` change. Regenerate the lock file only:

```bash
make venv
```

**GitHub Actions PR:** replace the old version with the new across all workflow files:

```bash
perl -pi -e 's|<action>@<old-version>|<action>@<new-version>|g' .github/workflows/*.yml
```

If `make venv` fails, check out `main`, record the failure, notify the user, and stop.

#### 3c. Commit the version bump

```bash
git add pyproject.toml uv.lock .github/workflows/ docs/getting-started/installation.md
git commit -m "chore: apply dependabot update"
```

If `git commit` says "nothing to commit", note it and continue to 3d.

#### 3d. Merge main

```bash
git merge origin/main
```

If the merge is clean (no conflicts) or already up-to-date, skip to 3f.

If there are conflicts, resolve each type as follows:

**`pyproject.toml` conflicts:** for each conflict block, compare the version strings from both sides and keep the higher version. Remove all conflict markers.

```bash
git add pyproject.toml
```

**`uv.lock` conflicts:** always resolve by regenerating:

```bash
make venv
git add uv.lock
```

**`.github/workflows/` conflicts:** for each conflict block, keep the higher version string. Remove all conflict markers.

```bash
git add .github/workflows/
```

**`docs/getting-started/installation.md` conflicts:** don't hand-resolve the diff. Once `pyproject.toml`'s own conflicts are settled, regenerate each `[project].dependencies` bullet straight from the resolved `pyproject.toml`, so the two files can't disagree. Remove all conflict markers.

```bash
git add docs/getting-started/installation.md
```

Before continuing, confirm `pyproject.toml` and `docs/getting-started/installation.md` list the same lower bound for every `[project].dependencies` package — whether or not either file had a conflict.

If `make venv` fails during conflict resolution, abort the merge (`git merge --abort`), check out `main`, record the failure, notify the user, and stop.

#### 3e. Commit the merge resolution

Only needed when conflicts were present:

```bash
git commit --no-edit
```

#### 3f. Push

```bash
git push origin <headRefName>
```

If push is rejected, check out `main`, record the failure, notify the user, and stop.

#### 3g. Post a comment

Template:

```
Processed by the dependabot skill.

Changes applied to this branch:
- `pyproject.toml`: bumped `<package>` from `<old-constraint>` to `>=<target>` (group: `<group>`)
- `uv.lock`: deleted and regenerated via `make venv`
- `.github/workflows/`: updated `<action>` from `<old-version>` to `<new-version>`
- `docs/getting-started/installation.md`: updated the documented `<package>` minimum to `<target-version>` to match `pyproject.toml`

Merged latest main. Ready for maintainer review.
```

Rules:
- Omit sections that are empty (no Python entry, no GHA entry, no installation.md entry).
- If `docs/getting-started/installation.md` was updated, add: `Note: this changes the documented minimum version for <package> — consider a CHANGELOG.md entry under [Next release].`
- If the merge resolved conflicts, add: `Note: conflicts in <files> were resolved automatically.`
- If the branch was already up-to-date with main, omit the "Merged latest main" line.

```bash
gh pr comment <number> --body "<comment body>"
```

#### 3h. Return to main

```bash
git checkout main
```

### Step 4 — Final summary

Print the PR number, package/action name, type (direct / indirect-python / github-actions), and outcome (e.g. "processed and pushed", "closed without merging: SPEC 0 floor already satisfied", or "failed: <reason>").

---

## Important constraints

- **Confirm before acting.** Wait for user confirmation after Step 2.
- **Process first, merge second.** Apply the version bump and commit before merging main.
- **Never merge.** Leave approvals and merging to the maintainer.
- **Never force-push.**
- **Preserve constraint operators.** Never change `>=` to `==` or vice versa.
- **Keep installation.md in sync.** Whenever a `[project].dependencies` lower bound changes in `pyproject.toml`, update `docs/getting-started/installation.md` in the same commit, per CLAUDE.md. Never edit `CHANGELOG.md` yourself for this — only flag it in the Step 3g comment.
- **SPEC 0 is a floor, not a ceiling.** Never raise a `[project].dependencies` bound just because dependabot suggests it. Check the live SPEC 0 support-window chart first (3b) and only bump when the current bound has actually fallen below it; otherwise close the PR without merging.
- **Oldest PR first.** Always select the PR with the lowest number, and process only that single PR per invocation — if others remain open, list them in the Step 4 summary but leave them for a separate invocation, even if the user asks to keep going.
