---
name: dependabot
description: Handle open dependabot PRs automatically. Finds the oldest open dependabot PR, classifies it, applies the version bump to the branch, merges main to eliminate conflicts, and posts a summary comment. Merging is left to the maintainer. Use this skill whenever the user says "handle dependabot PRs", "take care of dependabot", "process dependabot updates", "triage dependabot", "deal with dependabot", or anything similar about pending dependabot pull requests.
---

## Overview

Processes the oldest open dependabot PR and makes it ready for maintainer review. Applies the dependency bump to the branch first, then merges the latest main to ensure the branch is conflict-free.

**Dependency types, simplest first:**
- **Indirect-python**: transitive dep, not in `pyproject.toml` — regenerate the lock file only.
- **Direct, other group** (`dev`, `doc`, ...): declared in `pyproject.toml` but not SPEC 0-governed — bump the version constraint and regenerate the lock file freely.
- **GitHub Actions**: an action pinned in a workflow file (e.g. `actions/checkout@v4`) — bump the pinned version across workflow files.
- **Direct, `[project].dependencies`**: a SPEC 0-governed runtime dependency — see "Determining the floor" in 3b before touching the version constraint.

Merging is left to the maintainer.

This skill assumes one package per dependabot PR, which is what `.github/dependabot.yml` currently produces (no `groups:` entry configured for the `uv` ecosystem). If `groups:` is ever added there, Step 2's classification (which reads a single package name out of the PR title) needs revisiting first.

### Workflow diagram

```mermaid
flowchart TD
    A[Step 1: list open dependabot PRs] --> B{Any open?}
    B -- no --> STOP_NONE[Stop: report none found]
    B -- yes --> C[Pick lowest PR number]
    C --> D[Step 2: classify the package]
    D --> CONFIRM{Ask: ready to process?}
    CONFIRM --> F[3a: checkout headRefName]

    F --> E1{Where is it declared?}
    E1 -- "not in pyproject.toml" --> G1["3b: make venv (lock refresh only)"]
    E1 -- "dev/doc group" --> G2["3b: uv add --group, freely + make venv"]
    E1 -- "pinned in a workflow file" --> G4["3b: bump version across workflow files"]
    E1 -- "project.dependencies" --> H1["Fetch the SPEC 0 chart for package"]

    H1 --> H2{Covered by the chart?}
    H2 -- no --> G2b["No floor to enforce: bump freely<br/>to dependabot's target, like dev/doc"]
    H2 -- yes --> I{"current constraint == floor?"}
    I -- yes --> J1["3b: pyproject.toml/installation.md untouched<br/>uv lock --upgrade-package + make venv"]
    I -- "no (above or below)" --> J2["3b: uv add package>=floor<br/>+ make venv<br/>+ update installation.md bullet"]

    G1 --> K
    G2 --> K
    G4 --> K
    G2b --> K
    J1 --> K
    J2 --> K
    K["3c: commit the bump"] --> L["3d: merge origin/main"]
    L --> M["Unconditional check: pyproject.toml and<br/>installation.md still agree on every bound"]
    M --> N{Conflicts?}
    N -- no --> P["3f: push"]
    N -- yes --> O["Resolve per file type:<br/>pyproject.toml / uv.lock / workflows / installation.md"]
    O --> O1["3e: commit the merge resolution"]
    O1 --> P
    P --> Q["3g: post PR comment"]
    Q --> R["3h: return to main"]
    R --> S["Step 4: final summary"]

    STOP_NONE --> END["end"]
    S --> END2["end"]
```

**Known limitation:** CLAUDE.md asks for the floor valid "for the quarter of the next release," but this skill reads the SPEC 0 chart for *today's* quarter — it has no notion of when the next GLIDE release is planned. Near a quarter boundary, with a release imminent, the computed floor can sit one step behind what that release should ship with. Not auto-corrected; a maintainer cutting a release near a boundary should check the chart by hand.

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
- **github-actions**: owner/action pattern (e.g. `actions/checkout`) — its version is pinned in a workflow file, not in `pyproject.toml`.

Print the classification and target version, then ask: *"Ready to process this PR?"* Wait for confirmation before touching any branch.

### Step 3 — Process the PR branch

#### 3a. Check out the branch

```bash
git fetch origin
git checkout <headRefName>
```

#### 3b. Apply the version bump

**Indirect-python PR:** no `pyproject.toml` change. Regenerate the lock file only:

```bash
make venv
```

**Direct PR, `[dependency-groups] dev` or `doc`:** these aren't SPEC 0-governed — bump freely:

```bash
uv add --group dev "<package>>=<target-version>"   # or --group doc
make venv
```

**GitHub Actions PR:** replace the old pinned version with the new one across all workflow files:

```bash
perl -pi -e 's|<action>@<old-version>|<action>@<new-version>|g' .github/workflows/*.yml
```

**Direct PR, `[project].dependencies`:** `pyproject.toml`'s lower bound documents what GLIDE promises its *users* — raising it past what SPEC 0 requires can break an install for someone pinned to the declared minimum, so it must track the floor exactly, never past it. `uv.lock` is a different thing: it pins what GLIDE's own CI and developers run, so there's no reason to hold it back — it should always track the newest release dependabot found, regardless of the floor. (The CI compatibility matrix added in #559 already exercises both ends: `resolution: lowest-direct` against the `pyproject.toml` floor, and the newest against `uv.lock`, so letting the lock run ahead of the floor doesn't leave the floor untested.) `numpy>=2.5.5` landed in #540 precisely because this distinction wasn't made: the skill let dependabot's suggested patch raise `pyproject.toml`'s floor itself, instead of only `uv.lock`.

**Determining the floor:** fetch <https://scientific-python.org/specs/spec-0000/> and read its support-window chart for `<package>`.

- **`<package>` isn't on the chart:** there's no SPEC 0 floor to enforce on `pyproject.toml` — bump both it and the lock freely to dependabot's target version, same as the `dev`/`doc` case above.
- **`<package>` is on the chart:** find the oldest minor version whose support window still covers today; call it `<floor>`.

**Current `pyproject.toml` constraint doesn't already equal `<floor>`** (the common case: it's older; or rarer, it has drifted above the floor from a past overshoot): fix it either way:

```bash
uv add "<package>>=<floor>"
make venv
```

(`uv add` re-resolves `uv.lock` to the newest version allowed by the new constraint, so this already gives developers the release dependabot found. Lowering an overshot floor back down doesn't force-downgrade anything actually installed — `uv` still resolves `uv.lock` to the newest version satisfying the constraint, it just restores the *declared* minimum to what SPEC 0 requires.)

**Current `pyproject.toml` constraint already exactly `<floor>`:** leave it and `installation.md` untouched — but still refresh `uv.lock` to the release dependabot found, since the floor governs what users are promised, not what the lock pins:

```bash
uv lock --upgrade-package <package>
make venv
```

Either way, continue with the rest of Step 3 — there's no "nothing to do" exit for this case: at minimum, `uv.lock` always changes.

CLAUDE.md also requires `docs/getting-started/installation.md` to list the same lower bound as `pyproject.toml`. Each runtime dependency has exactly one bullet there of the form `- [<package>](<url>) >= <version>`; find the bullet starting with `- [<package>]` and replace the version after `>= ` with `<floor>`, leaving the link text and URL unchanged — only when `pyproject.toml` itself changed. Note in the Step 3g comment that this is a documented minimum-version change and the maintainer should consider a `CHANGELOG.md` entry under `[Next release]` (do not add the entry yourself).

Preserve the existing constraint operator in all cases.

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

Whether or not this produces conflicts, before continuing: confirm `pyproject.toml` and `docs/getting-started/installation.md` list the same lower bound for every `[project].dependencies` package, and fix `installation.md` now if they don't. This check is unconditional — run it on a clean merge too, not only when a conflict touched one of the two files.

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

#### 3g. Post a comment

Template:

```
Processed by the dependabot skill.

Changes applied to this branch:
- `pyproject.toml`: bumped `<package>` from `<old-constraint>` to `>=<floor>` (group: `<group>`)
- `uv.lock`: deleted and regenerated via `make venv`
- `.github/workflows/`: updated `<action>` from `<old-version>` to `<new-version>`
- `docs/getting-started/installation.md`: updated the documented `<package>` minimum to `<floor>` to match `pyproject.toml`

Merged latest main. Ready for maintainer review.
```

Rules:
- Omit sections that are empty (no Python entry, no GHA entry, no installation.md entry).
- If `docs/getting-started/installation.md` was updated, add: `Note: this changes the minimum supported version of <package>, so it likely needs a CHANGELOG.md entry under [Next release].`
- If the merge resolved conflicts, add: `Note: conflicts in <files> were resolved automatically.`
- If the branch was already up-to-date with main, omit the "Merged latest main" line.
- If `<package>`'s bound was *lowered* back to the floor (it had drifted above what SPEC 0 requires), say so instead of calling it a bump: `Note: <package>'s declared minimum was reset from <old-constraint> to >=<floor> — it had drifted above the SPEC 0 floor; this skill keeps [project].dependencies bounds pinned to the floor exactly.`
- If `pyproject.toml`'s constraint already equaled `<floor>` (only `uv.lock` changed), replace the first and last bullets with: `- \`pyproject.toml\` / \`docs/getting-started/installation.md\`: unchanged — \`<package>\`'s \`>=<floor>\` bound already matches the SPEC 0 floor` and `- \`uv.lock\`: refreshed \`<package>\` to \`<new-version>\` for developers (the SPEC 0 floor governs what users are promised, not what the lock pins)`.

```bash
gh pr comment <number> --body "<comment body>"
```

#### 3h. Return to main

```bash
git checkout main
```

### Step 4 — Final summary

Print the PR number, package/action name, type (direct / indirect-python / github-actions), and outcome (e.g. "processed and pushed", "processed and pushed: pyproject.toml unchanged, uv.lock refreshed", or "failed: <reason>").

---

## Important constraints

- **Confirm before acting.** Wait for user confirmation after Step 2.
- **Process first, merge second.** Apply the version bump and commit before merging main.
- **Never merge.** Leave approvals and merging to the maintainer.
- **Never force-push.**
- **Preserve constraint operators.** Never change `>=` to `==` or vice versa.
- **Keep installation.md in sync.** Whenever a `[project].dependencies` lower bound changes in `pyproject.toml`, update `docs/getting-started/installation.md` in the same commit, per CLAUDE.md. Never edit `CHANGELOG.md` yourself for this — only flag it in the Step 3g comment.
- **A `[project].dependencies` bound is pinned exactly to the SPEC 0 floor — never above it, never below it.** It documents what GLIDE promises its users, so never raise it to dependabot's suggested version: look up the floor first (3b) and set `pyproject.toml` to *that*, whether the current bound is older or (from a past overshoot) newer. A package not on the chart has no floor to enforce: bump it freely, like a non-SPEC0 dependency.
- **`uv.lock` always tracks the newest release, independent of the floor.** It pins what GLIDE's own CI and developers run, not what's promised to users, so it's refreshed to dependabot's target every time — even on a PR where `pyproject.toml`'s floor doesn't change. There's no scenario where a `[project].dependencies` dependabot PR produces no change at all.
- **Oldest PR first.** Always select the PR with the lowest number, and process only that single PR per invocation — if others remain open, list them in the Step 4 summary but leave them for a separate invocation, even if the user asks to keep going.
