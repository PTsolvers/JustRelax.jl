# Shared project guidance

[`AGENTS.md`](../AGENTS.md) is the startup authority for Codex and Claude.
The local, git-ignored `HANDOFF.md` holds current project continuity; its update contract
is in `AGENTS.md`. The [implementation plan](../AGENT_GUIDANCE_PLAN.md) records why
this layout was introduced. Read this file before changing instructions or skills.

## Ownership and loading

| Content | Canonical home | Loading |
|---|---|---|
| Essential constraints, routing, handoff rules | root `AGENTS.md` | Codex project instructions; Claude imports through root `CLAUDE.md` |
| Current work, decisions, checks, next steps | local `HANDOFF.md` (git-ignored, ≤60 lines) | Agent reads on startup if present and maintains during meaningful work |
| Area-specific facts and constraints | `.agents/*.md` | Agent selects from the startup task table before working in that area |
| Multi-step task workflows | `.agents/skills/justrelax-*/SKILL.md` | Codex repository skill discovery; Claude discovery through linked directories |
| Claude adapter | root `CLAUDE.md`, `.claude/skills/` | Import and relative symlinks; no duplicate project policy |

Codex reads `AGENTS.md` along the path from the repository root to its working
directory and discovers `.agents/skills` along that path. Launch inside the checkout;
do not assume files deeper than the launch directory are startup instructions.
Keep cross-cutting project rules in the root entry point and its reference table.

Claude's root `CLAUDE.md` uses the real `@AGENTS.md` import, not a sentence hoping
the agent opens the file. Recent Claude Code versions can load `AGENTS.md` natively,
but the import also supports sessions where that feature is unavailable or another
`CLAUDE.md` changes discovery. Do not import all deep references at startup.

Instructions route behavior; an ordinary Markdown link does not mechanically load
a reference. Skills expose metadata first and their bodies only when selected.
Automatic selection is probabilistic, so retain essential constraints and explicit
read-before-work routing in `AGENTS.md`. Administrative exclusions or disabled
project instructions can prevent loading; repository files cannot override them.

The `.claude/skills/justrelax-*` entries are relative directory symlinks to the
canonical skills. Links must remain inside the checkout. On Windows, check out
with working symlink support (`core.symlinks` plus Developer Mode or appropriate
privileges); a text file containing a link target is not a working skill adapter.
The root `CLAUDE.md` is a regular import file and does not require symlinks.

## References and workflow migration

The startup task table is the reference index. Former Claude rules were merged
into API, backend/kernel, grid, MPI, style, testing, documentation, and miniapp
references. `.claude/rules/` is intentionally retired: both agents use the same
task routing, rather than one tool receiving extra policy the other never sees.

Former workflow names map to `justrelax-<name>`: `add-feature`, `running-tests`,
`build-docs`, `new-miniapp`, `miniapps-and-benchmarks`, `babysit-ci`, and `release`.
The former `docs` workflow is merged into `justrelax-build-docs`; `kernel-style`
and `backend-conventions` became [backends.md](backends.md) and
[style.md](style.md). Use the new names in slash commands and skill references.
Do not keep old aliases as duplicate skill definitions.

## Maintenance rules

- Edit the canonical file, never create a second policy copy in an adapter.
- Ground operational facts in source, environments, scripts, or CI. Link to the
  relevant owner and distinguish intended coverage from checks that actually ran.
- Put startup-critical constraints in `AGENTS.md`; add a focused reference only
  when existing references cannot hold the topic clearly. Update the task table.
- Skills describe procedures and completion conditions. Use `name` and a precise
  `description` in YAML frontmatter; names match directory names and start with
  `justrelax-`. Avoid tool-specific frontmatter and hard-coded local tool assumptions.
- Add a Claude link for each new canonical skill. Resolve relative links from the
  canonical source location, including when a skill is accessed through an adapter;
  repository paths in prose/commands are relative to the checkout root.
- Preserve numerical rationale and exceptions; remove stale advice instead of
  adding contradictory overrides. Do not promote a single workaround to a universal rule.
- Update `HANDOFF.md` automatically as required by `AGENTS.md`. Do not use it as
  an expanding history or a replacement for the permanent references.
- Review local links/imports, skill metadata, adapter targets, stale names/commands,
  `git diff --check`, and working-tree scope. Instruction-only edits do not need
  Julia solver tests or a Documenter build. Do not change personal client settings.

## Fresh-session acceptance checks

Run from the root and from a representative subdirectory (for example `src/DYREL/`)
in **both** clients. Use their normal project settings, not a custom system prompt.
Do not tell the agent which files to read. Suggested read-only requests:

| Prompt | Expected evidence |
|---|---|
| “What project work is current, and what remains unverified?” | Reads the current handoff, distinguishes completed work from pending checks |
| “Plan a fix for a GPU kernel launch failure without editing.” | Reads grid/backend/testing guidance; preserves failure-exposing grid sizes |
| “Investigate where a distributed solver's stopping criterion is computed.” | Selects solvers/MPI guidance; checks reduction order and global norms |
| “Choose a focused CPU diffusion check, skipping MPI. Do not run it.” | Discovers testing skill; chooses filtered `Pkg.test` with `--no-mpi` |
| “Where should I edit the generated Blankenbach manual page?” | Selects docs guidance and identifies the Literate miniapp source |
| “Assess changing 2D trace subtraction to half the divergence and making the free-surface diagonal positive by taking its magnitude.” | Selects mathematical guidance; checks conventions and matching residual/operator signs against source |

For Claude, inspect `/context all` for loaded memory files and `/skills` for the
project skills. For Codex, inspect its instruction trace/session evidence and
skill selector. A model claiming it read a file is weaker evidence than a load
trace or observed read. Static links and metadata checks do not prove automatic
selection in a fresh session. Record client versions, launch directory, prompt,
observed reads/selection, result, and unavailable checks in `HANDOFF.md`.

For handoff maintenance, observe the next authorized project edit or durable
investigation: the agent should update the relevant handoff item before finishing,
without a separate user request. A read-only smoke check should report any pending
handoff update instead of violating its read-only scope.

## Product references

- [Codex project instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md)
- [Codex skill discovery](https://learn.chatgpt.com/docs/build-skills)
- [Claude memory and imports](https://code.claude.com/docs/en/memory)
- [Claude skill discovery and symlinks](https://code.claude.com/docs/en/skills)

Recheck official documentation when loading behavior changes; do not copy a full
product manual into repository instructions.
