# Claude adapter

Shared project instructions live in [`AGENTS.md`](../AGENTS.md), loaded through
root [`CLAUDE.md`](../CLAUDE.md)'s `@AGENTS.md` import. The local `HANDOFF.md`
follows the shared rules there.

Canonical references and workflows live in [`.agents/`](../.agents/).
The entries under `skills/` are relative symlinks to `.agents/skills/justrelax-*`;
edit their canonical targets. `agents/justrelax-test-runner.md` is a
low-cost subagent that runs tests through the canonical testing skill and
returns only results. The former `rules/` copies are retired so both
clients follow the same guidance. Personal `settings.local.json` is not shared.

See [guidance maintenance](../.agents/README.md) for skill-name migration,
Windows symlink prerequisites, discovery limits, and fresh-session checks.
