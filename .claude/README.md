# Claude adapter

Shared project instructions live in [`AGENTS.md`](../AGENTS.md), loaded through
root [`CLAUDE.md`](../CLAUDE.md)'s `@AGENTS.md` import. Read the current
[`HANDOFF.md`](../HANDOFF.md) on startup and maintain it under the shared rules.

Canonical references and workflows live in [`.agents/`](../.agents/).
The entries under `skills/` are relative symlinks to `.agents/skills/justrelax-*`;
edit their canonical targets. The former `rules/` copies are retired so both
clients follow the same guidance. Personal `settings.local.json` is not shared.

See [guidance maintenance](../.agents/README.md) for skill-name migration,
Windows symlink prerequisites, discovery limits, and fresh-session checks.
