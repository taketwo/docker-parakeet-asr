# Parakeet ASR — Project Guidelines

Container serving NVIDIA's Parakeet TDT 0.6B v3 over an OpenAI-compatible HTTP endpoint, with VAD-based chunking of long audio.

## Change Management

**NEVER commit changes without explicit instruction from the user.**

1. **Commits** — Wait for the user to explicitly ask you to commit.
2. **Staging** — NEVER use `git add -A` or `git add .`. If uncertain which files to stage, list the files you intend to stage for confirmation.
3. **Branches** — Never commit directly to `main`; it is protected. If asked to commit while not on a feature branch, STOP and ask permission to create one and what to name it. Use descriptive names: `feat/vad-packer`, `fix/empty-chunk-guard`.
4. **Pull requests** — Only create PRs when the user explicitly asks. CI must pass (format, lint, type check, tests, docker build).
5. **Review first** — Always give the user time to review changes before any git operations.

## Commits

Format:

```
<type>[optional scope]: <description>

[optional body]
```

**Types** — `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.

**Scopes** (optional but recommended) — `server`, `engine`, `vad`, `packer`, `audio`, `settings`, `docker`, `ci`, `deps`.

**CRITICAL: Do NOT include ANY attribution footers in commit messages.** No `Co-Authored-By`, no `Generated with Claude Code`, no emoji, no attribution of any kind. The message ends after the body.

## Development

Use `just` recipes rather than running commands directly. **If a recipe is missing for a common task, add it to the justfile** rather than documenting manual commands.

- `just` — Show all available commands
- `just check` — Run all checks (format, lint, type); mimics CI
- `just fix` — Auto-format and auto-fix all issues
- `just test` / `just test-unit` / `just test-integration` — Run tests
- `just docker-up` / `just docker-down` / `just docker-logs` / `just docker-restart` — Manage the dev container

Add dependencies with `uv add <package>`, dev dependencies with `uv add --dev <package>`. No PyTorch, no NeMo — the whole point is a torch-free ONNX runtime path.

### Linting

Ruff runs with **ALL diagnostics enabled** (with a few exceptions in `pyproject.toml`). Type checking uses `ty`.

1. **Try to fix first** — most diagnostics point to real issues or better patterns.
2. **Ignore hierarchy** (in order of preference): line-level `# noqa: <code>`, then file-level `# ruff: noqa: <code>`, then `lint.per-file-ignores`, then `lint.ignore`.
3. **ALL ignores require explicit user permission** — NEVER add any ignore without asking first.

## Framework & Library Standards

- **Pydantic v2 / pydantic-settings** — Use `model_config = SettingsConfigDict(...)`, not `class Config`.
- **FastAPI** — Use `Annotated[..., Depends(...)]` for dependencies. Runtime type imports need `# noqa: TC002/TC003`.
- **Python 3.14** — Unparenthesized `except A, B:` is valid (PEP 758), not the removed Python 2 capture syntax. Don't "fix" it.
