# Which backend the dev container runs: cpu (default) or cuda
onnx_variant := env("ONNX_VARIANT", "cpu")
_profile := if onnx_variant =~ '^(cpu|cuda)$' { onnx_variant + "-dev" } else { error("ONNX_VARIANT must be 'cpu' or 'cuda', got '" + onnx_variant + "'") }
_compose := "docker compose -f docker/compose.yaml --profile " + _profile

# Show available commands
default:
    @just --list

# Run all checks
check: check-format check-lint check-type

# Verify code formatting
check-format:
    uv run ruff format --check .

# Run linting checks
check-lint:
    uv run ruff check .

# Run type checking
check-type:
    uv run ty check

# Auto-format and auto-fix all issues
fix: fix-format fix-lint

# Auto-format code
fix-format:
    uv run ruff format .

# Auto-fix linting issues
fix-lint:
    uv run ruff check --fix .

# Run all tests with coverage
test:
    uv run pytest --cov=src/parakeet_asr --cov-report=term-missing

# Run only unit tests
test-unit:
    uv run pytest tests/unit/

# Run only integration tests
test-integration:
    uv run pytest tests/integration/

# Start dev environment (builds image if needed); ONNX_VARIANT=cuda for the GPU one
docker-up:
    {{_compose}} up -d --build

# Stop dev environment
docker-down:
    {{_compose}} down

# View container logs (pass args like: -f, --tail=50, etc.)
docker-logs *ARGS:
    {{_compose}} logs {{ARGS}}

# Rebuild and restart dev environment
docker-restart:
    {{_compose}} up -d --build --force-recreate
