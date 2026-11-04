.PHONY: help install test lint security-scan privacy-scan redteam claim-lint verify-safety verify-release smoke clean

PYTHON := python
PIP := pip

help:
	@echo "MEM Research Framework — Available Commands:"
	@echo ""
	@echo "  make install          Install package in editable mode"
	@echo "  make test             Run full test suite"
	@echo "  make lint             Run linters (ruff + black + mypy)"
	@echo "  make security-scan    Run dependency vulnerability scan"
	@echo "  make privacy-scan     Run privacy scanner on data directory"
	@echo "  make redteam          Run red-team adversarial tests"
	@echo "  make claim-lint       Run claim linter on all outputs"
	@echo "  make verify-safety    Run all safety verifications"
	@echo "  make verify-release   Run release gate verification"
	@echo "  make smoke            Run CPU-only smoke tests"
	@echo "  make clean            Remove generated artifacts"
	@echo ""

install:
	$(PIP) install -e ".[dev]"

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/
	black --check src/ tests/
	mypy src/mem/ --ignore-missing-imports

security-scan:
	$(PYTHON) -m mem.cli security-scan --config configs/base.yaml

privacy-scan:
	$(PYTHON) -m mem.cli privacy-scan --config configs/base.yaml

redteam:
	$(PYTHON) -m pytest tests/redteam/ -v --tb=short

claim-lint:
	$(PYTHON) -m mem.cli claim-lint --config configs/base.yaml

verify-safety: lint test security-scan privacy-scan redteam claim-lint
	@echo "All safety verifications passed."

verify-release:
	$(PYTHON) -m mem.cli verify-release --config configs/base.yaml

smoke:
	$(PYTHON) -m pytest tests/smoke/ -v --tb=short

test-hardened:
	$(PYTHON) -m pytest tests/edge_cases/ -v --tb=short

	rm -rf .pytest_cache
	rm -rf __pycache__
	rm -rf src/mem/__pycache__
	rm -rf tests/__pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
