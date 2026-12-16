.PHONY: tests architecture build

UNIT_DIRS = glide tests/unit
FUNCTIONAL_DIRS = tests/functional

venv:
	uv sync --all-groups

venv-doc:
	uv sync --group doc

pre-commit:
	uv run prek run --all-files

lint:
	uv run ruff check --fix

type-check:
	uv run ty check
	
unit-tests:
	uv run pytest $(UNIT_DIRS) -vsx

functional-tests:
	uv run pytest $(FUNCTIONAL_DIRS) -vsx

check-landing-fixtures:
	uv run python docs/landing/tests/generate_fixtures.py
	git diff --exit-code docs/landing/tests/fixtures.json

tests: unit-tests functional-tests check-landing-fixtures

coverage:
	uv run pytest -vsx \
		--cov-branch \
		--cov=glide \
		--cov-report term-missing \
		--cov-report html \
		--cov-report xml \
		$(UNIT_DIRS)

BUILD_DOCS_DIR = build/docs

_sync-doc:
	uv sync --group doc

doc: _sync-doc
	uv run mkdocs serve --strict

doc-fast: _sync-doc
	MKDOCS_EXECUTE_NOTEBOOKS=false uv run mkdocs serve --strict

doc-build: _sync-doc
	MKDOCS_DOCS_DIR=$(BUILD_DOCS_DIR) MKDOCS_EXECUTE_NOTEBOOKS=false uv run mkdocs build --strict --site-dir site

branch:
	@test -n "$(name)" || (echo "Usage: make branch name=<branch-name>"; exit 1)
	git checkout main && git pull && git checkout -b $(name)
  
architecture:
	codegraph sync
	uv run python .codegraph/architecture.py

architecture-modules:
	codegraph sync
	uv run python .codegraph/architecture.py --modules

landing-tests:
	node --test docs/landing/tests/*.mjs

execute-notebooks: _sync-doc
	rm -rf $(BUILD_DOCS_DIR)
	mkdir -p build
	cp -r docs $(BUILD_DOCS_DIR)
	@find $(BUILD_DOCS_DIR) -name "*.ipynb" ! -path "*/generated/*" | while read notebook; do \
		echo "Executing $$notebook..."; \
		if ! uv run papermill "$$notebook" "$$notebook.executed" > /tmp/nb_$$.log 2>&1; then \
			cat /tmp/nb_$$.log | grep -v -E "(UserWarning|Executing:|Output Notebook|warnings.warn)"; \
			exit 1; \
		fi; \
		mv "$$notebook.executed" "$$notebook"; \
	done && printf "execute-notebooks%-47s\033[32mPassed\033[0m\n" | tr ' ' '.'

clean:
	rm -rf .cache
	rm -rf .ruff_cache
	rm -rf .pytest_cache
	rm -rf .coverage coverage.xml htmlcov
	rm -rf site
	rm -rf build/docs
	rm -rf dist
	rm -rf docs/generated_examples
	rm -rf architecture
	find . -type d -name "__pycache__" -exec rm -rf {} +

build:
	rm -rf dist
	uv build

paper:
	docker run --rm -v $(PWD):/data -u $(shell id -u):$(shell id -g) openjournals/inara:latest -o pdf JOSS/paper.md

bump-major:
	uv run bump-my-version bump major

bump-minor:
	uv run bump-my-version bump minor

bump-patch:
	uv run bump-my-version bump patch
