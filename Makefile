PYTHON ?= python
WORKSPACE ?= work
FONT ?= Arial

.PHONY: reproduce reproduce-full map check prepare figures tables panels examples smoke
reproduce:
	$(PYTHON) reproduce.py
reproduce-full:
	$(PYTHON) reproduce.py --full
map:
	$(PYTHON) manuscript.py list
check:
	$(PYTHON) manuscript.py --workspace "$(WORKSPACE)" check
prepare:
	$(PYTHON) manuscript.py --workspace "$(WORKSPACE)" prepare
figures:
	$(PYTHON) manuscript.py --workspace "$(WORKSPACE)" --font "$(FONT)" figures
panels:
	$(PYTHON) manuscript.py --workspace "$(WORKSPACE)" panels
tables:
	$(PYTHON) manuscript.py --workspace "$(WORKSPACE)" tables
examples:
	$(PYTHON) run.py --workspace "$(WORKSPACE)" aggregate-figures
smoke:
	$(PYTHON) tests/smoke.py
