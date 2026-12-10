# Run `make <target>` from the project root with the virtual environment active.
PYTHON ?= python

.PHONY: setup data

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:
	$(PYTHON) scripts/download_data.py

.PHONY: features test

features:
	$(PYTHON) -m pdm.features

test:
	$(PYTHON) -m pytest -q

.PHONY: labels

labels:
	$(PYTHON) -m pdm.labels
	$(PYTHON) -m pdm.split
