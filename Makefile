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

.PHONY: mlflow train

# Local MLflow server with the same store layout as the docker-compose service.
mlflow:
	$(PYTHON) -m mlflow server --host 127.0.0.1 --port 5000 \
		--backend-store-uri sqlite:///mlruns/mlflow.db \
		--artifacts-destination ./mlartifacts

train:
	$(PYTHON) -m pdm.train

.PHONY: ablation

ablation:
	$(PYTHON) scripts/ablation.py

.PHONY: api docker-up

api:
	$(PYTHON) -m uvicorn api.main:app --reload --port 8000

docker-up:
	docker compose up --build

.PHONY: drift

drift:
	$(PYTHON) -m monitoring.drift

.PHONY: dashboard

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

.PHONY: mcp mcp-inspector

mcp:
	$(PYTHON) -m mcp_server.server

mcp-inspector:
	npx @modelcontextprotocol/inspector $(PYTHON) -m mcp_server.server
