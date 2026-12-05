IMAGE ?= yubi-bond-engine
PY ?= python

.PHONY: run test serve bench docker-build local-install local-test local-run local-serve clean

## One command: build (tests gate the image) and run the end-to-end demo.
run: docker-build
	docker run --rm $(IMAGE)

docker-build:
	docker build -t $(IMAGE) .

## Run only the test stage (unit, edge-case, property and QuantLib-parity tests).
test:
	docker build --target test -t $(IMAGE)-test .

## HTTP API + web UI on http://localhost:8000
serve: docker-build
	docker run --rm -p 8000:8000 $(IMAGE) serve --host 0.0.0.0 --port 8000

## Full 100k-bond benchmark
bench: docker-build
	docker run --rm $(IMAGE) bench --n 100000

## Without Docker (Python 3.12)
local-install:
	$(PY) -m venv .venv && .venv/bin/pip install --no-deps -r requirements.lock

local-test:
	PYTHONPATH=src .venv/bin/python -m pytest

local-run:
	PYTHONPATH=src .venv/bin/python -m bondengine demo

local-serve:
	PYTHONPATH=src .venv/bin/python -m bondengine serve

clean:
	rm -rf out .pytest_cache
