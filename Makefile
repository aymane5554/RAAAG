.PHONY: test test-unit test-integration

test:
	python -m pytest

test-unit:
	python -m pytest tests/unit tests/property

test-integration:
	python -m pytest -m integration tests/integration
