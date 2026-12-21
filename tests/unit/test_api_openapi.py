import json
from pathlib import Path

from raaag.api.main import app


def test_committed_openapi_schema_matches_application() -> None:
    schema_path = Path(__file__).parents[2] / "docs" / "openapi.json"

    committed_schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert committed_schema == app.openapi()
    assert "/ask" in committed_schema["paths"]
    assert "/documents" in committed_schema["paths"]
    assert "/documents/{document_id}/status" in committed_schema["paths"]
