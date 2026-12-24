"""Citations must name the uploaded file, not the server's temporary copy."""
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge.api.routes.ingest import router


@pytest.mark.parametrize("sent_title, expected", [("", "graph-notes"), ("My Title", "My Title")])
def test_untitled_upload_takes_the_uploaded_filename(sent_title, expected):
    app = FastAPI()
    app.include_router(router)
    ingest = AsyncMock(return_value=1)

    with patch("forge.api.routes.ingest.ingest_chunks", ingest):
        response = TestClient(app).post(
            "/api/ingest/documents",
            files={"file": ("graph-notes.txt", b"Graphs connect experts.", "text/plain")},
            data={"title": sent_title},
        )

    assert response.json()["title"] == expected
    assert ingest.call_args.kwargs["title"] == expected
