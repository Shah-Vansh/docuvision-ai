"""Upload through the API, process with the worker, read results through the API."""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docuvision.worker import Worker
from tests.conftest import make_settings, run_sql, signed_in_headers
from tests.fakes import FakeOcr
from tests.files import image_bytes, pdf_bytes, text_pdf_bytes

pytestmark = pytest.mark.integration

DOCS = "/api/v1/documents"


class WorkerHarness:
    def __init__(self, database_url: str, storage_root: Path, ocr: FakeOcr) -> None:
        self.ocr = ocr
        self.settings = make_settings(database_url=database_url, storage_root=storage_root)

    def run_all(self) -> int:
        """Run jobs until the queue is empty; returns how many ran."""

        async def drain() -> int:
            worker = Worker(self.settings, ocr=self.ocr, worker_id="test-worker")
            try:
                count = 0
                while await worker.run_once():
                    count += 1
                return count
            finally:
                await worker.close()

        return asyncio.run(drain())


@pytest.fixture
def ocr() -> FakeOcr:
    return FakeOcr()


@pytest.fixture
def worker(clean_database: str, tmp_path: Path, ocr: FakeOcr) -> Iterator[WorkerHarness]:
    yield WorkerHarness(clean_database, tmp_path, ocr)


@pytest.fixture
def user(db_client: TestClient) -> dict[str, str]:
    return signed_in_headers(db_client, "dana@example.com")


def upload(client: TestClient, headers: dict[str, str], data: bytes, name: str = "doc.pdf") -> str:
    response = client.post(DOCS, headers=headers, files={"file": (name, data, "application/pdf")})
    assert response.status_code == 202, response.text
    document_id: str = response.json()["document"]["id"]
    return document_id


def test_digital_pdf_is_processed_end_to_end(
    db_client: TestClient, user: dict[str, str], worker: WorkerHarness
) -> None:
    document_id = upload(
        db_client, user, text_pdf_bytes([["Invoice INV-42"], ["Second page of the invoice"]])
    )

    assert worker.run_all() == 1

    document = db_client.get(f"{DOCS}/{document_id}", headers=user).json()
    assert document["status"] == "completed"
    assert document["languages"] == ["en"]
    assert document["processed_at"] is not None
    status = db_client.get(f"{DOCS}/{document_id}/status", headers=user).json()
    assert status["pages_completed"] == 2

    page = db_client.get(f"{DOCS}/{document_id}/pages/2", headers=user).json()
    assert page["status"] == "completed"
    assert page["has_text_layer"] is True
    assert page["result"]["source"] == "text_layer"
    assert page["result"]["regions"][0]["lines"][0]["text"] == "Second page of the invoice"
    assert "render" in page["timings"]
    assert worker.ocr.calls == 0  # digital text never touches OCR

    image = db_client.get(f"{DOCS}/{document_id}/pages/1/image", headers=user)
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert image.content[:3] == b"\xff\xd8\xff"


def test_scanned_image_is_ocrd(
    db_client: TestClient, user: dict[str, str], worker: WorkerHarness
) -> None:
    document_id = upload(db_client, user, image_bytes("JPEG", (400, 300)), "photo.jpg")

    worker.run_all()

    document = db_client.get(f"{DOCS}/{document_id}", headers=user).json()
    assert document["status"] == "completed"
    assert document["languages"] == ["en", "hi"]
    lines = db_client.get(f"{DOCS}/{document_id}/pages/1", headers=user).json()["result"][
        "regions"
    ][0]["lines"]
    assert [line["text"] for line in lines] == ["Invoice INV-42", "कुल राशि 500"]


def test_one_failing_page_makes_the_document_partial(
    db_client: TestClient, user: dict[str, str], clean_database: str, tmp_path: Path
) -> None:
    harness = WorkerHarness(clean_database, tmp_path, FakeOcr(fail_calls={2}))
    document_id = upload(db_client, user, pdf_bytes(pages=3))

    harness.run_all()

    document = db_client.get(f"{DOCS}/{document_id}", headers=user).json()
    assert document["status"] == "partial"
    assert document["error_code"] == "SOME_PAGES_FAILED"
    failed = db_client.get(f"{DOCS}/{document_id}/pages/2", headers=user).json()
    assert failed["status"] == "failed"
    assert failed["error_code"] == "PAGE_FAILED"
    assert db_client.get(f"{DOCS}/{document_id}/pages/2/image", headers=user).status_code == 404
    assert db_client.get(f"{DOCS}/{document_id}/pages/3", headers=user).json()["status"] == (
        "completed"
    )


def test_missing_original_fails_without_retrying(
    db_client: TestClient, user: dict[str, str], worker: WorkerHarness, tmp_path: Path
) -> None:
    document_id = upload(db_client, user, pdf_bytes())
    for stored in (tmp_path / "originals").iterdir():
        stored.unlink()

    worker.run_all()

    document = db_client.get(f"{DOCS}/{document_id}", headers=user).json()
    assert document["status"] == "failed"
    assert document["error_code"] == "PROCESSING_FAILED"


def test_page_endpoints_respect_ownership(
    db_client: TestClient, user: dict[str, str], worker: WorkerHarness
) -> None:
    document_id = upload(db_client, user, text_pdf_bytes([["Private text"]]))
    worker.run_all()
    other = signed_in_headers(db_client, "eve@example.com")

    assert db_client.get(f"{DOCS}/{document_id}/pages/1", headers=other).status_code == 404
    assert db_client.get(f"{DOCS}/{document_id}/pages/1/image", headers=other).status_code == 404
    assert db_client.get(f"{DOCS}/{document_id}/pages/9", headers=user).status_code == 404


def test_deleted_document_is_skipped_then_purged(
    db_client: TestClient,
    user: dict[str, str],
    worker: WorkerHarness,
    clean_database: str,
    tmp_path: Path,
) -> None:
    processed = upload(db_client, user, text_pdf_bytes([["Keep then delete"]]))
    worker.run_all()
    skipped = upload(db_client, user, pdf_bytes())

    db_client.delete(f"{DOCS}/{processed}", headers=user)
    db_client.delete(f"{DOCS}/{skipped}", headers=user)
    worker.run_all()

    assert worker.ocr.calls == 0  # the second document was deleted before processing
    assert run_sql(clean_database, "SELECT count(*) FROM documents") == [(0,)]
    assert run_sql(clean_database, "SELECT count(*) FROM pages") == [(0,)]
    assert run_sql(clean_database, "SELECT count(*) FROM jobs") == [(0,)]
    assert not any((tmp_path / "originals").iterdir())
    assert not any((tmp_path / "pages").iterdir())
    purged = run_sql(
        clean_database, "SELECT count(*) FROM audit_log WHERE action = 'document.purged'"
    )
    assert purged == [(2,)]
