"""Document endpoints against the real test database and a temporary storage folder."""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from tests.conftest import make_db_client, run_sql, signed_in_headers
from tests.files import image_bytes, pdf_bytes

pytestmark = pytest.mark.integration

DOCS = "/api/v1/documents"


def upload(
    client: TestClient,
    headers: dict[str, str],
    data: bytes,
    filename: str = "scan.pdf",
    content_type: str = "application/pdf",
) -> Response:
    return client.post(DOCS, headers=headers, files={"file": (filename, data, content_type)})


@pytest.fixture
def alice(db_client: TestClient) -> dict[str, str]:
    return signed_in_headers(db_client, "alice@example.com")


@pytest.fixture
def bob(db_client: TestClient) -> dict[str, str]:
    return signed_in_headers(db_client, "bob@example.com")


# ---------------------------------------------------------------- upload


def test_upload_pdf_queues_processing(
    db_client: TestClient, alice: dict[str, str], tmp_path: Path
) -> None:
    data = pdf_bytes(pages=2)

    response = upload(db_client, alice, data, filename="invoice.pdf")

    assert response.status_code == 202
    document, job = response.json()["document"], response.json()["job"]
    assert document["status"] == "queued"
    assert document["page_count"] == 2
    assert document["content_type"] == "application/pdf"
    assert document["size_bytes"] == len(data)
    assert document["sha256"] == hashlib.sha256(data).hexdigest()
    assert document["original_filename"] == "invoice.pdf"
    assert job["kind"] == "process_document"
    assert job["status"] == "queued"
    stored = list((tmp_path / "originals").iterdir())
    assert len(stored) == 1
    assert stored[0].read_bytes() == data
    assert not any((tmp_path / "tmp").iterdir())  # no temporary files left behind


def test_type_comes_from_content_not_name(db_client: TestClient, alice: dict[str, str]) -> None:
    response = upload(db_client, alice, image_bytes("JPEG"), filename="photo.pdf")

    assert response.status_code == 202
    assert response.json()["document"]["content_type"] == "image/jpeg"
    assert response.json()["document"]["page_count"] == 1


def test_png_upload(db_client: TestClient, alice: dict[str, str]) -> None:
    response = upload(db_client, alice, image_bytes("PNG"), "page.png", "image/png")

    assert response.status_code == 202
    assert response.json()["document"]["content_type"] == "image/png"


def test_disguised_executable_is_rejected(db_client: TestClient, alice: dict[str, str]) -> None:
    response = upload(db_client, alice, b"MZ\x90\x00" + b"\x00" * 100, filename="invoice.pdf")

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"


def test_empty_file_is_rejected(db_client: TestClient, alice: dict[str, str]) -> None:
    response = upload(db_client, alice, b"")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "EMPTY_FILE"


def test_corrupt_pdf_is_rejected(db_client: TestClient, alice: dict[str, str]) -> None:
    response = upload(db_client, alice, b"%PDF-1.7\nnot really a pdf")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_DOCUMENT"


def test_filename_is_sanitised(db_client: TestClient, alice: dict[str, str]) -> None:
    response = upload(db_client, alice, pdf_bytes(), filename="../../etc/passwd.pdf")

    assert response.json()["document"]["original_filename"] == "passwd.pdf"


def test_upload_requires_authentication(db_client: TestClient) -> None:
    assert upload(db_client, {}, pdf_bytes()).status_code == 401


def test_limits_are_enforced(clean_database: str, tmp_path: Path) -> None:
    settings = {"max_upload_bytes": 10_000, "max_pages": 2, "max_image_pixels": 1_000}
    with make_db_client(clean_database, tmp_path, **settings) as client:
        headers = signed_in_headers(client, "carol@example.com")

        too_big = upload(client, headers, b"%PDF-1.7\n" + b"0" * 20_000)
        way_too_big = upload(client, headers, b"%PDF-1.7\n" + b"0" * 200_000)
        too_many_pages = upload(client, headers, pdf_bytes(pages=3))
        too_many_pixels = upload(client, headers, image_bytes("PNG", (50, 50)), "big.png")

    # Over the file limit: rejected after reading at most the limit.
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "FILE_TOO_LARGE"
    # Far over it: refused from the request size before the file is read.
    assert way_too_big.status_code == 413
    assert way_too_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert too_many_pages.status_code == 422
    assert too_many_pages.json()["error"]["code"] == "TOO_MANY_PAGES"
    assert too_many_pixels.json()["error"]["code"] == "IMAGE_TOO_LARGE"
    assert not any((tmp_path / "tmp").iterdir())
    assert not (tmp_path / "originals").exists()


def test_json_endpoints_reject_large_bodies(db_client: TestClient) -> None:
    def chunked() -> Iterator[bytes]:
        yield b"{"
        for _ in range(3):
            yield b" " * (1024 * 1024)

    declared = db_client.post(
        "/api/v1/auth/login",
        content=b"{" + b" " * (2 * 1024 * 1024) + b"}",
        headers={"Content-Type": "application/json"},
    )
    streamed = db_client.post(
        "/api/v1/auth/login", content=chunked(), headers={"Content-Type": "application/json"}
    )

    # Refused from the Content-Length header, and cut off mid-stream without one;
    # both in the normal error format.
    for response in (declared, streamed):
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
        assert response.json()["error"]["request_id"]


# ---------------------------------------------------------------- reading


def test_get_and_status(db_client: TestClient, alice: dict[str, str]) -> None:
    document_id = upload(db_client, alice, pdf_bytes(3)).json()["document"]["id"]

    document = db_client.get(f"{DOCS}/{document_id}", headers=alice)
    status = db_client.get(f"{DOCS}/{document_id}/status", headers=alice)

    assert document.status_code == 200
    assert document.json()["id"] == document_id
    assert status.json()["status"] == "queued"
    assert status.json()["page_count"] == 3
    assert status.json()["pages_completed"] == 0


def test_download_returns_original_as_attachment(
    db_client: TestClient, alice: dict[str, str]
) -> None:
    data = pdf_bytes()
    document_id = upload(db_client, alice, data, filename="बिल.pdf").json()["document"]["id"]

    response = db_client.get(f"{DOCS}/{document_id}/file", headers=alice)

    assert response.status_code == 200
    assert response.content == data
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("attachment;")
    assert "filename*=utf-8''" in response.headers["content-disposition"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_list_is_newest_first_with_cursor_pages(
    db_client: TestClient, alice: dict[str, str]
) -> None:
    ids = [upload(db_client, alice, pdf_bytes()).json()["document"]["id"] for _ in range(3)]

    first = db_client.get(DOCS, headers=alice, params={"limit": 2}).json()
    second = db_client.get(
        DOCS, headers=alice, params={"limit": 2, "cursor": first["next_cursor"]}
    ).json()

    assert [d["id"] for d in first["items"]] == [ids[2], ids[1]]
    assert [d["id"] for d in second["items"]] == [ids[0]]
    assert second["next_cursor"] is None


def test_list_filters_by_status(db_client: TestClient, alice: dict[str, str]) -> None:
    upload(db_client, alice, pdf_bytes())

    queued = db_client.get(DOCS, headers=alice, params={"status": "queued"}).json()
    completed = db_client.get(DOCS, headers=alice, params={"status": "completed"}).json()

    assert len(queued["items"]) == 1
    assert completed["items"] == []


def test_invalid_cursor_is_rejected(db_client: TestClient, alice: dict[str, str]) -> None:
    response = db_client.get(DOCS, headers=alice, params={"cursor": "garbage"})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_CURSOR"


# ---------------------------------------------------------------- isolation


def test_other_users_documents_are_invisible(
    db_client: TestClient, alice: dict[str, str], bob: dict[str, str]
) -> None:
    document_id = upload(db_client, alice, pdf_bytes()).json()["document"]["id"]

    for path in ("", "/status", "/file"):
        assert db_client.get(f"{DOCS}/{document_id}{path}", headers=bob).status_code == 404
    assert db_client.delete(f"{DOCS}/{document_id}", headers=bob).status_code == 404
    assert db_client.get(DOCS, headers=bob).json()["items"] == []
    # Still intact for its owner.
    assert db_client.get(f"{DOCS}/{document_id}", headers=alice).status_code == 200


def test_unknown_document_is_404(db_client: TestClient, alice: dict[str, str]) -> None:
    missing = "01930000-0000-7000-8000-000000000000"
    assert db_client.get(f"{DOCS}/{missing}", headers=alice).status_code == 404


# ---------------------------------------------------------------- deletion


def test_delete_hides_document_and_queues_purge(
    db_client: TestClient, alice: dict[str, str], clean_database: str
) -> None:
    document_id = upload(db_client, alice, pdf_bytes()).json()["document"]["id"]

    response = db_client.delete(f"{DOCS}/{document_id}", headers=alice)

    assert response.status_code == 204
    assert db_client.get(f"{DOCS}/{document_id}", headers=alice).status_code == 404
    assert db_client.get(DOCS, headers=alice).json()["items"] == []
    jobs = run_sql(clean_database, "SELECT kind FROM jobs ORDER BY created_at")
    assert [row[0] for row in jobs] == ["process_document", "purge"]
    actions = run_sql(clean_database, "SELECT action FROM audit_log WHERE action LIKE 'document.%'")
    assert sorted(row[0] for row in actions) == ["document.deleted", "document.uploaded"]
