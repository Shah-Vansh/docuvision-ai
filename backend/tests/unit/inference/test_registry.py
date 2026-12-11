"""Model cards, checksum checks and downloads (from a local file:// URL, no network)."""

import hashlib
from pathlib import Path

import pytest

from docuvision.documents.processing import (
    LAYOUT_MODEL,
    ORIENTATION_MODEL,
    load_layout_model,
    load_orientation_model,
)
from docuvision.inference import fetch as fetch_cli
from docuvision.inference.registry import (
    ModelUnavailableError,
    fetch,
    load_card,
    verified_weights,
)
from tests.conftest import make_settings

WEIGHTS = b"pretend onnx weights"


def write_card(root: Path, source: Path, sha256: str | None = None, name: str = "demo") -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "card.yaml").write_text(
        f"""
name: {name}
version: 1.0.0
task: test
license: MIT
file: model.onnx
sha256: "{sha256 or hashlib.sha256(WEIGHTS).hexdigest()}"
size_bytes: {len(WEIGHTS)}
source:
  repository: example/demo
  revision: abc123
  url: {source.as_uri()}
labels: ["0", "90"]
""",
        encoding="utf-8",
    )


@pytest.fixture
def upstream(tmp_path: Path) -> Path:
    path = tmp_path / "upstream.onnx"
    path.write_bytes(WEIGHTS)
    return path


def test_fetch_downloads_and_verifies(tmp_path: Path, upstream: Path) -> None:
    root = tmp_path / "models"
    write_card(root, upstream)

    path = fetch(root, "demo")

    assert path.read_bytes() == WEIGHTS
    card, verified = verified_weights(root, "demo")
    assert verified == path
    assert card.labels == ["0", "90"]
    assert not list(path.parent.glob("*.part"))


def test_fetch_rejects_a_file_that_does_not_match_the_card(tmp_path: Path, upstream: Path) -> None:
    root = tmp_path / "models"
    write_card(root, upstream, sha256="0" * 64)

    with pytest.raises(ModelUnavailableError, match="SHA-256"):
        fetch(root, "demo")
    assert not (root / "demo" / "model.onnx").exists()


def test_missing_weights_explain_how_to_fetch(tmp_path: Path, upstream: Path) -> None:
    root = tmp_path / "models"
    write_card(root, upstream)

    with pytest.raises(ModelUnavailableError, match=r"docuvision\.inference\.fetch demo"):
        verified_weights(root, "demo")


def test_tampered_weights_are_refused(tmp_path: Path, upstream: Path) -> None:
    root = tmp_path / "models"
    write_card(root, upstream)
    (root / "demo" / "model.onnx").write_bytes(b"something else")

    with pytest.raises(ModelUnavailableError, match="does not match"):
        verified_weights(root, "demo")


def test_missing_card(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError, match="No model card"):
        load_card(tmp_path, "nothing")


def test_repository_cards_are_valid() -> None:
    root = Path(__file__).resolve().parents[4] / "models"
    card = load_card(root, ORIENTATION_MODEL)

    assert card.labels == ["0", "90", "180", "270"]
    assert card.source.revision in card.source.url


def test_worker_refuses_to_start_orientation_without_the_model(tmp_path: Path) -> None:
    settings = make_settings(models_root=str(tmp_path), preprocess_steps="orient")

    with pytest.raises(ModelUnavailableError):
        load_orientation_model(settings)


def test_layout_card_matches_the_model_classes() -> None:
    from docuvision.vision.layout import LABELS

    root = Path(__file__).resolve().parents[4] / "models"
    card = load_card(root, LAYOUT_MODEL)

    assert tuple(card.labels) == LABELS
    assert card.source.revision in card.source.url


def test_worker_refuses_to_start_layout_without_the_model(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError):
        load_layout_model(make_settings(models_root=str(tmp_path), layout=True))


def test_fetch_command(
    tmp_path: Path,
    upstream: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "models"
    write_card(root, upstream)
    write_card(root, upstream, sha256="1" * 64, name="broken")
    monkeypatch.setattr(fetch_cli, "get_settings", lambda: make_settings(models_root=str(root)))

    assert fetch_cli.main(["demo"]) == 0
    assert fetch_cli.main([]) == 1  # "broken" fails
    output = capsys.readouterr()
    assert "demo: ok" in output.out
    assert "broken: FAILED" in output.err
