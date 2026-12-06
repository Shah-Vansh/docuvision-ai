"""Model registry: every model is a card (models/<name>/card.yaml, tracked in git) plus a
weights file (git-ignored) that must match the card's SHA-256 before it is loaded.

The card pins the exact upstream revision, so every machine and CI run gets the same file.
"""

import hashlib
import shutil
import tempfile
import urllib.request
from functools import cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

CARD_FILE = "card.yaml"
DOWNLOAD_TIMEOUT_SECONDS = 60


class ModelSource(BaseModel):
    repository: str
    revision: str
    url: str


class ModelCard(BaseModel):
    name: str
    version: str
    task: str
    license: str
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    source: ModelSource
    input: dict[str, object] = Field(default_factory=dict)
    labels: list[str] = Field(default_factory=list)


class ModelUnavailableError(Exception):
    """The weights are missing or do not match the card."""


def load_card(models_root: Path, name: str) -> ModelCard:
    path = models_root / name / CARD_FILE
    if not path.is_file():
        raise ModelUnavailableError(f"No model card at {path}")
    return ModelCard.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def weights_path(models_root: Path, card: ModelCard) -> Path:
    return models_root / card.name / card.file


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_weights(models_root: Path, name: str) -> tuple[ModelCard, Path]:
    """The card and the path of weights that match it, or ModelUnavailableError."""
    card = load_card(models_root, name)
    path = weights_path(models_root, card)
    if not path.is_file():
        raise ModelUnavailableError(
            f"Model '{name}' is not downloaded. Run: "
            f"uv run python -m docuvision.inference.fetch {name}"
        )
    if not _matches(path, card.sha256, path.stat().st_mtime_ns):
        raise ModelUnavailableError(
            f"Model '{name}' at {path} does not match its card checksum. Delete it and run: "
            f"uv run python -m docuvision.inference.fetch {name}"
        )
    return card, path


@cache
def _matches(path: Path, expected: str, _mtime_ns: int) -> bool:
    """Hashing ~MBs per load is cheap but pointless to repeat; the mtime keys the cache."""
    return sha256_of(path) == expected


def fetch(models_root: Path, name: str) -> Path:
    """Download the weights named by the card if missing or wrong, then verify them."""
    card = load_card(models_root, name)
    target = weights_path(models_root, card)
    if target.is_file() and sha256_of(target) == card.sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with urllib.request.urlopen(  # noqa: S310 - https URL from a reviewed card
                card.source.url, timeout=DOWNLOAD_TIMEOUT_SECONDS
            ) as response:
                shutil.copyfileobj(response, temp)
        except BaseException:
            temp.close()
            temp_path.unlink(missing_ok=True)
            raise
    actual = sha256_of(temp_path)
    if actual != card.sha256:
        temp_path.unlink(missing_ok=True)
        raise ModelUnavailableError(
            f"Downloaded '{name}' has SHA-256 {actual}, card expects {card.sha256}"
        )
    temp_path.replace(target)
    return target
