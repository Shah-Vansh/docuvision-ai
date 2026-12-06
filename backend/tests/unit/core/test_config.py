from pathlib import Path

import pytest
from pydantic import ValidationError

from docuvision.core.config import PROJECT_ROOT
from tests.conftest import make_settings


def test_rejects_database_url_without_asyncpg_driver() -> None:
    with pytest.raises(ValidationError, match="postgresql\\+asyncpg"):
        make_settings(database_url="postgresql://user:pw@localhost/db")


def test_database_url_is_hidden_in_repr() -> None:
    settings = make_settings(database_url="postgresql+asyncpg://user:topsecret@localhost/db")
    assert "topsecret" not in repr(settings)


def test_cors_origins_accepts_comma_separated_string() -> None:
    settings = make_settings(cors_origins="http://a.test, http://b.test,")
    assert settings.cors_origins == ["http://a.test", "http://b.test"]


def test_preprocess_steps_accept_comma_separated_string() -> None:
    assert make_settings(preprocess_steps="deskew, binarize").preprocess_steps == [
        "deskew",
        "binarize",
    ]
    assert make_settings(preprocess_steps="").preprocess_steps == []
    with pytest.raises(ValidationError, match="preprocess_steps"):
        make_settings(preprocess_steps="deskew,sharpen")


def test_relative_paths_resolve_from_project_root(tmp_path: Path) -> None:
    settings = make_settings(storage_root="var/storage", data_root=str(tmp_path))
    assert settings.storage_root == PROJECT_ROOT / "var" / "storage"
    assert settings.models_root == PROJECT_ROOT / "models"  # default is resolved too
    assert settings.data_root == tmp_path  # absolute paths are kept as they are


def test_log_level_is_normalised_and_validated() -> None:
    assert make_settings(log_level="debug").log_level == "DEBUG"
    with pytest.raises(ValidationError, match="invalid log level"):
        make_settings(log_level="loud")


def test_short_jwt_secret_is_rejected() -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        make_settings(jwt_secret="too-short")
