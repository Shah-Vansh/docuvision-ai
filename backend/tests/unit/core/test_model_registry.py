import subprocess
import sys

import pytest


@pytest.mark.parametrize("entry_point", ["docuvision.worker", "docuvision.main"])
def test_entry_point_registers_every_table(entry_point: str) -> None:
    # A fresh interpreter: the test process itself has already imported everything.
    code = (
        f"import {entry_point}\n"
        "from sqlalchemy.orm import configure_mappers\n"
        "from docuvision.core.db import Base\n"
        "configure_mappers()\n"
        "[fk.column for t in Base.metadata.tables.values() for fk in t.foreign_keys]\n"
        "print(sorted(Base.metadata.tables))\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed code, current interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert "'users'" in result.stdout
    assert "'jobs'" in result.stdout
