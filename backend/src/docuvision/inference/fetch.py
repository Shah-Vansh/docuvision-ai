"""Download model weights listed in models/<name>/card.yaml and verify their checksums.

uv run python -m docuvision.inference.fetch              # every model with a card
uv run python -m docuvision.inference.fetch doc-orientation
"""

import argparse
import sys

from docuvision.core.config import get_settings
from docuvision.inference.registry import CARD_FILE, ModelUnavailableError, fetch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify model weights.")
    parser.add_argument("names", nargs="*", help="model names (default: all with a card)")
    args = parser.parse_args(argv)

    root = get_settings().models_root
    names = args.names or sorted(p.parent.name for p in root.glob(f"*/{CARD_FILE}"))
    if not names:
        print(f"No model cards under {root}", file=sys.stderr)
        return 1
    failed = False
    for name in names:
        try:
            path = fetch(root, name)
        except (ModelUnavailableError, OSError) as error:
            print(f"{name}: FAILED - {error}", file=sys.stderr)
            failed = True
        else:
            print(f"{name}: ok ({path})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
