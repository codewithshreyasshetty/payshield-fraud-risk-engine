"""Allow ``python3 -m payshield ...``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
