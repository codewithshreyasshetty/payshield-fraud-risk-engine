#!/usr/bin/env python3
"""Convenience entry point: ``python3 demo.py`` runs the PayShield demo."""

from payshield.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo"]))
