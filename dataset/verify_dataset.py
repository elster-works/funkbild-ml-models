#!/usr/bin/env python3
"""Standalone entrypoint to verify the prepared Funkbild game classification dataset."""

from __future__ import annotations

import sys

from funkbild_dataset.cli import main_verify

if __name__ == "__main__":
    raise SystemExit(main_verify(sys.argv[1:]))
