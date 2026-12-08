"""Packaged ACT training template."""

from pathlib import Path


def train_template_path() -> Path:
    return Path(__file__).resolve().with_name("train.yaml")
