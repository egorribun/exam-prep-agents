from __future__ import annotations

from typing import TYPE_CHECKING

import yaml

from exam_prep.config import data_path
from exam_prep.models import Course

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_COURSE = "course.yaml"


def load_course(path: Path | None = None) -> Course:
    source = path or data_path(DEFAULT_COURSE)
    with source.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Course.model_validate(raw)
