"""Defaults and environment configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_PAD_BEFORE = 0.25
DEFAULT_PAD_AFTER = 0.25
# Words separated by less than this gap stay in the same speech block.
SPEECH_GAP_THRESHOLD = 0.3
ELEVENLABS_MODEL_ID = "scribe_v2"

# Repeated-take / false-start detection
REPEAT_SIMILARITY_THRESHOLD = 0.72
REPEAT_MIN_PREFIX_WORDS = 4
REPEAT_MAX_GAP_SECONDS = 12.0
REPEAT_COMPARE_WORD_WINDOW = 12
REPEAT_SHORT_COVERAGE = 0.6



def get_api_key() -> str | None:
    key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    return key or None


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
