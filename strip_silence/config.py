"""Defaults and environment configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_PAD_BEFORE = 0.15
DEFAULT_PAD_AFTER = 0.3
CUT_SILENCE_DEFAULT = True
FINAL_WORD_BUFFER_SECONDS = 1.5
AUDIO_LEVELING_DEFAULT = True
AUDIO_CLEANUP_DEFAULT = True
AUDIO_AI_DEFAULT = True
DEFAULT_GAIN_DB = -3.0
AUDIO_LEVEL_TARGET_LUFS = -16.0
AUDIO_TRUE_PEAK_DB = -1.5
AUDIO_LRA = 11.0
AUDIO_AI_MODEL = os.getenv(
    "OPENAI_AUDIO_MODEL",
    "gpt-audio-mini",
).strip() or "gpt-audio-mini"
AUDIO_AI_CHUNK_SECONDS = 30.0
AUDIO_AI_MAX_REMOVAL_RATIO = 0.05
# Words separated by less than this gap stay in the same speech block.
SPEECH_GAP_THRESHOLD = 0.3
ELEVENLABS_MODEL_ID = "scribe_v2"
DEFAULT_TRIGGER_PHRASE = "delete last take"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
OPENAI_TIMEOUT_SECONDS = 120.0
OPENAI_MAX_RETRIES = 2
OPENAI_LINES_PER_REQUEST = 24
OPENAI_MAX_REMOVAL_RATIO = 0.35

# Repeated-take / false-start detection
REPEAT_SIMILARITY_THRESHOLD = 0.72
REPEAT_MIN_PREFIX_WORDS = 4
REPEAT_MAX_GAP_SECONDS = 12.0
REPEAT_COMPARE_WORD_WINDOW = 12
REPEAT_SHORT_COVERAGE = 0.6
INLINE_REPEAT_MAX_GAP_SECONDS = 1.5



def get_api_key() -> str | None:
    key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    return key or None


def get_openai_api_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return key or None


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
