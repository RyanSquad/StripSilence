"""ElevenLabs Scribe transcription with word timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from elevenlabs import ElevenLabs

from strip_silence.config import ELEVENLABS_MODEL_ID


@dataclass(frozen=True)
class WordTiming:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    words: list[WordTiming]


def transcribe_video(video_path: Path, api_key: str) -> TranscriptResult:
    """Transcribe a video/audio file and return text plus word timings."""
    if not api_key.strip():
        raise ValueError("ElevenLabs API key is required.")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    client = ElevenLabs(api_key=api_key.strip())

    with path.open("rb") as audio_file:
        result = client.speech_to_text.convert(
            file=audio_file,
            model_id=ELEVENLABS_MODEL_ID,
            timestamps_granularity="word",
            tag_audio_events=False,
        )

    words: list[WordTiming] = []
    for item in result.words or []:
        item_type = getattr(item, "type", None)
        type_value = str(getattr(item_type, "value", item_type) or "").lower()
        # Keep real words only; skip spacing / audio_event tokens when typed.
        if type_value and type_value != "word":
            continue
        start = getattr(item, "start", None)
        end = getattr(item, "end", None)
        text = (getattr(item, "text", None) or "").strip()
        if start is None or end is None or not text:
            continue
        words.append(WordTiming(text=text, start=float(start), end=float(end)))

    text = (getattr(result, "text", None) or "").strip()
    if not text and words:
        text = " ".join(w.text for w in words)

    return TranscriptResult(text=text, words=words)


def write_transcript_txt(text: str, output_path: Path) -> Path:
    """Write plain transcript text to a .txt file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text.strip() + "\n", encoding="utf-8")
    return output_path
