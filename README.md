# StripSilence

Desktop tool that transcribes a video with ElevenLabs Scribe, writes a `.txt` transcript, then removes silence while keeping pads around speech.

**Defaults:** keep **0.15s** before speech starts and **0.3s** after most speech blocks. Repeated-take removal, AI-assisted retake removal, audio leveling, local de-click/de-ess cleanup, and audio-AI lip-smack detection are enabled by default. Audio leveling targets **-16 LUFS**, and the final gain is **-3 dB**. The final speech block keeps at least **1.5s** after the last word.

## Requirements

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/download.html) and `ffprobe` on your `PATH`
- `tkinterdnd2` for drag-and-drop input support
- An [ElevenLabs](https://elevenlabs.io/) API key with Speech-to-Text access
- An [OpenAI](https://platform.openai.com/api-keys) API key is optional for AI-assisted retake removal

## Setup

```bash
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `ELEVENLABS_API_KEY=...`. For AI-assisted retake removal, also set `OPENAI_API_KEY=...` (keys can be pasted in the GUI).

## Run

```bash
python -m strip_silence
```

1. Choose one or more input audio/video files, or drag multiple files onto the input queue
2. Choose an output folder (defaults to the folder containing the first queued file)
3. Adjust pad before / pad after if needed
4. Choose whether to **Cut silence**. It is enabled by default.
5. Set the retake trigger phrase if needed. The default is `delete last take`.
6. Review the enabled **Remove repeated takes** and **AI-assisted retake removal** options. They are on by default.
7. Review the audio options: leveling, de-click/de-ess/de-smack cleanup, AI lip-smack detection, and gain.
8. Click **Run**

Queued files are processed sequentially. Each file produces its outputs as soon as it finishes; a failure is logged and does not prevent later queued files from running. Cancel stops the batch before the next file and also stops the current file at its next cancellation checkpoint.

When **Cut silence** is disabled, the original timeline is retained. Retake removal and audio cleanup still apply, so this mode can normalize and clean audio without removing ordinary pauses.

## Outputs

For an input such as `interview.mp4` or `interview.wav` you get:

- `interview_transcript.txt` — cleaned plain transcript matching the stripped video
- `interview_full_transcript.txt` — original plain transcript, including dropped takes
- `interview_stripped.<same extension>` — silence removed, and repeated takes removed when enabled. The original container and audio/video-only type are preserved with compatible codecs.

## How it works

1. ElevenLabs Scribe returns word-level timestamps
2. Nearby words are grouped into speech blocks
3. If retake removal is enabled, the configured trigger phrase removes the preceding partial sentence and the trigger phrase.
4. Obvious incomplete lines ending in `...` are also removed deterministically when retake removal is enabled.
5. If AI-assisted retake removal is enabled, compact original script lines and bounded retake candidates are sent to OpenAI. OpenAI selects candidate IDs only; it cannot invent ranges or alter content. A continuous normalized timed-word detector removes repeated starts even when they fall inside different script lines or have a short connector such as `and`; cutoff clusters remove the entire earlier partial span so fragments do not remain. AI can also choose between bounded alternate complete takes, while preserving the later coherent continuation. Unique facts such as prices are protected. The video is never uploaded; the original transcript is preserved in the `_full_transcript.txt` output.
6. Each kept block is expanded by the pad amounts, with a minimum 1.5-second ending buffer on the final block. Explicitly removed ranges are excluded from padding.
7. ffmpeg cuts those ranges and concatenates them into the stripped media file in the same format as the input.
8. The selected audio filters are applied once after concatenation so leveling and gain stay consistent across segments. Audio-AI analysis uploads short audio chunks to OpenAI and fails closed if unavailable; it does not rewrite the transcript.

AI requests use compact 24-line batches, a 120-second timeout, and two SDK retries. If an OpenAI request still fails, the app logs the error and continues with deterministic retake removal. The cleaned transcript matches the stripped video, while the `_full_transcript.txt` file preserves the original transcript.
