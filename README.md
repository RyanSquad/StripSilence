# StripSilence

Desktop tool that transcribes a video with ElevenLabs Scribe, writes a `.txt` transcript, then removes silence while keeping short pads around speech.

**Defaults:** keep **0.25s** after speech ends and **0.25s** before speech starts again.

## Requirements

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/download.html) and `ffprobe` on your `PATH`
- An [ElevenLabs](https://elevenlabs.io/) API key with Speech-to-Text access

## Setup

```bash
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `ELEVENLABS_API_KEY=...` (you can also paste the key in the GUI).

## Run

```bash
python -m strip_silence
```

1. Choose an input video
2. Choose an output folder (defaults to the video’s folder)
3. Adjust pad before / pad after if needed
4. Optionally enable **Remove repeated takes** to drop false starts (keeps the last restart)
5. Click **Run**

## Outputs

For `interview.mp4` you get:

- `interview_transcript.txt` — full plain transcript text (includes dropped takes)
- `interview_stripped.mp4` — silence removed, and repeated takes removed when enabled (H.264 + AAC)

## How it works

1. ElevenLabs Scribe returns word-level timestamps
2. Nearby words are grouped into speech blocks
3. If **Remove repeated takes** is on, back-to-back restarted statements are detected from the transcript and earlier false starts are dropped (the later take is kept)
4. Each kept block is expanded by the pad amounts and overlapping ranges are merged
5. ffmpeg cuts those ranges and concatenates them into the stripped video
