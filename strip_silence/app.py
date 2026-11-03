"""CustomTkinter desktop UI for StripSilence."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk

from strip_silence.config import DEFAULT_PAD_AFTER, DEFAULT_PAD_BEFORE, get_api_key
from strip_silence.edit_video import (
    FFmpegNotFoundError,
    probe_duration,
    require_ffmpeg,
    strip_silence_from_video,
)
from strip_silence.silence import build_keep_intervals
from strip_silence.transcribe import transcribe_video, write_transcript_txt


VIDEO_FILETYPES = [
    (
        "Video files",
        "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wmv *.mpeg *.mpg",
    ),
    ("All files", "*.*"),
]


class StripSilenceApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("StripSilence")
        self.geometry("720x560")
        self.minsize(640, 480)

        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")

        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()

        self.video_path = ctk.StringVar()
        self.output_dir = ctk.StringVar()
        self.api_key = ctk.StringVar(value=get_api_key() or "")
        self.pad_before = ctk.StringVar(value=str(DEFAULT_PAD_BEFORE))
        self.pad_after = ctk.StringVar(value=str(DEFAULT_PAD_AFTER))
        self.remove_repeats = ctk.BooleanVar(value=False)

        self._build_ui()
        self.after(100, self._check_ffmpeg_startup)

    def _build_ui(self) -> None:
        root = ctk.CTkFrame(self)
        root.pack(fill="both", expand=True, padx=16, pady=16)
        root.grid_columnconfigure(1, weight=1)

        row = 0
        ctk.CTkLabel(root, text="Input video").grid(row=row, column=0, sticky="w", pady=6)
        ctk.CTkEntry(root, textvariable=self.video_path).grid(
            row=row, column=1, sticky="ew", padx=8, pady=6
        )
        ctk.CTkButton(root, text="Browse…", width=100, command=self._browse_video).grid(
            row=row, column=2, pady=6
        )

        row += 1
        ctk.CTkLabel(root, text="Output folder").grid(row=row, column=0, sticky="w", pady=6)
        ctk.CTkEntry(root, textvariable=self.output_dir).grid(
            row=row, column=1, sticky="ew", padx=8, pady=6
        )
        ctk.CTkButton(root, text="Browse…", width=100, command=self._browse_output).grid(
            row=row, column=2, pady=6
        )

        row += 1
        ctk.CTkLabel(root, text="ElevenLabs API key").grid(
            row=row, column=0, sticky="w", pady=6
        )
        ctk.CTkEntry(root, textvariable=self.api_key, show="*").grid(
            row=row, column=1, columnspan=2, sticky="ew", padx=8, pady=6
        )

        row += 1
        pads = ctk.CTkFrame(root, fg_color="transparent")
        pads.grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
        pads.grid_columnconfigure((1, 3), weight=1)

        ctk.CTkLabel(pads, text="Pad before (s)").grid(row=0, column=0, sticky="w")
        ctk.CTkEntry(pads, textvariable=self.pad_before, width=80).grid(
            row=0, column=1, sticky="w", padx=(8, 24)
        )
        ctk.CTkLabel(pads, text="Pad after (s)").grid(row=0, column=2, sticky="w")
        ctk.CTkEntry(pads, textvariable=self.pad_after, width=80).grid(
            row=0, column=3, sticky="w", padx=8
        )

        row += 1
        ctk.CTkCheckBox(
            root,
            text="Remove repeated takes (keep last restart)",
            variable=self.remove_repeats,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=6)

        row += 1
        buttons = ctk.CTkFrame(root, fg_color="transparent")
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(12, 6))
        self.run_button = ctk.CTkButton(buttons, text="Run", command=self._on_run)
        self.run_button.pack(side="left")
        self.cancel_button = ctk.CTkButton(
            buttons, text="Cancel", state="disabled", command=self._on_cancel
        )
        self.cancel_button.pack(side="left", padx=8)
        self.clear_button = ctk.CTkButton(
            buttons, text="Clear", command=self._on_clear
        )
        self.clear_button.pack(side="left", padx=8)

        row += 1
        ctk.CTkLabel(root, text="Progress").grid(row=row, column=0, sticky="nw", pady=(12, 6))
        self.log = ctk.CTkTextbox(root, height=260)
        self.log.grid(row=row, column=1, columnspan=2, sticky="nsew", padx=8, pady=(12, 0))
        root.grid_rowconfigure(row, weight=1)

    def _check_ffmpeg_startup(self) -> None:
        try:
            require_ffmpeg()
            self._log("ffmpeg / ffprobe found on PATH.")
        except FFmpegNotFoundError as exc:
            self._log(f"Warning: {exc}")

    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(title="Select video", filetypes=VIDEO_FILETYPES)
        if not path:
            return
        self.video_path.set(path)
        if not self.output_dir.get().strip():
            self.output_dir.set(str(Path(path).parent))

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.output_dir.set(path)

    def _log(self, message: str) -> None:
        self.log.insert("end", message + "\n")
        self.log.see("end")

    def _set_busy(self, busy: bool) -> None:
        self.run_button.configure(state="disabled" if busy else "normal")
        self.cancel_button.configure(state="normal" if busy else "disabled")

    def _on_cancel(self) -> None:
        self._cancel.set()
        self._log("Cancel requested…")

    def _on_clear(self) -> None:
        self.log.delete("1.0", "end")

    def _on_run(self) -> None:
        if self._worker and self._worker.is_alive():
            return

        video = Path(self.video_path.get().strip())
        out_dir = Path(self.output_dir.get().strip() or (video.parent if video.name else "."))
        api_key = self.api_key.get().strip()

        if not video.is_file():
            self._log("Error: choose a valid input video.")
            return
        if not api_key:
            self._log("Error: ElevenLabs API key is required.")
            return

        try:
            pad_before = float(self.pad_before.get().strip())
            pad_after = float(self.pad_after.get().strip())
        except ValueError:
            self._log("Error: pad before/after must be numbers.")
            return
        if pad_before < 0 or pad_after < 0:
            self._log("Error: padding cannot be negative.")
            return

        try:
            require_ffmpeg()
        except FFmpegNotFoundError as exc:
            self._log(f"Error: {exc}")
            return

        self._cancel.clear()
        self._set_busy(True)
        self._log(f"Starting: {video.name}")

        remove_repeats = bool(self.remove_repeats.get())
        self._worker = threading.Thread(
            target=self._run_pipeline,
            args=(video, out_dir, api_key, pad_before, pad_after, remove_repeats),
            daemon=True,
        )
        self._worker.start()

    def _run_pipeline(
        self,
        video: Path,
        out_dir: Path,
        api_key: str,
        pad_before: float,
        pad_after: float,
        remove_repeats: bool,
    ) -> None:
        try:
            if self._cancel.is_set():
                self._ui(lambda: self._log("Cancelled before start."))
                return

            self._ui(lambda: self._log("Probing duration…"))
            duration = probe_duration(video)
            self._ui(lambda: self._log(f"Duration: {duration:.2f}s"))

            if self._cancel.is_set():
                self._ui(lambda: self._log("Cancelled."))
                return

            self._ui(lambda: self._log("Transcribing with ElevenLabs Scribe…"))
            transcript = transcribe_video(video, api_key)
            self._ui(
                lambda: self._log(
                    f"Transcript ready ({len(transcript.words)} timed words)."
                )
            )

            if self._cancel.is_set():
                self._ui(lambda: self._log("Cancelled."))
                return

            out_dir.mkdir(parents=True, exist_ok=True)
            transcript_path = out_dir / f"{video.stem}_transcript.txt"
            write_transcript_txt(transcript.text, transcript_path)
            self._ui(lambda: self._log(f"Wrote {transcript_path}"))

            keep_result = build_keep_intervals(
                transcript.words,
                duration=duration,
                pad_before=pad_before,
                pad_after=pad_after,
                remove_repeats=remove_repeats,
            )
            intervals = keep_result.intervals
            if remove_repeats:
                dropped = keep_result.dropped_utterances
                self._ui(
                    lambda d=dropped: self._log(f"Removed {d} repeated take(s).")
                )
                for start, end in keep_result.dropped_ranges:
                    self._ui(
                        lambda s=start, e=end: self._log(
                            f"  dropped {s:.2f}s–{e:.2f}s"
                        )
                    )

            kept = sum(i.end - i.start for i in intervals)
            self._ui(
                lambda: self._log(
                    f"Keep {len(intervals)} segment(s), ~{kept:.2f}s of {duration:.2f}s."
                )
            )

            if not intervals:
                raise ValueError("No speech detected; cannot build stripped video.")

            if self._cancel.is_set():
                self._ui(lambda: self._log("Cancelled."))
                return

            stripped_path = out_dir / f"{video.stem}_stripped{video.suffix or '.mp4'}"
            # Normalize container to mp4 when re-encoding for reliability.
            if stripped_path.suffix.lower() not in {".mp4", ".m4v", ".mov"}:
                stripped_path = out_dir / f"{video.stem}_stripped.mp4"

            self._ui(lambda: self._log("Cutting silence with ffmpeg…"))
            strip_silence_from_video(video, intervals, stripped_path)
            self._ui(lambda: self._log(f"Done. Video: {stripped_path}"))
            self._ui(lambda: self._log(f"Transcript: {transcript_path}"))
        except Exception as exc:  # noqa: BLE001 - show in UI
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self._ui(lambda: self._log(f"Error: {detail}"))
        finally:
            self._ui(lambda: self._set_busy(False))

    def _ui(self, callback) -> None:
        self.after(0, callback)


def run_app() -> None:
    app = StripSilenceApp()
    app.mainloop()
