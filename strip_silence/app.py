"""CustomTkinter desktop UI for StripSilence."""

from __future__ import annotations

import threading
import traceback
from collections.abc import Iterable
from pathlib import Path
from tkinter import TclError, filedialog
import tkinter as tk

import customtkinter as ctk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:  # pragma: no cover - dependency is installed from requirements.txt
    DND_FILES = None
    TkinterDnD = None

from strip_silence.config import (
    AUDIO_AI_DEFAULT,
    AUDIO_CLEANUP_DEFAULT,
    AUDIO_LEVELING_DEFAULT,
    CUT_SILENCE_DEFAULT,
    DEFAULT_PAD_AFTER,
    DEFAULT_PAD_BEFORE,
    DEFAULT_GAIN_DB,
    DEFAULT_TRIGGER_PHRASE,
    get_api_key,
    get_openai_api_key,
)
from strip_silence.audio_cleanup import (
    AudioCleanupSettings,
    build_audio_filter,
    identify_audio_artifact_ranges,
)
from strip_silence.edit_video import (
    FFmpegNotFoundError,
    probe_duration,
    require_ffmpeg,
    strip_silence_from_video,
)
from strip_silence.repeats import (
    WordIndexRange,
    filter_words_by_ranges,
    find_trigger_ranges,
    merge_word_ranges,
    word_ranges_to_time_ranges,
)
from strip_silence.retakes import (
    find_obvious_retake_ranges,
    identify_ai_retake_ranges,
)
from strip_silence.silence import TimeRange, build_keep_intervals, subtract_ranges
from strip_silence.transcribe import transcribe_video, write_transcript_txt


VIDEO_FILETYPES = [
    (
        "Video files",
        "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wmv *.mpeg *.mpg",
    ),
]
AUDIO_FILETYPES = [
    (
        "Audio files",
        "*.wav *.mp3 *.m4a *.flac *.aac *.ogg *.oga *.opus *.wma",
    ),
]
MEDIA_FILETYPES = [
    (
        "Media files",
        "*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wmv *.mpeg *.mpg "
        "*.wav *.mp3 *.m4a *.flac *.aac *.ogg *.oga *.opus *.wma",
    ),
    *VIDEO_FILETYPES,
    *AUDIO_FILETYPES,
    ("All files", "*.*"),
]


def unique_media_paths(paths: Iterable[Path]) -> list[Path]:
    """Keep existing files in order while removing duplicate paths."""
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        key = str(path.resolve()).casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def default_output_directory(
    media_paths: list[Path],
    selected_directory: str,
) -> Path:
    if selected_directory.strip():
        return Path(selected_directory.strip())
    if media_paths:
        return media_paths[0].parent
    return Path(".")


class StripSilenceApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("StripSilence")
        self.geometry("720x640")
        self.minsize(640, 480)

        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")

        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()

        self.media_paths: list[Path] = []
        self.output_dir = ctk.StringVar()
        self.api_key = ctk.StringVar(value=get_api_key() or "")
        self.openai_api_key = ctk.StringVar(value=get_openai_api_key() or "")
        self.trigger_phrase = ctk.StringVar(value=DEFAULT_TRIGGER_PHRASE)
        self.pad_before = ctk.StringVar(value=str(DEFAULT_PAD_BEFORE))
        self.pad_after = ctk.StringVar(value=str(DEFAULT_PAD_AFTER))
        self.cut_silence = ctk.BooleanVar(value=CUT_SILENCE_DEFAULT)
        self.remove_repeats = ctk.BooleanVar(value=True)
        self.ai_retakes = ctk.BooleanVar(value=True)
        self.audio_leveling = ctk.BooleanVar(value=AUDIO_LEVELING_DEFAULT)
        self.audio_cleanup = ctk.BooleanVar(value=AUDIO_CLEANUP_DEFAULT)
        self.audio_ai = ctk.BooleanVar(value=AUDIO_AI_DEFAULT)
        self.gain_db = ctk.StringVar(value=str(DEFAULT_GAIN_DB))
        self._dnd_ready = False
        self._dnd_error: str | None = None
        self._default_output_dir: Path | None = None

        self._initialize_drag_and_drop()
        self._build_ui()
        if self._dnd_error:
            self._log(f"Warning: drag-and-drop unavailable: {self._dnd_error}")
        self.after(100, self._check_ffmpeg_startup)

    def _build_ui(self) -> None:
        root = ctk.CTkFrame(self)
        root.pack(fill="both", expand=True, padx=16, pady=16)
        root.grid_columnconfigure(1, weight=1)

        row = 0
        ctk.CTkLabel(root, text="Input media files").grid(
            row=row, column=0, sticky="nw", pady=6
        )
        self.media_list = tk.Listbox(
            root,
            height=3,
            selectmode=tk.SINGLE,
            exportselection=False,
            borderwidth=0,
            highlightthickness=1,
            relief="flat",
        )
        self.media_list.grid(row=row, column=1, sticky="ew", padx=8, pady=6)
        self._register_media_drop_target()
        media_buttons = ctk.CTkFrame(root, fg_color="transparent")
        media_buttons.grid(row=row, column=2, sticky="n", pady=6)
        ctk.CTkButton(
            media_buttons,
            text="Browse…",
            width=100,
            command=self._browse_video,
        ).pack()
        ctk.CTkButton(
            media_buttons,
            text="Remove",
            width=100,
            command=self._remove_selected_media,
        ).pack(pady=(6, 0))
        ctk.CTkButton(
            media_buttons,
            text="Clear queue",
            width=100,
            command=self._clear_media_queue,
        ).pack(pady=(6, 0))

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
        ctk.CTkLabel(root, text="OpenAI API key (optional)").grid(
            row=row, column=0, sticky="w", pady=6
        )
        ctk.CTkEntry(root, textvariable=self.openai_api_key, show="*").grid(
            row=row, column=1, columnspan=2, sticky="ew", padx=8, pady=6
        )

        row += 1
        ctk.CTkLabel(root, text="Retake trigger phrase").grid(
            row=row, column=0, sticky="w", pady=6
        )
        ctk.CTkEntry(root, textvariable=self.trigger_phrase).grid(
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
            text="Cut silence",
            variable=self.cut_silence,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=6)

        row += 1
        ctk.CTkCheckBox(
            root,
            text="Remove repeated takes (trigger phrase)",
            variable=self.remove_repeats,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=6)

        row += 1
        ctk.CTkCheckBox(
            root,
            text="AI-assisted retake removal",
            variable=self.ai_retakes,
        ).grid(row=row, column=0, columnspan=3, sticky="w", pady=6)

        row += 1
        audio_options = ctk.CTkFrame(root, fg_color="transparent")
        audio_options.grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
        audio_options.grid_columnconfigure(1, weight=1)
        ctk.CTkCheckBox(
            audio_options,
            text="Audio leveling",
            variable=self.audio_leveling,
        ).grid(row=0, column=0, sticky="w", padx=(0, 16))
        ctk.CTkCheckBox(
            audio_options,
            text="De-click / de-ess / de-smack",
            variable=self.audio_cleanup,
        ).grid(row=0, column=1, sticky="w")
        ctk.CTkCheckBox(
            audio_options,
            text="AI lip-smack detection",
            variable=self.audio_ai,
        ).grid(row=1, column=0, sticky="w", padx=(0, 16), pady=(6, 0))
        ctk.CTkLabel(audio_options, text="Gain (dB)").grid(
            row=1, column=1, sticky="w", padx=(0, 8), pady=(6, 0)
        )
        ctk.CTkEntry(
            audio_options,
            textvariable=self.gain_db,
            width=80,
        ).grid(row=1, column=1, sticky="w", padx=(72, 0), pady=(6, 0))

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

    def _initialize_drag_and_drop(self) -> None:
        if TkinterDnD is None:
            self._dnd_error = "install tkinterdnd2 to enable file drops"
            return
        try:
            TkinterDnD.require(self)
        except (RuntimeError, TclError) as exc:
            self._dnd_error = str(exc)
        else:
            self._dnd_ready = True

    def _register_media_drop_target(self) -> None:
        if not self._dnd_ready:
            return
        target = self.media_list
        target.drop_target_register(DND_FILES)
        target.dnd_bind("<<Drop>>", self._on_media_drop)

    def _on_media_drop(self, event):
        paths = self.tk.splitlist(event.data)
        self._add_media_paths(Path(path) for path in paths)
        return "copy"

    def _add_media_paths(self, paths) -> None:
        added = 0
        paths = [Path(path) for path in paths]
        for path in paths:
            if not path.is_file():
                self._log(f"Skipped missing file: {path}")
        known = {
            str(path.resolve()).casefold()
            for path in self.media_paths
        }
        for path in unique_media_paths(paths):
            key = str(path.resolve()).casefold()
            if key in known:
                continue
            self.media_paths.append(path)
            known.add(key)
            self.media_list.insert(tk.END, str(path))
            added += 1
        if added and not self.output_dir.get().strip():
            self._set_default_output_dir(self.media_paths[0].parent)

    def _set_default_output_dir(self, path: Path | None) -> None:
        if path is None:
            self.output_dir.set("")
            self._default_output_dir = None
            return
        self.output_dir.set(str(path))
        self._default_output_dir = path

    def _browse_video(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select media files",
            filetypes=MEDIA_FILETYPES,
        )
        self._add_media_paths(Path(path) for path in paths)

    def _browse_output(self) -> None:
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.output_dir.set(path)
            self._default_output_dir = None

    def _remove_selected_media(self) -> None:
        selection = self.media_list.curselection()
        if not selection:
            return
        index = selection[0]
        self.media_list.delete(index)
        self.media_paths.pop(index)
        if self._default_output_dir is not None:
            self._set_default_output_dir(
                self.media_paths[0].parent if self.media_paths else None
            )

    def _clear_media_queue(self) -> None:
        self.media_paths.clear()
        self.media_list.delete(0, tk.END)
        if self._default_output_dir is not None:
            self._set_default_output_dir(None)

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

        media_paths = list(self.media_paths)
        out_dir = default_output_directory(
            media_paths,
            self.output_dir.get(),
        )
        api_key = self.api_key.get().strip()
        openai_api_key = self.openai_api_key.get().strip()
        trigger_phrase = self.trigger_phrase.get().strip()
        cut_silence = bool(self.cut_silence.get())
        remove_repeats = bool(self.remove_repeats.get())
        ai_retakes = bool(self.ai_retakes.get())
        audio_leveling = bool(self.audio_leveling.get())
        audio_cleanup = bool(self.audio_cleanup.get())
        audio_ai = bool(self.audio_ai.get())

        if not media_paths:
            self._log("Error: add at least one input media file.")
            return
        if not api_key:
            self._log("Error: ElevenLabs API key is required.")
            return
        if (remove_repeats or ai_retakes) and not trigger_phrase:
            self._log("Error: enter a retake trigger phrase.")
            return
        if (ai_retakes or audio_ai) and not openai_api_key:
            self._log("Error: OpenAI API key is required for enabled AI features.")
            return

        try:
            pad_before = float(self.pad_before.get().strip())
            pad_after = float(self.pad_after.get().strip())
            gain_db = float(self.gain_db.get().strip())
        except ValueError:
            self._log("Error: padding and gain values must be numbers.")
            return
        if pad_before < 0 or pad_after < 0:
            self._log("Error: padding cannot be negative.")
            return
        if not -60.0 <= gain_db <= 24.0:
            self._log("Error: gain must be between -60 dB and 24 dB.")
            return

        try:
            require_ffmpeg()
        except FFmpegNotFoundError as exc:
            self._log(f"Error: {exc}")
            return

        self._cancel.clear()
        self._set_busy(True)
        self._log(f"Starting batch ({len(media_paths)} file(s)).")

        self._worker = threading.Thread(
            target=self._run_pipeline,
            args=(
                media_paths,
                out_dir,
                api_key,
                pad_before,
                pad_after,
                cut_silence,
                remove_repeats,
                ai_retakes,
                openai_api_key,
                trigger_phrase,
                audio_leveling,
                audio_cleanup,
                audio_ai,
                gain_db,
            ),
            daemon=True,
        )
        self._worker.start()

    def _run_pipeline(
        self,
        media_paths: list[Path],
        out_dir: Path,
        api_key: str,
        pad_before: float,
        pad_after: float,
        cut_silence: bool,
        remove_repeats: bool,
        ai_retakes: bool,
        openai_api_key: str,
        trigger_phrase: str,
        audio_leveling: bool,
        audio_cleanup: bool,
        audio_ai: bool,
        gain_db: float,
    ) -> None:
        try:
            for index, video in enumerate(media_paths, 1):
                if self._cancel.is_set():
                    self._ui(lambda: self._log("Batch cancelled."))
                    break
                self._ui(
                    lambda i=index, path=video: self._log(
                        f"Processing {i}/{len(media_paths)}: {path.name}"
                    )
                )
                try:
                    self._run_single_pipeline(
                        video,
                        out_dir,
                        api_key,
                        pad_before,
                        pad_after,
                        cut_silence,
                        remove_repeats,
                        ai_retakes,
                        openai_api_key,
                        trigger_phrase,
                        audio_leveling,
                        audio_cleanup,
                        audio_ai,
                        gain_db,
                        manage_busy=False,
                    )
                except Exception as exc:  # noqa: BLE001 - continue batch
                    self._ui(
                        lambda error=str(exc), path=video: self._log(
                            f"Error processing {path.name}: {error}"
                        )
                    )
            else:
                self._ui(lambda: self._log("Batch complete."))
        finally:
            self._ui(lambda: self._set_busy(False))

    def _run_single_pipeline(
        self,
        video: Path,
        out_dir: Path,
        api_key: str,
        pad_before: float,
        pad_after: float,
        cut_silence: bool,
        remove_repeats: bool,
        ai_retakes: bool,
        openai_api_key: str,
        trigger_phrase: str,
        audio_leveling: bool,
        audio_cleanup: bool,
        audio_ai: bool,
        gain_db: float,
        manage_busy: bool = True,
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
            full_transcript_path = out_dir / f"{video.stem}_full_transcript.txt"
            write_transcript_txt(transcript.text, full_transcript_path)
            self._ui(lambda: self._log(f"Wrote {full_transcript_path}"))

            ordered_words = sorted(
                transcript.words,
                key=lambda word: (word.start, word.end),
            )
            removal_ranges: list[WordIndexRange] = []
            if remove_repeats or ai_retakes:
                removal_ranges = merge_word_ranges(
                    find_obvious_retake_ranges(ordered_words)
                    + find_trigger_ranges(
                        ordered_words,
                        trigger_phrase=trigger_phrase,
                    )
                )

                if self._cancel.is_set():
                    self._ui(lambda: self._log("Cancelled."))
                    return

                if ai_retakes:
                    self._ui(
                        lambda: self._log("Finding additional retakes with OpenAI…")
                    )
                    try:
                        ai_ranges = identify_ai_retake_ranges(
                            ordered_words,
                            openai_api_key,
                        )
                    except Exception as exc:  # noqa: BLE001 - continue with trigger removal
                        self._ui(
                            lambda error=str(exc): self._log(
                                f"AI retake detection unavailable; using "
                                f"deterministic retake removal only: {error}"
                            )
                        )
                    else:
                        removal_ranges = merge_word_ranges(
                            removal_ranges + ai_ranges
                        )
                        self._ui(
                            lambda count=len(ai_ranges): self._log(
                                f"AI selected {count} bounded retake "
                                f"candidate range(s)."
                            )
                        )

                    if self._cancel.is_set():
                        self._ui(lambda: self._log("Cancelled."))
                        return

            audio_ranges: list[TimeRange] = []
            if audio_ai:
                self._ui(
                    lambda: self._log("Finding lip-smacks with audio AI…")
                )
                try:
                    audio_ranges = identify_audio_artifact_ranges(
                        video,
                        openai_api_key,
                        duration,
                        ordered_words,
                    )
                except Exception as exc:  # noqa: BLE001 - fail closed
                    self._ui(
                        lambda error=str(exc): self._log(
                            f"Audio AI unavailable; continuing without "
                            f"audio artifact removal: {error}"
                        )
                    )
                else:
                    self._ui(
                        lambda count=len(audio_ranges): self._log(
                            f"Audio AI selected {count} artifact range(s)."
                        )
                    )

            dropped_ranges = word_ranges_to_time_ranges(
                ordered_words,
                removal_ranges,
            )
            excluded_ranges = dropped_ranges + [
                (item.start, item.end) for item in audio_ranges
            ]
            if removal_ranges:
                self._ui(
                    lambda count=len(removal_ranges): self._log(
                        f"Removed {count} retake range(s)."
                    )
                )
                for start, end in dropped_ranges:
                    self._ui(
                        lambda s=start, e=end: self._log(
                            f"  dropped {s:.2f}s–{e:.2f}s"
                        )
                    )

            working_words = filter_words_by_ranges(ordered_words, removal_ranges)
            cleaned_text = (
                transcript.text
                if not removal_ranges
                else " ".join(word.text for word in working_words).strip()
            )
            write_transcript_txt(cleaned_text, transcript_path)
            self._ui(lambda: self._log(f"Wrote cleaned transcript: {transcript_path}"))

            excluded_time_ranges = [
                TimeRange(start=start, end=end)
                for start, end in excluded_ranges
            ]
            if cut_silence:
                keep_result = build_keep_intervals(
                    working_words,
                    duration=duration,
                    pad_before=pad_before,
                    pad_after=pad_after,
                    remove_repeats=False,
                    excluded_ranges=excluded_time_ranges,
                )
                intervals = keep_result.intervals
            else:
                intervals = subtract_ranges(
                    [TimeRange(start=0.0, end=duration)],
                    excluded_time_ranges,
                )

            kept = sum(i.end - i.start for i in intervals)
            self._ui(
                lambda: self._log(
                    (
                        f"Keep {len(intervals)} segment(s), ~{kept:.2f}s of "
                        f"{duration:.2f}s."
                    )
                )
            )

            if not intervals:
                raise ValueError("No speech detected; cannot build stripped media.")

            if self._cancel.is_set():
                self._ui(lambda: self._log("Cancelled."))
                return

            stripped_path = out_dir / f"{video.stem}_stripped{video.suffix}"
            audio_filter = build_audio_filter(
                AudioCleanupSettings(
                    leveling=audio_leveling,
                    local_cleanup=audio_cleanup,
                    audio_ai=audio_ai,
                    gain_db=gain_db,
                )
            )

            self._ui(
                lambda: self._log(
                    "Cutting silence from media with ffmpeg…"
                    if cut_silence
                    else "Applying non-silence cleanup without cutting silence…"
                )
            )
            strip_silence_from_video(
                video,
                intervals,
                stripped_path,
                audio_filter=audio_filter,
            )
            self._ui(lambda: self._log(f"Done. Media: {stripped_path}"))
            self._ui(lambda: self._log(f"Transcript: {transcript_path}"))
        except Exception as exc:  # noqa: BLE001 - show in UI
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self._ui(lambda: self._log(f"Error processing {video.name}: {detail}"))
        finally:
            if manage_busy:
                self._ui(lambda: self._set_busy(False))

    def _ui(self, callback) -> None:
        self.after(0, callback)


def run_app() -> None:
    app = StripSilenceApp()
    app.mainloop()
