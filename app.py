"""
SoundSnap – Shazam-style desktop music recognition app.
Built with CustomTkinter for a modern, sleek look.
Uses local fingerprint DB (fingerprints.pkl) via fingerprint.py logic.
"""

import customtkinter as ctk
from tkinter import messagebox
import threading
import time
import os
import json
import pickle
import webbrowser
import urllib.parse
import numpy as np
import sounddevice as sd
import librosa
from datetime import datetime
from scipy.ndimage import maximum_filter
from collections import defaultdict, Counter
from PIL import Image

# ── Theme ─────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DB_FILE    = "fingerprints.pkl"
HISTORY_FILE = "history.json"
SR         = 22050

BG_DARK  = "#0D0D14"
BG_MID   = "#13131F"
BG_CARD  = "#1A1A2E"
ACCENT   = "#5865F2"
ACCENT2  = "#7289DA"
TEXT_PRI = "#EAEBFF"
TEXT_SEC = "#8A8CA8"
SUCCESS  = "#57F287"
DANGER   = "#ED4245"
BORDER   = "#2A2A40"


# ── Fingerprint logic ─────────────────────────────────────────────────────────

def create_fingerprints(audio, sr):
    S = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    peaks = maximum_filter(S_db, size=(10, 10)) == S_db
    freq_bins, time_bins = np.where(peaks)
    peaks_list = [(t, f) for t, f in zip(time_bins, freq_bins) if S_db[f, t] > -40]

    fan_value = 10
    fingerprints = []
    for i in range(len(peaks_list)):
        t1, f1 = peaks_list[i]
        for j in range(1, fan_value):
            if i + j < len(peaks_list):
                t2, f2 = peaks_list[i + j]
                dt = t2 - t1
                if 1 <= dt <= 200:
                    h = hash((f1, f2, dt))
                    fingerprints.append((h, t1))
    return fingerprints


def match_fingerprints(audio):
    if not os.path.exists(DB_FILE):
        return None, "no_db"

    query_fp = create_fingerprints(audio, SR)
    if not query_fp:
        return None, "no_match"

    with open(DB_FILE, "rb") as f:
        db = pickle.load(f)

    # Support both old format (plain dict) and new format (dict with "index" key)
    if isinstance(db, dict) and "index" in db:
        inverted_index = db["index"]
        metadata_store = db.get("metadata", {})
    else:
        inverted_index = db
        metadata_store = {}

    vote_counter = defaultdict(Counter)
    for h, t_query in query_fp:
        if h in inverted_index:
            for song, t_song in inverted_index[h]:
                offset = t_song - t_query
                
                vote_counter[song][offset] += 1

    scores = {song: max(counter.values()) for song, counter in vote_counter.items()}

    if scores:
        best = max(scores, key=scores.get)
        if scores[best] >= 20:
            meta = metadata_store.get(best, {})
            title  = meta.get("title")  or os.path.splitext(best)[0]
            artist = meta.get("artist") or ""
            return {"title": title, "artist": artist, "filename": best, "score": scores[best]}, None

    return None, "no_match"


# ── Main Application ──────────────────────────────────────────────────────────

class SoundSnapApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("SoundSnap")
        self.geometry("440x700")
        self.resizable(False, False)
        self.configure(fg_color=BG_DARK)

        self._history   = self._load_history()
        self._recording = False

        # Count songs in DB
        self._db_count = 0
        if os.path.exists(DB_FILE):
            try:
                with open(DB_FILE, "rb") as f:
                    db = pickle.load(f)
                if isinstance(db, dict) and "metadata" in db:
                    self._db_count = len(db["metadata"])
                else:
                    self._db_count = len(set(s for entries in db.values() for s, _ in entries))
            except Exception:
                pass

        self._build_ui()
        self._refresh_history_panel()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load_history(self):
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE) as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def _save_history(self):
        with open(HISTORY_FILE, "w") as f:
            json.dump(self._history, f, indent=2)

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._main = ctk.CTkScrollableFrame(
            self, fg_color=BG_DARK,
            scrollbar_button_color=BORDER,
            scrollbar_button_hover_color=ACCENT
        )
        self._main.grid(row=0, column=0, sticky="nsew")
        self._main.grid_columnconfigure(0, weight=1)

        # ── Header ────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self._main, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=24, pady=(28, 0))
        hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hdr, text="SoundSnap",
            font=ctk.CTkFont("Helvetica Neue", 30, "bold"),
            text_color=TEXT_PRI
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            hdr, text="Identify any song instantly",
            font=ctk.CTkFont("Helvetica Neue", 13),
            text_color=TEXT_SEC
        ).grid(row=1, column=0, sticky="w")

        ctk.CTkLabel(
            hdr,
            text=f"DB: {self._db_count} song{'s' if self._db_count != 1 else ''}",
            font=ctk.CTkFont("Helvetica Neue", 12),
            text_color=TEXT_SEC
        ).grid(row=0, column=1, sticky="e")

        # ── Duration selector ─────────────────────────────────────────────
        dur_frame = ctk.CTkFrame(
            self._main, fg_color=BG_CARD,
            corner_radius=14, border_width=1, border_color=BORDER
        )
        dur_frame.grid(row=1, column=0, sticky="ew", padx=24, pady=(20, 0))
        dur_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            dur_frame, text="Duration",
            font=ctk.CTkFont("Helvetica Neue", 12, "bold"),
            text_color=TEXT_SEC
        ).grid(row=0, column=0, padx=14, pady=12)

        self._dur_seg = ctk.CTkSegmentedButton(
            dur_frame, values=["5s", "10s", "15s"],
            fg_color=BG_MID, selected_color=ACCENT,
            unselected_color=BG_MID, text_color=TEXT_PRI,
            font=ctk.CTkFont("Helvetica Neue", 12)
        )
        self._dur_seg.set("10s")
        self._dur_seg.grid(row=0, column=1, padx=14, pady=12, sticky="e")

        # ── Big listen button ─────────────────────────────────────────────
        btn_frame = ctk.CTkFrame(self._main, fg_color="transparent")
        btn_frame.grid(row=2, column=0, pady=32)

        self._pulse_canvas = ctk.CTkCanvas(
            btn_frame, width=240, height=240,
            bg=BG_DARK, highlightthickness=0
        )
        self._pulse_canvas.pack()
        self._pulse_canvas.bind("<Button-1>", lambda e: self._toggle_listen())
        self._draw_listen_button(idle=True)

        # ── Status label ──────────────────────────────────────────────────
        self._status_var = ctk.StringVar(value="Tap to identify a song")
        self._status_lbl = ctk.CTkLabel(
            self._main, textvariable=self._status_var,
            font=ctk.CTkFont("Helvetica Neue", 14),
            text_color=TEXT_SEC
        )
        self._status_lbl.grid(row=3, column=0, pady=(0, 8))

        # ── Progress bar ──────────────────────────────────────────────────
        self._progress = ctk.CTkProgressBar(
            self._main, width=260, height=4,
            fg_color=BORDER, progress_color=ACCENT
        )
        self._progress.set(0)
        self._progress.grid(row=4, column=0, pady=(0, 20))

        # ── Result card ───────────────────────────────────────────────────
        self._result_card = ctk.CTkFrame(
            self._main, fg_color=BG_CARD, corner_radius=20,
            border_width=1, border_color=BORDER
        )
        self._result_card.grid(row=5, column=0, sticky="ew", padx=24, pady=(0, 24))
        self._result_card.grid_columnconfigure(0, weight=1)
        self._build_result_card()

        # ── History ───────────────────────────────────────────────────────
        hist_hdr = ctk.CTkFrame(self._main, fg_color="transparent")
        hist_hdr.grid(row=6, column=0, sticky="ew", padx=24, pady=(0, 8))
        hist_hdr.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hist_hdr, text="Recent",
            font=ctk.CTkFont("Helvetica Neue", 17, "bold"),
            text_color=TEXT_PRI
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            hist_hdr, text="Clear all", width=80,
            fg_color="transparent", hover_color=BG_CARD,
            text_color=DANGER, font=ctk.CTkFont("Helvetica Neue", 12),
            command=self._clear_history
        ).grid(row=0, column=1, sticky="e")

        self._history_frame = ctk.CTkFrame(self._main, fg_color="transparent")
        self._history_frame.grid(row=7, column=0, sticky="ew", padx=24, pady=(0, 32))
        self._history_frame.grid_columnconfigure(0, weight=1)

    # ── Result card ───────────────────────────────────────────────────────────

    def _build_result_card(self, meta=None):
        for w in self._result_card.winfo_children():
            w.destroy()

        if meta is None:
            ctk.CTkLabel(
                self._result_card,
                text="🎵  Results will appear here",
                font=ctk.CTkFont("Helvetica Neue", 13),
                text_color=TEXT_SEC
            ).grid(pady=28)
            return

        # Music note icon
        ctk.CTkLabel(
            self._result_card,
            text="♪",
            font=ctk.CTkFont("Helvetica Neue", 60),
            text_color=ACCENT,
            width=120, height=120,
            fg_color=BG_MID,
            corner_radius=16
        ).grid(row=0, column=0, pady=(20, 12))

        # Title from metadata
        ctk.CTkLabel(
            self._result_card,
            text=meta.get("title", "Unknown"),
            font=ctk.CTkFont("Helvetica Neue", 20, "bold"),
            text_color=TEXT_PRI, wraplength=340
        ).grid(row=1, column=0, padx=20)

        # Artist from metadata
        artist = meta.get("artist", "")
        ctk.CTkLabel(
            self._result_card,
            text=artist if artist else "Unknown Artist",
            font=ctk.CTkFont("Helvetica Neue", 14),
            text_color=ACCENT2
        ).grid(row=2, column=0, pady=(4, 8))

        # Spotify + YouTube buttons
        q = urllib.parse.quote(f"{meta.get('title', '')} {artist}".strip())

        btn_row = ctk.CTkFrame(self._result_card, fg_color="transparent")
        btn_row.grid(row=3, column=0, pady=(4, 20))

        spotify_img = ctk.CTkImage(Image.open("spotify.png"), size=(20, 20))
        youtube_img = ctk.CTkImage(Image.open("youtube.png"), size=(20, 20))

        ctk.CTkButton(
            btn_row, image=spotify_img, text=" Spotify", width=130, height=36,
            fg_color="#1DB954", hover_color="#19a34a",
            font=ctk.CTkFont("Helvetica Neue", 13, "bold"),
            text_color="white", corner_radius=18,
            compound="left",  # icon left of text
            command=lambda: webbrowser.open(f"https://open.spotify.com/search/{q}")
        ).grid(row=0, column=0, padx=8)

        ctk.CTkButton(
            btn_row, image=youtube_img, text=" YouTube", width=130, height=36,
            fg_color="#CC0000", hover_color="#990000",
            font=ctk.CTkFont("Helvetica Neue", 13, "bold"),
            text_color="white", corner_radius=18,
            compound="left",
            command=lambda: webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
        ).grid(row=0, column=1, padx=8)

    # ── Canvas button drawing ─────────────────────────────────────────────────

    def _draw_listen_button(self, idle=True, fraction=0, pulse_phase=0.0):
        c = self._pulse_canvas
        c.delete("all")
        cx, cy, r = 120, 120, 70                 # ← center of 240×240 canvas

        if idle:
            c.create_oval(cx-r-12, cy-r-12, cx+r+12, cy+r+12,
                        outline=ACCENT, width=2, fill="")
            c.create_oval(cx-r, cy-r, cx+r, cy+r,
                        fill=ACCENT, outline="")
            c.create_text(cx, cy, text="♪", fill="white",
                        font=("Helvetica Neue", 36, "bold"))
        else:
            # ── Two ripple rings
            for ring_offset in [0.0, 0.5]:
                phase  = (pulse_phase + ring_offset) % 1.0
                eased  = 1 - (1 - phase) ** 2
                ring_r = r + 12 + eased * 46
                stipple = "gray75" if phase < 0.33 else ("gray50" if phase < 0.66 else "gray25")
                width  = max(1, int((1 - phase) * 3))
                c.create_oval(cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r,
                            outline=ACCENT, width=width, fill="", stipple=stipple)

            # ── Breathing core
            breathe = 0.04 * np.sin(pulse_phase * 2 * np.pi)
            core_r  = r * (1 + breathe)
            c.create_oval(cx - core_r, cy - core_r, cx + core_r, cy + core_r,
                        fill="#3A3FCC", outline=ACCENT, width=2)

            # ── Bars — INDENTED inside else ──────────────────────────────
            bar_phases   = [0.0, 0.18, 0.36, 0.54, 0.36, 0.18, 0.0]
            base_heights = [14,  22,   18,   30,   18,   22,   14 ]
            for i, (bh, bp) in enumerate(zip(base_heights, bar_phases)):
                wave = np.sin((pulse_phase + bp) * 2 * np.pi)
                h    = max(6, int(bh + wave * bh * 0.55))
                x    = cx - 36 + i * 12
                c.create_rectangle(x, cy - h // 2, x + 6, cy + h // 2,
                                   fill="white", outline="")

    def _animate_recording(self, start_time, duration):
        if not self._recording:
            return
        elapsed     = time.time() - start_time
        fraction    = min(elapsed / duration, 1.0)
        pulse_phase = (elapsed % 1.2) / 1.2          # full cycle every 1.2s

        self._progress.set(fraction)
        self._draw_listen_button(idle=False, fraction=fraction, pulse_phase=pulse_phase)

        if fraction < 1.0:
            self.after(40, lambda: self._animate_recording(start_time, duration))  # ~25 fps

    # ── Listen / record flow ──────────────────────────────────────────────────

    def _toggle_listen(self):
        if self._recording:
            return
        self._recording = True
        self._build_result_card(None)
        dur_map = {"5s": 5, "10s": 10, "15s": 15}
        duration = dur_map.get(self._dur_seg.get(), 10)
        self._status_var.set("Listening…")
        self._status_lbl.configure(text_color=ACCENT2)
        self._animate_recording(time.time(), duration)
        threading.Thread(
            target=self._do_recognition, args=(duration,), daemon=True
        ).start()

    def _do_recognition(self, duration):
        try:
            total = int(duration * SR)
            audio = sd.rec(total, samplerate=SR, channels=1, dtype='float32')
            sd.wait()
            samples = audio.flatten()
        except Exception as e:
            self.after(0, self._on_error, str(e))
            return

        self.after(0, self._status_var.set, "Identifying song…")

        meta, reason = match_fingerprints(samples)
        self.after(0, self._on_result, meta, reason)

    def _on_result(self, meta, reason=None):
        self._recording = False
        self._progress.set(0)
        self._draw_listen_button(idle=True)

        if meta:
            self._status_var.set("Song identified! ✓")
            self._status_lbl.configure(text_color=SUCCESS)
            self._build_result_card(meta)

            entry = {**meta, "timestamp": datetime.now().strftime("%b %d, %H:%M")}
            self._history.insert(0, entry)
            self._history = self._history[:50]
            self._save_history()
            self._refresh_history_panel()
        else:
            if reason == "no_db":
                self._status_var.set("Database not found — run build_db.py first")
            else:
                self._status_var.set("No song found — try again")
            self._status_lbl.configure(text_color=DANGER)
            self._build_result_card(None)

        self.after(4000, lambda: self._status_var.set("Tap to identify a song"))
        self.after(4000, lambda: self._status_lbl.configure(text_color=TEXT_SEC))

    def _on_error(self, msg):
        self._recording = False
        self._progress.set(0)
        self._draw_listen_button(idle=True)
        self._status_var.set("Error — check microphone")
        self._status_lbl.configure(text_color=DANGER)
        print(f"[Error] {msg}")

    # ── History ───────────────────────────────────────────────────────────────

    def _refresh_history_panel(self):
        for w in self._history_frame.winfo_children():
            w.destroy()
        if not self._history:
            ctk.CTkLabel(
                self._history_frame,
                text="No songs identified yet",
                font=ctk.CTkFont("Helvetica Neue", 13),
                text_color=TEXT_SEC
            ).grid(pady=12)
            return
        for i, entry in enumerate(self._history[:15]):
            self._add_history_item(entry, i)

    def _add_history_item(self, entry, row):
        card = ctk.CTkFrame(
            self._history_frame, fg_color=BG_CARD,
            corner_radius=14, border_width=1, border_color=BORDER
        )
        card.grid(row=row, column=0, sticky="ew", pady=4)
        card.grid_columnconfigure(1, weight=1)

        # ── Note icon (col 0) ─────────────────────────────────────────────
        ctk.CTkLabel(
            card, text="♪",
            font=ctk.CTkFont("Helvetica Neue", 20),
            text_color=ACCENT,
            width=48, height=48,
            fg_color=BG_MID, corner_radius=10
        ).grid(row=0, column=0, rowspan=2, padx=12, pady=10)

        # ── Middle: title + subtitle row (col 1) ──────────────────────────
        ctk.CTkLabel(
            card,
            text=entry.get("title", "Unknown"),
            font=ctk.CTkFont("Helvetica Neue", 13, "bold"),
            text_color=TEXT_PRI, anchor="w"
        ).grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=(10, 0))

        # ── Subtitle: artist · timestamp · score badge ────────────────────
        subtitle_frame = ctk.CTkFrame(card, fg_color="transparent")
        subtitle_frame.grid(row=1, column=1, sticky="w", padx=(0, 8), pady=(0, 10))

        artist = entry.get("artist", "")
        ts     = entry.get("timestamp", "")
        meta_text = f"{artist}  ·  {ts}" if artist else ts

        ctk.CTkLabel(
            subtitle_frame,
            text=meta_text,
            font=ctk.CTkFont("Helvetica Neue", 11),
            text_color=TEXT_SEC
        ).grid(row=0, column=0, sticky="w")

        # Score badge — only shown when score is present
        score = entry.get("score")
        if score is not None:
            badge = ctk.CTkFrame(
                subtitle_frame,
                fg_color=BG_MID,
                corner_radius=8,
                border_width=0,
                width=0, height=0
            )
            badge.grid(row=0, column=1, padx=(6, 0), sticky="w")

            ctk.CTkLabel(
                badge,
                text=str(score),
                font=ctk.CTkFont("Helvetica Neue", 11, "bold"),
                text_color=ACCENT,       # same color as song-name accent (♪ icon color)
                padx=6, pady=1
            ).grid(row=0, column=0)

        # ── Bottom-right: Spotify + YouTube icon buttons in one row (col 2) ─
        q = urllib.parse.quote(
            f"{entry.get('title', '')} {entry.get('artist', '')}".strip()
        )

        link_row = ctk.CTkFrame(card, fg_color="transparent")
        link_row.grid(row=1, column=2, padx=(0, 10), pady=(0, 10), sticky="w")

        # Spotify icon button
        try:
            spotify_img = ctk.CTkImage(Image.open("spotify.png"), size=(14, 14))
            ctk.CTkButton(
                link_row,
                image=spotify_img, text="",
                width=24, height=24,
                fg_color="#1DB954", hover_color="#19a34a",
                corner_radius=6,
                command=lambda q=q: webbrowser.open(f"https://open.spotify.com/search/{q}")
            ).grid(row=0, column=0, padx=(0, 4))
        except Exception:
            ctk.CTkButton(
                link_row,
                text="S", width=24, height=24,
                fg_color="#1DB954", hover_color="#19a34a",
                font=ctk.CTkFont("Helvetica Neue", 10, "bold"),
                text_color="white", corner_radius=6,
                command=lambda q=q: webbrowser.open(f"https://open.spotify.com/search/{q}")
            ).grid(row=0, column=0, padx=(0, 4))

        # YouTube icon button
        try:
            youtube_img = ctk.CTkImage(Image.open("youtube.png"), size=(14, 14))
            ctk.CTkButton(
                link_row,
                image=youtube_img, text="",
                width=24, height=24,
                fg_color="#CC0000", hover_color="#990000",
                corner_radius=6,
                command=lambda q=q: webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            ).grid(row=0, column=1)
        except Exception:
            ctk.CTkButton(
                link_row,
                text="Y", width=24, height=24,
                fg_color="#CC0000", hover_color="#990000",
                font=ctk.CTkFont("Helvetica Neue", 10, "bold"),
                text_color="white", corner_radius=6,
                command=lambda q=q: webbrowser.open(f"https://www.youtube.com/results?search_query={q}")
            ).grid(row=0, column=1)

    def _clear_history(self):
        if messagebox.askyesno("Clear History", "Remove all song history?"):
            self._history = []
            self._save_history()
            self._refresh_history_panel()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = SoundSnapApp()
    app.mainloop()