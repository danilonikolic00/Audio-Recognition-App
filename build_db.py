import os
import pickle
import librosa
from fingerprint import create_fingerprints
from collections import defaultdict

# Try reading ID3/Vorbis tags
try:
    import mutagen
    from mutagen.easyid3 import EasyID3
    from mutagen.mp3 import MP3
    from mutagen.flac import FLAC
    from mutagen.oggvorbis import OggVorbis
    HAS_MUTAGEN = True
except ImportError:
    HAS_MUTAGEN = False
    print("⚠ mutagen not installed — metadata won't be read. Run: pip install mutagen")

SONGS_DIR = "songs"
DB_FILE   = "fingerprints.pkl"

SUPPORTED = (".wav", ".mp3", ".flac", ".ogg")


def read_metadata(path, filename):
    """Return (title, artist) from file tags, falling back to filename."""
    title, artist = None, None

    if HAS_MUTAGEN:
        try:
            ext = os.path.splitext(filename)[1].lower()
            if ext == ".mp3":
                tags = EasyID3(path)
                title  = tags.get("title",  [None])[0]
                artist = tags.get("artist", [None])[0]
            elif ext == ".flac":
                tags = FLAC(path)
                title  = tags.get("title",  [None])[0]
                artist = tags.get("artist", [None])[0]
            elif ext == ".ogg":
                tags = OggVorbis(path)
                title  = tags.get("title",  [None])[0]
                artist = tags.get("artist", [None])[0]
            # .wav — try generic mutagen
            else:
                tags = mutagen.File(path)
                if tags:
                    title  = (tags.get("TIT2") or tags.get("title",  [None]))[0] if tags.get("TIT2") or tags.get("title") else None
                    artist = (tags.get("TPE1") or tags.get("artist", [None]))[0] if tags.get("TPE1") or tags.get("artist") else None
        except Exception:
            pass

    # Fallback: use filename without extension
    if not title:
        title = os.path.splitext(filename)[0]
    if not artist:
        artist = ""

    return str(title), str(artist)


# ── Build ─────────────────────────────────────────────────────────────────────

inverted_index = defaultdict(list)
metadata_store = {}   # filename -> {"title": ..., "artist": ...}

for file in sorted(os.listdir(SONGS_DIR)):
    if file.lower().endswith(SUPPORTED):
        path = os.path.join(SONGS_DIR, file)
        try:
            audio, sr = librosa.load(path, sr=22050, mono=True)
        except Exception as e:
            print(f"✘ {file} — could not load: {e}")
            continue

        fingerprints = create_fingerprints(audio, sr)

        for h, t in fingerprints:
            inverted_index[h].append((file, t))

        title, artist = read_metadata(path, file)
        metadata_store[file] = {"title": title, "artist": artist}

        tag_info = f"{title} — {artist}" if artist else title
        print(f"✔ {file} | {tag_info} | fingerprints: {len(fingerprints)}")

db = {
    "index":    dict(inverted_index),
    "metadata": metadata_store,
}

with open(DB_FILE, "wb") as f:
    pickle.dump(db, f)

print(f"\n✅ Baza uspešno kreirana ({len(metadata_store)} songs)")