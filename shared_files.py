"""Find sound files attached to T3 messages and put them into the recording queue."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import uuid
import wave

SOUND_EXTENSIONS = {".m4a", ".m4b", ".mp3", ".wav", ".aac", ".caf", ".qta", ".flac", ".ogg",
                    ".opus", ".amr", ".3gp", ".aif", ".aiff", ".wma", ".weba"}
# T3's own voice messages. A chat model may hear those directly, so short ones stay untouched.
T3_VOICE_MESSAGE = re.compile(r"recording-\d{13}\.\w+")
SHORTEST_T3_VOICE_MESSAGE_SECONDS = 120
# SQLite can reuse the numbers of deleted rows, so each search looks back a little.
ROWS_TO_LOOK_BACK = 500


class UnreadableSound(ValueError):
    pass


def is_sound(attachment):
    return (attachment.get("mimeType", "").startswith("audio/")
            or Path(attachment.get("name", "")).suffix.lower() in SOUND_EXTENSIONS)


def decode_to_wav(source, destination):
    """Write 16 kHz mono sound and return its length in seconds."""
    import av  # live.py also imports this module, in an environment without this decoder.
    temporary = destination.with_suffix(".part")
    samples = 0
    try:
        with av.open(str(source)) as container, wave.open(str(temporary), "wb") as output:
            if not container.streams.audio:
                raise UnreadableSound("no sound in the file")
            output.setparams((1, 2, 16000, 0, "NONE", ""))
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            for frame in container.decode(container.streams.audio[0]):
                for converted in resampler.resample(frame):
                    output.writeframesraw(converted.to_ndarray().tobytes())
                    samples += converted.samples
            for converted in resampler.resample(None):
                output.writeframesraw(converted.to_ndarray().tobytes())
                samples += converted.samples
    except av.error.FFmpegError as error:
        raise UnreadableSound(type(error).__name__) from error
    if not samples:
        raise UnreadableSound("no sound in the file")
    os.replace(temporary, destination)
    return samples / 16000


class SharedFiles:
    def __init__(self, root, database, attachments, save):
        self.root, self.database, self.attachments, self.save = root, database, attachments, save
        self.last_row = 0
        started = root / "shared-files-since"
        if not started.exists():
            save(started, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"))
        self.since = started.read_text(encoding="utf8")

    def messages(self):
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as database:
            newest = database.execute(
                "SELECT max(rowid) FROM orchestration_v2_projection_messages").fetchone()[0] or 0
            rows = database.execute(
                "SELECT m.payload_json, m.thread_id, t.project_id, m.created_at "
                "FROM orchestration_v2_projection_messages m "
                "JOIN orchestration_v2_projection_threads t ON t.thread_id=m.thread_id "
                "WHERE m.rowid>? AND m.role='user' AND m.created_at>=? "
                "AND json_array_length(m.payload_json,'$.attachments')>0 ORDER BY m.rowid",
                (min(self.last_row, newest) - ROWS_TO_LOOK_BACK, self.since)).fetchall()
        return newest, rows

    def collect(self):
        """Queue every new sound file. A file that is not on disk yet is looked for again."""
        newest, rows = self.messages()
        complete = True
        hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        for payload, thread, project, created in rows:
            for attachment in filter(is_sound, json.loads(payload)["attachments"]):
                complete &= self.queue(attachment, thread, project) or created < hour_ago
        if complete:
            self.last_row = newest

    def queue(self, attachment, thread, project):
        identifier = attachment["id"]
        directory = self.root / str(uuid.uuid5(uuid.NAMESPACE_URL, "t3-attachment:" + identifier))
        if (directory / "ready.json").exists() or (directory / "ignored").exists():
            return True
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
            return True
        source = next(self.attachments.glob(identifier + ".*"), None)
        if not source or source.stat().st_size != attachment["sizeBytes"]:
            return False
        name = " ".join(attachment["name"].split())[:120]
        directory.mkdir(exist_ok=True)
        try:
            seconds = decode_to_wav(source, directory / "audio.wav")
            if T3_VOICE_MESSAGE.fullmatch(name) and seconds < SHORTEST_T3_VOICE_MESSAGE_SECONDS:
                (directory / "audio.wav").unlink()
                self.save(directory / "ignored", "Short T3 voice message")
                return True
        except UnreadableSound as error:
            self.save(directory / "transcript.txt",
                      f"Recording, not transcribed\nThis sound file could not be opened ({error}).")
        self.save(directory / "ready.json", json.dumps(
            {"threadId": thread, "projectId": project, "sharedFile": name}))
        return True
