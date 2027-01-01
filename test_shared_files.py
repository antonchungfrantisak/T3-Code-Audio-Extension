import json
import sqlite3
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import av
import numpy as np

from shared_files import SharedFiles
from worker import PIPELINE_PYTHON, message, save


def write_sound(path, seconds, codec):
    with av.open(str(path), "w") as output:
        stream = output.add_stream(codec, rate=44100, layout="stereo")
        tone = (np.sin(np.arange(int(44100 * seconds)) / 20) * 8000).astype("int16")
        frame = av.AudioFrame.from_ndarray(np.repeat(tone, 2)[None], format="s16", layout="stereo")
        frame.sample_rate = 44100
        output.mux(stream.encode(frame))
        output.mux(stream.encode(None))


class SharedSound(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name) / "queue"
        self.attachments = Path(workspace.name) / "attachments"
        self.root.mkdir()
        self.attachments.mkdir()
        path = Path(workspace.name) / "state.sqlite"
        self.database = sqlite3.connect(path, isolation_level=None)
        self.addCleanup(self.database.close)
        self.database.executescript("""
          CREATE TABLE orchestration_v2_projection_threads(thread_id,project_id);
          INSERT INTO orchestration_v2_projection_threads VALUES('chat','project');
          CREATE TABLE orchestration_v2_projection_messages(thread_id,role,created_at,payload_json);
        """)
        save(self.root / "shared-files-since", "2026-01-01T00:00:00.000Z")
        self.files = SharedFiles(self.root, path, self.attachments, save)

    def attach(self, identifier, name, mime="audio/x-m4a", created="2099-02-01T00:00:00.000Z", size=None):
        found = list(self.attachments.glob(identifier + ".*"))
        size = size or (found[0].stat().st_size if found else 5)
        self.database.execute("INSERT INTO orchestration_v2_projection_messages VALUES('chat','user',?,?)",
                              (created, json.dumps({"text": "", "attachments": [
                                  {"id": identifier, "name": name, "mimeType": mime, "sizeBytes": size}]})))

    def queued(self):
        return [path.parent for path in self.root.glob("*/ready.json")]

    def test_iphone_file_once(self):
        write_sound(self.attachments / "a-m4a.m4a", 3, "aac")
        self.attach("a-m4a", "Neue\nAufnahme.m4a")
        self.files.collect()
        self.files.collect()
        directory, = self.queued()
        with wave.open(str(directory / "audio.wav")) as sound:
            self.assertEqual(sound.getparams()[:3], (1, 2, 16000))
            self.assertAlmostEqual(sound.getnframes() / 16000, 3, delta=.1)
        save(directory / "transcript.txt", "Recording, 3 sec, 1 speaker\nSpeaker 1, 00:00: Hi")
        self.assertIn('sound file "Neue Aufnahme.m4a"', message(directory))
        self.assertIn("asked for something", message(directory))

    def test_short_voice_message_and_other_files_ignored(self):
        write_sound(self.attachments / "b-wav.wav", 3, "pcm_s16le")
        self.attach("b-wav", "recording-1798236051024.wav", "audio/wav")
        self.attach("c-pdf", "paper.pdf", "application/pdf")
        self.attach("d-m4a", "old.m4a", created="2025-01-01T00:00:00.000Z")
        self.files.collect()
        self.files.collect()
        self.assertEqual(self.queued(), [])

    def test_long_voice_message_is_a_recording(self):
        write_sound(self.attachments / "e-wav.wav", 125, "pcm_s16le")
        self.attach("e-wav", "recording-1798236051024.wav", "audio/wav")
        self.files.collect()
        self.assertEqual(len(self.queued()), 1)

    def test_unreadable_file_is_reported(self):
        (self.attachments / "f-m4a.m4a").write_bytes(b"broken")
        self.attach("f-m4a", "talk.m4a")
        self.files.collect()
        self.assertIn("could not be opened", message(self.queued()[0]))

    def test_file_that_arrives_later(self):
        self.attach("g-m4a", "talk.m4a", size=9)
        self.files.collect()
        self.assertEqual(self.files.last_row, 0)
        (self.attachments / "g-m4a.m4a").write_bytes(b"broken123")
        self.files.collect()
        self.assertEqual(len(self.queued()), 1)

    def test_live_transcription_still_starts(self):
        subprocess.run([PIPELINE_PYTHON, "-B", "-c", "import live"],
                       cwd=Path(__file__).parent, check=True)


if __name__ == "__main__":
    unittest.main()