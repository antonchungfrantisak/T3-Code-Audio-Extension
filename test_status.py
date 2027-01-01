"""Status and retry over loopback with a synthetic queue and database. No real sound or chats."""
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import Mock
import uuid
import wave

import receiver
from worker import process, save


class Status(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        base = Path(workspace.name)
        self.database = base / "state.sqlite"
        with closing(sqlite3.connect(self.database, isolation_level=None)) as database:
            database.executescript("""
              CREATE TABLE projection_projects(project_id,title,deleted_at,archived_at);
              INSERT INTO projection_projects VALUES('project','Project name',NULL,NULL);
              CREATE TABLE orchestration_v2_projection_threads(thread_id,project_id,title,deleted_at,archived_at);
              INSERT INTO orchestration_v2_projection_threads VALUES('chat','project','Chat name',NULL,NULL);
              INSERT INTO orchestration_v2_projection_threads VALUES('old','project','Old',NULL,'2026');
              CREATE TABLE orchestration_v2_projection_runs(thread_id,status);
              CREATE TABLE orchestration_v2_projection_runtime_requests(thread_id,status);
              CREATE TABLE orchestration_v2_projection_messages(thread_id,role,payload_json);
            """)
        (base / "token").write_text("synthetic-token", encoding="utf8")
        configuration = receiver.parse_command_line_arguments(
            ["--host", "127.0.0.1", "--port", "0", "--root", str(base / "queue"),
             "--token-file", str(base / "token"), "--origin", "app://t3-code",
             "--database", str(self.database)])
        self.server = receiver.create_recording_server(configuration)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.identifier = str(uuid.uuid4())
        self.folder = base / "queue" / self.identifier

    def post(self, endpoint, body=None, token="synthetic-token", origin="app://t3-code", raw=None):
        with closing(HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=15)) as connection:
            connection.request("POST", f"/recordings/{self.identifier}/{endpoint}",
                               body=raw if raw is not None else json.dumps(body or {}),
                               headers={"Authorization": "Bearer " + token, "Origin": origin})
            response = connection.getresponse()
            return response.status, json.loads(response.read())

    def status(self, body=None):
        return self.post("status", body)[1]

    def finished(self, thread="chat", seconds=10):
        self.folder.mkdir(exist_ok=True)
        with wave.open(str(self.folder / "audio.wav"), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(32000 * seconds))
        save(self.folder / "ready.json", json.dumps({"threadId": thread, "projectId": "project"}))

    def test_authentication_and_body(self):
        for endpoint in ("status", "retry"):
            self.assertEqual(self.post(endpoint, token="wrong")[0], 401)
            self.assertEqual(self.post(endpoint, origin="https://evil.example")[0], 403)
            self.assertEqual(self.post(endpoint, raw="[]")[0], 400)

    def test_destination_before_and_during_upload(self):
        names = {"threadTitle": "Chat name", "projectTitle": "Project name", "threadId": "chat"}
        request = {"threadId": "chat", "projectId": "project"}
        self.assertEqual(self.status(request), dict(state="unknown", **names))
        self.assertFalse(self.folder.exists())
        self.assertEqual(self.status({"threadId": "old", "projectId": "project"}),
                         {"state": "unknown", "projectTitle": "Project name"})
        (self.folder / "chunks").mkdir(parents=True)
        (self.folder / "chunks/0.f32").write_bytes(bytes(64000 * 30))
        save(self.folder / "progress.json", '{"seconds": 12.5}')
        self.assertEqual(self.status(request),
                         dict(state="uploading", totalSeconds=30, processedSeconds=12.5, **names))

    def test_states_after_finish(self):
        self.finished()
        self.assertEqual(self.status()["state"], "queued")
        save(self.folder / "status", "transcribing")
        save(self.folder / "progress.json", '{"seconds": 4}')
        answer = self.status({"threadId": "old", "projectId": "other"})  # Saved destination wins.
        self.assertEqual((answer["state"], answer["processedSeconds"], answer["totalSeconds"],
                          answer["threadTitle"]), ("transcribing", 4, 10, "Chat name"))
        for marker, state in [("waiting", "waiting"), ("waiting-for-cli", "connecting"),
                              ("failed-ValueError", "retrying"), ("paused-for-live-recording", "paused"),
                              ("waiting-for-complete-audio", "queued")]:
            save(self.folder / "status", marker)
            self.assertEqual(self.status()["state"], state, marker)
        save(self.folder / "transcript.txt", "Recording, 10 sec\nmade up")
        save(self.folder / "sending", "[]")
        self.assertEqual(self.post("retry")[1]["state"], "checking")
        self.assertTrue((self.folder / "sending").exists())
        save(self.folder / "sent", "chat")
        answer = self.post("retry")[1]
        self.assertEqual((answer["state"], answer["processedSeconds"]), ("delivered", 10))
        self.assertNotIn("retryable", answer)
        self.assertTrue((self.folder / "sent").exists())

    def test_retry_of_definite_failure(self):
        self.finished()
        save(self.folder / "transcript.txt",
             "Recording, not transcribed\nTranscription failed several times. Made up.")
        self.assertEqual(self.status()["state"], "queued")  # The notice is still on its way.
        save(self.folder / "sent", "chat")
        answer = self.status()
        self.assertEqual((answer["state"], answer["retryable"]), ("failed", True))
        self.assertEqual(self.post("retry")[1]["state"], "queued")
        self.assertEqual(self.post("retry")[1]["state"], "queued")  # A second click does nothing.
        self.assertEqual((self.folder / "retry").read_text(), "1")
        self.assertFalse((self.folder / "transcript.txt").exists())
        self.assertTrue((self.folder / "audio.wav").exists())

        # The earlier notice in the chat must not count as receipt of the retried transcript.
        save(self.folder / "transcript.txt", "Recording, 10 sec\nmade up")
        with closing(sqlite3.connect(self.database, isolation_level=None)) as database:
            add = "INSERT INTO orchestration_v2_projection_messages VALUES('chat','user',?)"
            database.execute(add, ("Recording ID " + self.identifier,))
            delivery = Mock(side_effect=TimeoutError())
            with self.assertRaises(TimeoutError):
                process(self.folder, self.database, delivery)
            self.assertEqual(process(self.folder, self.database, delivery), "check-receipt")
            database.execute(add, (f"Recording ID {self.identifier} retry 1",))
            self.assertEqual(process(self.folder, self.database, delivery), "sent")
        delivery.assert_called_once()

    def test_interrupted_retry(self):
        self.finished(thread=None)
        save(self.folder / "transcript.txt", "Recording, not transcribed\nTranscription failed several times.")
        self.assertNotIn("processedSeconds", self.status())
        save(self.folder / "sent", "chat")
        (self.folder / "transcript.txt").rename(self.folder / "retry-notice")
        self.assertTrue(self.status()["retryable"])
        self.assertEqual(self.post("retry")[1]["state"], "queued")
        self.assertEqual(json.loads((self.folder / "ready.json").read_text())["threadId"], "chat")

    def test_failures_without_retry(self):
        self.finished()
        save(self.folder / "no-speech", "Audio retained")
        answer = self.post("retry")[1]
        self.assertEqual((answer["state"], answer["retryable"]), ("silent", False))
        (self.folder / "no-speech").unlink()
        save(self.folder / "transcript.txt", "Recording, not transcribed\nThis sound file could not be opened.")
        save(self.folder / "sent", "chat")
        answer = self.post("retry")[1]
        self.assertEqual((answer["state"], answer["retryable"]), ("failed", False))
        self.assertTrue((self.folder / "transcript.txt").exists())


if __name__ == "__main__":
    unittest.main()
