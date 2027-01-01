"""Loopback integration and unit tests for receiver.py."""

from __future__ import annotations

import array
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import struct
import tempfile
import threading
import unittest
import uuid
import wave

import receiver


def pack_float32_samples(samples: list[float]) -> bytes:
    return struct.pack(f"<{len(samples)}f", *samples)


def read_wav_pcm16_samples(wav_path: Path) -> tuple[int, int, int, list[int]]:
    with wave.open(str(wav_path), "rb") as wave_reader:
        channel_count = wave_reader.getnchannels()
        sample_width = wave_reader.getsampwidth()
        frame_rate = wave_reader.getframerate()
        raw_frames = wave_reader.readframes(wave_reader.getnframes())
    pcm_samples = array.array("h")
    pcm_samples.frombytes(raw_frames)
    return channel_count, sample_width, frame_rate, list(pcm_samples)


class ReceiverTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        base_path = Path(self._temporary_directory.name)
        self.root_directory = base_path / "recordings"
        self.token_file_path = base_path / "token.txt"
        self.bearer_token = "synthetic-loopback-token-0123456789"
        self.token_file_path.write_text(self.bearer_token + "\n", encoding="utf-8")
        self.allowed_origins = (
            "http://localhost:5173",
            "app://t3-code",
            "t3code://app",
        )
        configuration = receiver.parse_command_line_arguments(
            [
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--root",
                str(self.root_directory),
                "--token-file",
                str(self.token_file_path),
                "--origin",
                self.allowed_origins[0],
                "--origin",
                self.allowed_origins[1],
                "--origin", self.allowed_origins[2],
            ]
        )
        self.server = receiver.create_recording_server(configuration)
        self.server_port = self.server.server_address[1]
        self.server_thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )
        self.server_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=5)
        self._temporary_directory.cleanup()

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = HTTPConnection("127.0.0.1", self.server_port, timeout=15)
        try:
            request_headers = dict(headers or {})
            if body is not None and "Content-Length" not in request_headers:
                request_headers["Content-Length"] = str(len(body))
            connection.request(method, path, body=body, headers=request_headers)
            response = connection.getresponse()
            response_body = response.read()
            response_headers = {
                key.lower(): value for key, value in response.getheaders()
            }
            return response.status, response_headers, response_body
        finally:
            connection.close()

    def _auth_headers(self, origin: str | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.bearer_token}"}
        if origin is not None:
            headers["Origin"] = origin
        return headers

    def test_desktop_stripped_origin(self):
        path = f"/recordings/{uuid.uuid4()}"
        for method, suffix in [("PUT", "/0"), ("POST", "/status")]:
            status, headers, _ = self._request("OPTIONS", path+suffix, headers={
                "Access-Control-Request-Method":method,
                "Access-Control-Request-Headers":"authorization,content-type"})
            self.assertEqual(status, 204)
            self.assertEqual(headers.get("access-control-allow-origin"), "t3code://app")
            body = bytes(4) if method == "PUT" else b"{}"
            self.assertEqual(self._request(method,path+suffix,body)[0],401)
            status, headers, _ = self._request(method,path+suffix,body,self._auth_headers())
            self.assertEqual(status,200)
            self.assertEqual(headers.get("access-control-allow-origin"),"t3code://app")
            self.assertEqual(self._request(method,path+suffix,body,self._auth_headers("null"))[0],403)

    def test_cors_and_pna_preflight(self) -> None:
        recording_identifier = str(uuid.uuid4())
        status, headers, _ = self._request(
            "OPTIONS",
            f"/recordings/{recording_identifier}/0",
            headers={
                "Origin": self.allowed_origins[1],
                "Access-Control-Request-Method": "PUT",
                "Access-Control-Request-Headers": "Authorization",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        self.assertEqual(status, 204)
        self.assertEqual(headers.get("access-control-allow-origin"), self.allowed_origins[1])
        self.assertEqual(headers.get("access-control-allow-private-network"), "true")
        self.assertIn("Origin", headers.get("vary", ""))

        spoofed_status, spoofed_headers, _ = self._request(
            "OPTIONS",
            f"/recordings/{recording_identifier}/0",
            headers={
                "Origin": "http://localhost:5173.evil.example",
                "Access-Control-Request-Method": "PUT",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        self.assertEqual(spoofed_status, 403)
        self.assertNotIn("access-control-allow-origin", spoofed_headers)
        self.assertNotIn("access-control-allow-private-network", spoofed_headers)

    def test_authentication_and_origin_enforcement(self) -> None:
        recording_identifier = str(uuid.uuid4())
        sample_bytes = pack_float32_samples([0.0, 0.25])

        missing_auth_status, missing_auth_headers, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=sample_bytes,
            headers={"Origin": self.allowed_origins[0]},
        )
        self.assertEqual(missing_auth_status, 401)
        self.assertEqual(missing_auth_headers.get("www-authenticate"), "Bearer")
        self.assertEqual(
            missing_auth_headers.get("access-control-allow-origin"),
            self.allowed_origins[0],
        )

        wrong_auth_status, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=sample_bytes,
            headers={"Authorization": "Bearer wrong-token"},
        )
        self.assertEqual(wrong_auth_status, 401)

        bad_origin_status, bad_origin_headers, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=sample_bytes,
            headers=self._auth_headers(origin="https://untrusted.example"),
        )
        self.assertEqual(bad_origin_status, 403)
        self.assertNotIn("access-control-allow-origin", bad_origin_headers)

    def test_chunk_idempotency_conflict_and_validation(self) -> None:
        recording_identifier = str(uuid.uuid4())
        chunk_zero = pack_float32_samples([0.0, 0.5, -0.5, 1.0])
        different_chunk_zero = pack_float32_samples([0.0, 0.25, -0.25, 1.0])

        first_status, _, first_body = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=chunk_zero,
            headers=self._auth_headers(origin=self.allowed_origins[0]),
        )
        self.assertEqual(first_status, 200)
        self.assertEqual(json.loads(first_body)["duplicate"], False)

        retry_status, _, retry_body = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=chunk_zero,
            headers=self._auth_headers(origin=self.allowed_origins[0]),
        )
        self.assertEqual(retry_status, 200)
        self.assertEqual(json.loads(retry_body)["duplicate"], True)

        conflict_status, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=different_chunk_zero,
            headers=self._auth_headers(),
        )
        self.assertEqual(conflict_status, 409)

        unaligned_status, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/1",
            body=b"123",
            headers=self._auth_headers(),
        )
        self.assertEqual(unaligned_status, 400)

        oversized_status, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/1",
            body=b"\x00" * (receiver.MAXIMUM_CHUNK_BYTES + 4),
            headers=self._auth_headers(),
        )
        self.assertEqual(oversized_status, 413)

        bad_index_status, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/01",
            body=chunk_zero,
            headers=self._auth_headers(),
        )
        self.assertEqual(bad_index_status, 400)

    def test_finish_missing_unexpected_idempotent_and_pcm16_conversion(self) -> None:
        recording_identifier = str(uuid.uuid4())
        chunk_zero = pack_float32_samples([0.0, 0.5, -0.5, 1.5, -1.5])
        chunk_one = pack_float32_samples([math.nan, math.inf, -math.inf, 1.0, -1.0])

        # Upload chunk 1 before chunk 0 to verify out-of-order support.
        status_one, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/1",
            body=chunk_one,
            headers=self._auth_headers(),
        )
        self.assertEqual(status_one, 200)

        # Missing chunk 0 should fail with 409.
        finish_body = json.dumps(
            {"count": 2, "threadId": None, "projectId": "proj-synthetic-1"}
        ).encode("utf-8")
        missing_status, _, missing_body = self._request(
            "POST",
            f"/recordings/{recording_identifier}/finish",
            body=finish_body,
            headers={**self._auth_headers(), "Content-Type": "application/json"},
        )
        self.assertEqual(missing_status, 409)
        self.assertEqual(json.loads(missing_body)["missing"], [0])

        # Upload chunk 0.
        status_zero, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=chunk_zero,
            headers=self._auth_headers(),
        )
        self.assertEqual(status_zero, 200)

        # Unexpected extra chunk check (count=1 while chunk 1 exists).
        unexpected_body = json.dumps(
            {"count": 1, "threadId": None, "projectId": "proj-synthetic-1"}
        ).encode("utf-8")
        unexpected_status, _, unexpected_response = self._request(
            "POST",
            f"/recordings/{recording_identifier}/finish",
            body=unexpected_body,
            headers={**self._auth_headers(), "Content-Type": "application/json"},
        )
        self.assertEqual(unexpected_status, 409)
        self.assertEqual(json.loads(unexpected_response)["unexpected"], [1])

        # Valid finish with threadId=null.
        finish_status, _, finish_response = self._request(
            "POST",
            f"/recordings/{recording_identifier}/finish",
            body=finish_body,
            headers={**self._auth_headers(), "Content-Type": "application/json"},
        )
        self.assertEqual(finish_status, 200)
        self.assertEqual(
            json.loads(finish_response),
            {"count": 2, "threadId": None, "projectId": "proj-synthetic-1"},
        )

        recording_directory = self.root_directory / recording_identifier
        wav_path = recording_directory / "audio.wav"
        ready_path = recording_directory / "ready.json"
        self.assertTrue(wav_path.exists())
        self.assertTrue(ready_path.exists())
        self.assertFalse((recording_directory / "chunks").exists())

        channels, sample_width, frame_rate, pcm_samples = read_wav_pcm16_samples(wav_path)
        self.assertEqual((channels, sample_width, frame_rate), (1, 2, 16000))
        self.assertEqual(
            pcm_samples,
            [0, 16384, -16384, 32767, -32768, 0, 0, 0, 32767, -32768],
        )

        # Idempotent finish retry succeeds.
        retry_finish_status, _, _ = self._request(
            "POST",
            f"/recordings/{recording_identifier}/finish",
            body=finish_body,
            headers={**self._auth_headers(), "Content-Type": "application/json"},
        )
        self.assertEqual(retry_finish_status, 200)

        # Conflicting finish retry fails with 409.
        conflict_finish_body = json.dumps(
            {"count": 2, "threadId": "thread-other", "projectId": "proj-synthetic-1"}
        ).encode("utf-8")
        conflict_finish_status, _, _ = self._request(
            "POST",
            f"/recordings/{recording_identifier}/finish",
            body=conflict_finish_body,
            headers={**self._auth_headers(), "Content-Type": "application/json"},
        )
        self.assertEqual(conflict_finish_status, 409)

        # PUT after finish fails with 409.
        late_put_status, _, _ = self._request(
            "PUT",
            f"/recordings/{recording_identifier}/0",
            body=chunk_zero,
            headers=self._auth_headers(),
        )
        self.assertEqual(late_put_status, 409)

    def test_streaming_maximum_size_chunks(self) -> None:
        recording_identifier = str(uuid.uuid4())
        # Two 4 MiB chunks = 2,097,152 float32 samples (~131 seconds of 16kHz audio).
        single_chunk = struct.pack("<f", 0.25) * (receiver.MAXIMUM_CHUNK_BYTES // 4)
        for chunk_index in range(2):
            status, _, _ = self._request(
                "PUT",
                f"/recordings/{recording_identifier}/{chunk_index}",
                body=single_chunk,
                headers=self._auth_headers(),
            )
            self.assertEqual(status, 200)

        finish_body = json.dumps(
            {"count": 2, "threadId": "thread-123", "projectId": "proj-123"}
        ).encode("utf-8")
        finish_status, _, _ = self._request(
            "POST",
            f"/recordings/{recording_identifier}/finish",
            body=finish_body,
            headers={**self._auth_headers(), "Content-Type": "application/json"},
        )
        self.assertEqual(finish_status, 200)

        wav_path = self.root_directory / recording_identifier / "audio.wav"
        with wave.open(str(wav_path), "rb") as wave_reader:
            self.assertEqual(wave_reader.getnchannels(), 1)
            self.assertEqual(wave_reader.getsampwidth(), 2)
            self.assertEqual(wave_reader.getframerate(), 16000)
            self.assertEqual(wave_reader.getnframes(), 2 * (receiver.MAXIMUM_CHUNK_BYTES // 4))

    def test_cli_validation_rejects_wildcard_origin(self) -> None:
        with self.assertRaises(ValueError):
            receiver.validate_allowed_origins(["*"])


if __name__ == "__main__":
    unittest.main()
