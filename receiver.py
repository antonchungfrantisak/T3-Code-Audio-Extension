"""Loopback HTTP receiver for chunked long audio recordings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
from typing import Any
import wave

from audio_conversion import convert_float32_bytes_to_pcm16_bytes
import recording_status
import recording_removal


MAXIMUM_CHUNK_BYTES = 4 * 1024 * 1024
MAXIMUM_FINISH_BODY_BYTES = 64 * 1024
SAMPLE_RATE_HERTZ = 16000
FLOAT32_BYTES_PER_SAMPLE = 4
PCM16_BYTES_PER_SAMPLE = 2
CONVERSION_SLICE_SAMPLES = 65536

UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
CHUNK_INDEX_PATTERN = re.compile(r"^(0|[1-9][0-9]*)$")
CHUNK_FILENAME_PATTERN = re.compile(r"^([0-9]+)\.f32$")


@dataclass(frozen=True)
class ReceiverConfiguration:
    host: str
    port: int
    root_directory: Path
    bearer_token: str
    allowed_origins: frozenset[str]
    database_path: Path


class RecordingLockRegistry:
    """Provides one mutual-exclusion lock per recording identifier."""

    def __init__(self) -> None:
        self._registry_lock = threading.Lock()
        self._recording_locks: dict[str, threading.Lock] = {}

    def get_lock(self, recording_identifier: str) -> threading.Lock:
        with self._registry_lock:
            lock = self._recording_locks.get(recording_identifier)
            if lock is None:
                lock = threading.Lock()
                self._recording_locks[recording_identifier] = lock
            return lock


def load_bearer_token(token_file_path: Path) -> str:
    token_text = token_file_path.read_text(encoding="utf-8").strip()
    if not token_text:
        raise ValueError(f"Token file is empty: {token_file_path}")
    return token_text


def validate_allowed_origins(origins: list[str]) -> frozenset[str]:
    if not origins:
        raise ValueError("At least one --origin value is required.")
    validated: set[str] = set()
    for origin in origins:
        cleaned_origin = origin.strip()
        if not cleaned_origin or cleaned_origin == "*" or "://" not in cleaned_origin:
            raise ValueError(f"Invalid exact origin: {origin!r}")
        validated.add(cleaned_origin)
    return frozenset(validated)


def sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            block = handle.read(65536)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_bytes_atomically(destination_path: Path, payload: bytes) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination_path.parent / (
        f".{destination_path.name}.{secrets.token_hex(8)}.tmp"
    )
    try:
        with temporary_path.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination_path)
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
        raise


def assemble_wav_from_chunks(
    chunks_directory: Path,
    chunk_count: int,
    destination_wav_path: Path,
) -> None:
    destination_wav_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_wav_path = destination_wav_path.parent / (
        f".{destination_wav_path.name}.{secrets.token_hex(8)}.tmp"
    )
    slice_byte_size = CONVERSION_SLICE_SAMPLES * FLOAT32_BYTES_PER_SAMPLE
    try:
        with temporary_wav_path.open("wb") as raw_handle:
            with wave.open(raw_handle, "wb") as wave_writer:
                wave_writer.setnchannels(1)
                wave_writer.setsampwidth(PCM16_BYTES_PER_SAMPLE)
                wave_writer.setframerate(SAMPLE_RATE_HERTZ)

                for chunk_index in range(chunk_count):
                    chunk_path = chunks_directory / f"{chunk_index}.f32"
                    with chunk_path.open("rb") as chunk_handle:
                        while True:
                            chunk_slice = chunk_handle.read(slice_byte_size)
                            if not chunk_slice:
                                break
                            wave_writer.writeframesraw(
                                convert_float32_bytes_to_pcm16_bytes(chunk_slice)
                            )
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
        os.replace(temporary_wav_path, destination_wav_path)
    except BaseException:
        if temporary_wav_path.exists():
            temporary_wav_path.unlink(missing_ok=True)
        raise


class RecordingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        configuration: ReceiverConfiguration,
    ) -> None:
        self.configuration = configuration
        self.lock_registry = RecordingLockRegistry()
        super().__init__(server_address, RecordingRequestHandler)


class RecordingRequestHandler(BaseHTTPRequestHandler):
    server: RecordingHTTPServer
    protocol_version = "HTTP/1.1"
    timeout = 60

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json_response(
        self,
        status: HTTPStatus,
        body: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        close_connection: bool = False,
    ) -> None:
        encoded_body = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded_body)))
        self.send_header("Cache-Control", "no-store")
        if close_connection:
            self.close_connection = True
            self.send_header("Connection", "close")
        if extra_headers:
            for header_name, header_value in extra_headers.items():
                self.send_header(header_name, header_value)
        self.end_headers()
        self.wfile.write(encoded_body)

    def _request_origin(self) -> str | None:
        # T3 Desktop strips its own synthetic Origin when forwarding requests.
        # Return CORS permission only to the configured app, never to an arbitrary site.
        origin = self.headers.get("Origin")
        if origin is None and "t3code://app" in self.server.configuration.allowed_origins:
            return "t3code://app"
        return origin

    def _evaluate_origin(self) -> tuple[bool, dict[str, str]]:
        origin_header = self._request_origin()
        if origin_header is None:
            return True, {"Vary": "Origin"}
        if origin_header in self.server.configuration.allowed_origins:
            return True, {
                "Access-Control-Allow-Origin": origin_header,
                "Vary": "Origin",
            }
        return False, {"Vary": "Origin"}

    def _verify_bearer_token(self) -> bool:
        authorization_header = self.headers.get("Authorization")
        if not authorization_header or not authorization_header.startswith("Bearer "):
            return False
        provided_token = authorization_header[len("Bearer ") :]
        return hmac.compare_digest(
            provided_token, self.server.configuration.bearer_token
        )

    def _parse_content_length(self) -> int | None:
        raw_content_length = self.headers.get("Content-Length")
        if raw_content_length is None:
            return None
        try:
            content_length = int(raw_content_length)
        except ValueError:
            return None
        if content_length < 0:
            return None
        return content_length

    def _read_exact_body(self, expected_length: int) -> bytes | None:
        remaining = expected_length
        chunks: list[bytes] = []
        while remaining > 0:
            piece = self.rfile.read(remaining)
            if not piece:
                return None
            chunks.append(piece)
            remaining -= len(piece)
        return b"".join(chunks)

    def do_OPTIONS(self) -> None:
        origin_header = self._request_origin()
        if (
            origin_header is None
            or origin_header not in self.server.configuration.allowed_origins
        ):
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "origin_not_allowed"},
                {"Vary": "Origin"},
            )
            return

        requested_method = self.headers.get("Access-Control-Request-Method", "")
        if requested_method not in ("PUT", "POST"):
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "method_not_allowed"},
                {
                    "Access-Control-Allow-Origin": origin_header,
                    "Vary": "Origin, Access-Control-Request-Method",
                },
            )
            return

        self.send_response(HTTPStatus.NO_CONTENT.value)
        self.send_header("Access-Control-Allow-Origin", origin_header)
        self.send_header("Access-Control-Allow-Methods", "PUT, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header(
            "Vary",
            "Origin, Access-Control-Request-Method, Access-Control-Request-Headers, "
            "Access-Control-Request-Private-Network",
        )
        if (
            self.headers.get("Access-Control-Request-Private-Network", "").lower()
            == "true"
        ):
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_PUT(self) -> None:
        origin_allowed, cors_headers = self._evaluate_origin()
        if not origin_allowed:
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "origin_not_allowed"},
                cors_headers,
                close_connection=True,
            )
            return

        if not self._verify_bearer_token():
            headers = dict(cors_headers)
            headers["WWW-Authenticate"] = "Bearer"
            self._send_json_response(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized"},
                headers,
                close_connection=True,
            )
            return

        path_parts = self.path.split("?", 1)[0].strip("/").split("/")
        if len(path_parts) != 3 or path_parts[0] != "recordings":
            self._send_json_response(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found"},
                cors_headers,
                close_connection=True,
            )
            return

        recording_identifier = path_parts[1].lower()
        chunk_index_text = path_parts[2]
        if not UUID_PATTERN.match(recording_identifier) or len(chunk_index_text) > 5 or not CHUNK_INDEX_PATTERN.match(
            chunk_index_text
        ):
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_recording_or_chunk_index"},
                cors_headers,
                close_connection=True,
            )
            return

        content_length = self._parse_content_length()
        if content_length is None:
            self._send_json_response(
                HTTPStatus.LENGTH_REQUIRED,
                {"error": "content_length_required"},
                cors_headers,
                close_connection=True,
            )
            return

        if content_length > MAXIMUM_CHUNK_BYTES:
            # Windows resets sockets closed with unread request bytes. Drain bounded
            # overruns so a normal uploader can receive the rejection and resize.
            if content_length <= MAXIMUM_CHUNK_BYTES * 2:
                self._read_exact_body(content_length)
            self._send_json_response(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "chunk_too_large"},
                cors_headers,
                close_connection=True,
            )
            return

        if content_length == 0 or content_length % FLOAT32_BYTES_PER_SAMPLE != 0:
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_float32_payload_length"},
                cors_headers,
                close_connection=True,
            )
            return

        payload = self._read_exact_body(content_length)
        if payload is None:
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "incomplete_payload"},
                cors_headers,
            )
            return

        chunk_index = int(chunk_index_text)
        recording_directory = (
            self.server.configuration.root_directory / recording_identifier
        )
        chunks_directory = recording_directory / "chunks"
        chunk_path = chunks_directory / f"{chunk_index}.f32"
        ready_path = recording_directory / "ready.json"

        recording_lock = self.server.lock_registry.get_lock(recording_identifier)
        with recording_lock:
            if (recording_directory / "removal").exists():
                self._send_json_response(HTTPStatus.CONFLICT, {"error": "removed"}, cors_headers)
                return
            if ready_path.exists():
                self._send_json_response(
                    HTTPStatus.CONFLICT,
                    {"error": "recording_already_finished"},
                    cors_headers,
                )
                return

            incoming_digest = hashlib.sha256(payload).hexdigest()
            if chunk_path.exists():
                existing_digest = sha256_file(chunk_path)
                if hmac.compare_digest(existing_digest, incoming_digest):
                    self._send_json_response(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "index": chunk_index,
                            "duplicate": True,
                        },
                        cors_headers,
                    )
                    return
                self._send_json_response(
                    HTTPStatus.CONFLICT,
                    {"error": "chunk_conflict", "index": chunk_index},
                    cors_headers,
                )
                return

            write_bytes_atomically(chunk_path, payload)

        self._send_json_response(
            HTTPStatus.OK,
            {"status": "ok", "index": chunk_index, "duplicate": False},
            cors_headers,
        )

    def do_POST(self) -> None:
        origin_allowed, cors_headers = self._evaluate_origin()
        if not origin_allowed:
            self._send_json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "origin_not_allowed"},
                cors_headers,
                close_connection=True,
            )
            return

        if not self._verify_bearer_token():
            headers = dict(cors_headers)
            headers["WWW-Authenticate"] = "Bearer"
            self._send_json_response(
                HTTPStatus.UNAUTHORIZED,
                {"error": "unauthorized"},
                headers,
                close_connection=True,
            )
            return

        path_parts = self.path.split("?", 1)[0].strip("/").split("/")
        if (
            len(path_parts) != 3
            or path_parts[0] != "recordings"
            or path_parts[2] not in ("finish", "status", "retry", "discard")
        ):
            self._send_json_response(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found"},
                cors_headers,
                close_connection=True,
            )
            return

        recording_identifier = path_parts[1].lower()
        if not UUID_PATTERN.match(recording_identifier):
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_recording_identifier"},
                cors_headers,
                close_connection=True,
            )
            return

        content_length = self._parse_content_length()
        if content_length is None:
            self._send_json_response(
                HTTPStatus.LENGTH_REQUIRED,
                {"error": "content_length_required"},
                cors_headers,
                close_connection=True,
            )
            return

        if content_length > MAXIMUM_FINISH_BODY_BYTES:
            self._send_json_response(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "finish_body_too_large"},
                cors_headers,
                close_connection=True,
            )
            return

        raw_body = self._read_exact_body(content_length)
        if raw_body is None:
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "incomplete_payload"},
                cors_headers,
            )
            return

        try:
            finish_request = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_json"},
                cors_headers,
            )
            return

        if not isinstance(finish_request, dict):
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_finish_payload"},
                cors_headers,
            )
            return

        if path_parts[2] != "finish":
            directory = self.server.configuration.root_directory / recording_identifier
            with self.server.lock_registry.get_lock(recording_identifier):
                if path_parts[2] == "discard":
                    code, result = recording_removal.request_removal(
                        directory, finish_request.get("mode"), write_bytes_atomically)
                    self._send_json_response(HTTPStatus(code), result, cors_headers)
                    return
                if (directory / "removal").exists():
                    state = "removed" if recording_status.read_text_or_empty(directory / "removal") == "removed" else "removing"
                    self._send_json_response(HTTPStatus.OK, {"state": state}, cors_headers)
                    return
                if path_parts[2] == "retry":
                    recording_status.queue_failed_recording_again(directory)
                description = recording_status.describe_recording(
                    directory, self.server.configuration.database_path, finish_request
                )
            self._send_json_response(HTTPStatus.OK, description, cors_headers)
            return

        chunk_count = finish_request.get("count")
        thread_identifier = finish_request.get("threadId")
        project_identifier = finish_request.get("projectId")

        if (
            type(chunk_count) is not int
            or not 1 <= chunk_count <= 100000
            or (
                thread_identifier is not None
                and (not isinstance(thread_identifier, str) or not thread_identifier)
            )
            or not isinstance(project_identifier, str)
            or not project_identifier
            or "threadId" not in finish_request
        ):
            self._send_json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_finish_fields"},
                cors_headers,
            )
            return

        ready_payload = {
            "count": chunk_count,
            "threadId": thread_identifier,
            "projectId": project_identifier,
        }

        recording_directory = (
            self.server.configuration.root_directory / recording_identifier
        )
        chunks_directory = recording_directory / "chunks"
        wav_path = recording_directory / "audio.wav"
        ready_path = recording_directory / "ready.json"

        recording_lock = self.server.lock_registry.get_lock(recording_identifier)
        with recording_lock:
            if (recording_directory / "removal").exists():
                self._send_json_response(HTTPStatus.CONFLICT, {"error": "removed"}, cors_headers)
                return
            if ready_path.exists():
                existing_ready_payload = json.loads(
                    ready_path.read_text(encoding="utf-8")
                )
                if existing_ready_payload == ready_payload:
                    self._send_json_response(
                        HTTPStatus.OK,
                        existing_ready_payload,
                        cors_headers,
                    )
                    return
                self._send_json_response(
                    HTTPStatus.CONFLICT,
                    {"error": "finish_conflict"},
                    cors_headers,
                )
                return

            present_indices: set[int] = set()
            if chunks_directory.exists():
                for entry in chunks_directory.iterdir():
                    match = CHUNK_FILENAME_PATTERN.match(entry.name)
                    if match:
                        present_indices.add(int(match.group(1)))

            expected_indices = set(range(chunk_count))
            missing_indices = sorted(expected_indices - present_indices)
            if missing_indices:
                self._send_json_response(
                    HTTPStatus.CONFLICT,
                    {"error": "missing_chunks", "missing": missing_indices},
                    cors_headers,
                )
                return

            unexpected_indices = sorted(present_indices - expected_indices)
            if unexpected_indices:
                self._send_json_response(
                    HTTPStatus.CONFLICT,
                    {"error": "unexpected_chunks", "unexpected": unexpected_indices},
                    cors_headers,
                )
                return

            assemble_wav_from_chunks(chunks_directory, chunk_count, wav_path)
            write_bytes_atomically(
                ready_path,
                json.dumps(ready_payload, indent=2).encode("utf-8"),
            )
            shutil.rmtree(chunks_directory, ignore_errors=True)

        self._send_json_response(
            HTTPStatus.OK,
            ready_payload,
            cors_headers,
        )


def create_recording_server(
    configuration: ReceiverConfiguration,
) -> RecordingHTTPServer:
    configuration.root_directory.mkdir(parents=True, exist_ok=True)
    return RecordingHTTPServer((configuration.host, configuration.port), configuration)


def parse_command_line_arguments(
    argument_list: list[str] | None = None,
) -> ReceiverConfiguration:
    parser = argparse.ArgumentParser(
        description="Serve loopback HTTP receiver for chunked long audio recordings."
    )
    parser.add_argument("--host", required=True, help="Bind host address.")
    parser.add_argument("--port", required=True, type=int, help="Bind TCP port.")
    parser.add_argument(
        "--root", required=True, type=Path, help="Root directory for recordings."
    )
    parser.add_argument(
        "--token-file",
        required=True,
        type=Path,
        help="Path to file containing bearer token.",
    )
    parser.add_argument(
        "--origin",
        action="append",
        required=True,
        help="Exact allowed CORS origin (repeatable).",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path.home() / ".t3/userdata/statev2.sqlite",
        help="T3 database, read only, for chat and project names.",
    )
    parsed = parser.parse_args(argument_list)
    return ReceiverConfiguration(
        host=parsed.host,
        port=parsed.port,
        root_directory=parsed.root.resolve(),
        bearer_token=load_bearer_token(parsed.token_file),
        allowed_origins=validate_allowed_origins(parsed.origin),
        database_path=parsed.database.resolve(),
    )


def main(argument_list: list[str] | None = None) -> int:
    configuration = parse_command_line_arguments(argument_list)
    server = create_recording_server(configuration)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
