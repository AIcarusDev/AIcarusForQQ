"""Self-contained Python helper deployed automatically into InstaBox sandboxes.

Uploaded via InstaBox's native ``PUT /v1/machines/{id}/files`` endpoint into
``<remote_home>/.aicq/workspace-helper.py`` so that all workspace file ops,
async background commands, QQ file metadata checks, and browser loopback
tunnels maintain exact parity with the local WSL appliance contract.
"""

from __future__ import annotations

import hashlib

REMOTE_HELPER_REL_PATH = ".aicq/workspace-helper.py"

REMOTE_HELPER_SCRIPT = r'''#!/usr/bin/python3
"""AIcarus remote workspace helper for InstaBox sandboxes."""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import ipaddress
import json
import os
import posixpath
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


AGENT_HOME = "/home/agent"
WORKSPACE_ID = "default"
MAX_COMMAND_BYTES = 64 * 1024
MAX_STDIN_BYTES = 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_PAGE_BYTES = 64 * 1024
MAX_MODEL_CONTENT_CHARS = 2000
MAX_TEXT_BYTES = 1024 * 1024
MAX_READ_LINES = 2000
MAX_READ_CONTENT_CHARS = 5000
MAX_LIST_BYTES = 64 * 1024
TUNNEL_HANDSHAKE = b"AICQ-WORKSPACE-TUNNEL/1\n"
TERMINAL_STATUSES = {"completed", "timed_out", "stopped", "interrupted"}
CONTENT_TRUNCATION_MARKER = "...!![Content too long; truncated]!!..."
CONTENT_TRUNCATION_NOTE = (
    "The content is too long to be fully displayed; the complete content has been saved as a local file."
)
READ_CONTENT_TOO_LARGE_MESSAGE = (
    "Content too large: a single read cannot exceed 5,000 characters "
    "(excluding added line numbers). Retry with a smaller, more precise range "
    "using start_line and line_count."
)


class OperationError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def script_version() -> str:
    try:
        raw = Path(__file__).read_bytes()
    except OSError:
        return "unknown"
    return hashlib.sha256(raw).hexdigest()[:16]


def emit(value: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    sys.stdout.flush()


def encode_utf8(value: str, name: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise OperationError("invalid_argument", f"{name} must be valid UTF-8 text") from exc


def normalize_remote_home(raw: Any) -> str:
    text = str(raw or os.environ.get("HOME") or "/data/home").strip()
    if not text or not text.startswith("/") or "\x00" in text or "\\" in text:
        text = "/data/home"
    normalized = posixpath.normpath(text)
    return "/data/home" if normalized in {"", "/"} else normalized


def to_actual_path(value: Any, remote_home: str, *, name: str = "path") -> tuple[Path, str]:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise OperationError("invalid_argument", f"{name} must be a non-empty Linux path")
    if "\\" in value or re.match(r"^[A-Za-z]:", value):
        raise OperationError("invalid_argument", "Windows and host paths are not accepted")
    encode_utf8(value, name)
    logical = posixpath.normpath(value if value.startswith("/") else posixpath.join(AGENT_HOME, value))
    if logical == AGENT_HOME:
        actual_str = remote_home
    elif logical.startswith(AGENT_HOME + "/"):
        actual_str = posixpath.join(remote_home, logical[len(AGENT_HOME) + 1 :])
    else:
        actual_str = logical
    return Path(actual_str), logical


def to_logical_path(path: Path | str, remote_home: str) -> str:
    raw = str(path)
    candidates = [posixpath.normpath(remote_home)]
    try:
        resolved_home = str(Path(remote_home).resolve(strict=False))
        if resolved_home not in candidates:
            candidates.append(resolved_home)
    except OSError:
        pass
    for prefix in candidates:
        if raw == prefix:
            return AGENT_HOME
        if raw.startswith(prefix + "/"):
            return AGENT_HOME + raw[len(prefix) :]
    return raw


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def command_root(remote_home: str) -> Path:
    return Path(remote_home) / ".aicq" / "commands"


def command_dir(command_id: str, remote_home: str) -> Path:
    if not isinstance(command_id, str) or not re.fullmatch(r"[0-9a-f]{32}", command_id):
        raise OperationError("invalid_argument", "command_id must be a valid command id")
    return command_root(remote_home) / command_id


def pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def load_command(command_id: str, remote_home: str) -> dict[str, Any]:
    directory = command_dir(command_id, remote_home)
    meta_path = directory / "meta.json"
    try:
        record = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise OperationError("command_not_found", "command record was not found") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise OperationError("internal_error", "command record could not be read") from exc
    if not isinstance(record, dict):
        raise OperationError("internal_error", "command record is invalid")
    if record.get("status") == "running":
        worker_pid_path = directory / "worker.pid"
        if worker_pid_path.is_file():
            try:
                worker_pid = int(worker_pid_path.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                worker_pid = 0
            if worker_pid > 1 and not pid_alive(worker_pid):
                # Re-read meta.json in case worker wrote final status right before exiting.
                try:
                    fresh = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(fresh, dict) and fresh.get("status") in TERMINAL_STATUSES:
                        return fresh
                except (OSError, json.JSONDecodeError):
                    pass
                record.update(
                    {
                        "status": "stopped" if (directory / ".stop_requested").is_file() else "interrupted",
                        "exit_code": record.get("exit_code"),
                        "finished_at": record.get("finished_at") or utc_now(),
                    }
                )
                atomic_json(meta_path, record)
    return record


def public_command(record: dict[str, Any], remote_home: str) -> dict[str, Any]:
    truncated_marker = command_dir(str(record["command_id"]), remote_home) / "truncated"
    return {
        "command_id": record["command_id"],
        "workspace_id": record.get("workspace_id", WORKSPACE_ID),
        "status": record["status"],
        "cwd": record.get("cwd", AGENT_HOME),
        "exit_code": record.get("exit_code"),
        "started_at": record.get("started_at", ""),
        "finished_at": record.get("finished_at"),
        "timed_out": record.get("status") == "timed_out",
        "truncated": bool(record.get("truncated", False) or truncated_marker.is_file()),
    }


def _decode_page(raw: bytes, *, final: bool) -> tuple[str, int]:
    if not raw:
        return "", 0
    if final:
        return raw.decode("utf-8", errors="replace"), len(raw)
    end = len(raw)
    for _ in range(4):
        try:
            return raw[:end].decode("utf-8"), end
        except UnicodeDecodeError as exc:
            if exc.end == end and exc.reason == "unexpected end of data" and end > 0:
                end -= 1
                continue
            return raw[:end].decode("utf-8", errors="replace"), end
    return raw.decode("utf-8", errors="replace"), len(raw)


def _model_content_preview(content: str) -> str:
    if len(content) <= MAX_MODEL_CONTENT_CHARS:
        return content
    separator = f"\n{CONTENT_TRUNCATION_MARKER}\n"
    retained_chars = MAX_MODEL_CONTENT_CHARS - len(separator)
    head_chars = retained_chars // 2
    tail_chars = retained_chars - head_chars
    return content[:head_chars] + separator + content[-tail_chars:]


def command_page(record: dict[str, Any], cursor: int, remote_home: str) -> dict[str, Any]:
    cid = str(record["command_id"])
    output_path = command_dir(cid, remote_home) / "merged.bin"
    total = output_path.stat().st_size if output_path.exists() else 0
    if cursor < 0 or cursor > total:
        raise OperationError("invalid_argument", "cursor is outside the stored command output")
    if output_path.exists():
        with output_path.open("rb") as handle:
            handle.seek(cursor)
            raw = handle.read(MAX_PAGE_BYTES + 4)
    else:
        raw = b""
    bounded = raw[:MAX_PAGE_BYTES]
    final_page = cursor + len(bounded) >= total
    content, consumed = _decode_page(bounded, final=final_page)
    next_cursor = cursor + consumed
    result = public_command(record, remote_home)
    result.update(
        {
            "content": _model_content_preview(content),
            "cursor": next_cursor,
            "has_more": next_cursor < total,
        }
    )
    if len(content) > MAX_MODEL_CONTENT_CHARS:
        relative_path = PurePosixPath(".aicq") / "command-output" / cid / f"{cursor}-{next_cursor}.log"
        content_path = Path(remote_home).joinpath(*relative_path.parts)
        atomic_text(content_path, content)
        result["content_file"] = str(PurePosixPath(AGENT_HOME) / relative_path)
        result["content_chars"] = len(content)
        result["note"] = CONTENT_TRUNCATION_NOTE
    return result


def handle_bootstrap(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    Path(remote_home).mkdir(parents=True, exist_ok=True)
    (Path(remote_home) / ".aicq" / "commands").mkdir(parents=True, exist_ok=True)
    (Path(remote_home) / ".aicq" / "command-output").mkdir(parents=True, exist_ok=True)
    agent_home_linked = remote_home == AGENT_HOME
    if remote_home != AGENT_HOME:
        agent_path = Path(AGENT_HOME)
        try:
            if agent_path.is_symlink():
                if os.readlink(AGENT_HOME) == remote_home:
                    agent_home_linked = True
                else:
                    os.unlink(AGENT_HOME)
                    os.symlink(remote_home, AGENT_HOME)
                    agent_home_linked = True
            elif not os.path.lexists(AGENT_HOME):
                agent_path.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(remote_home, AGENT_HOME)
                agent_home_linked = True
        except OSError:
            if shutil.which("sudo"):
                try:
                    proc = subprocess.run(
                        [
                            "sudo",
                            "-n",
                            "sh",
                            "-c",
                            'mkdir -p "$(dirname "$2")" && if [ -L "$2" ] || [ ! -e "$2" ]; then ln -sfn "$1" "$2"; fi',
                            "_",
                            remote_home,
                            AGENT_HOME,
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                    )
                    if proc.returncode == 0 and os.path.islink(AGENT_HOME):
                        agent_home_linked = os.readlink(AGENT_HOME) == remote_home
                except (OSError, subprocess.SubprocessError):
                    pass
    return {
        "version": script_version(),
        "remote_home": remote_home,
        "agent_home_linked": agent_home_linked,
        "has_rg": shutil.which("rg") is not None,
    }


def handle_start_command(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    command = payload.get("command")
    stdin_text = payload.get("stdin", "")
    if not isinstance(command, str) or not command or "\x00" in command:
        raise OperationError("invalid_argument", "command must be a non-empty string")
    if len(encode_utf8(command, "command")) > MAX_COMMAND_BYTES:
        raise OperationError("invalid_argument", "command exceeds the 64 KiB limit")
    if not isinstance(stdin_text, str) or len(encode_utf8(stdin_text, "stdin")) > MAX_STDIN_BYTES:
        raise OperationError("invalid_argument", "stdin exceeds the 1 MiB limit")
    actual_cwd, logical_cwd = to_actual_path(payload.get("cwd", AGENT_HOME), remote_home, name="cwd")
    cid = uuid.uuid4().hex
    directory = command_dir(cid, remote_home)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "command.sh").write_text(command, encoding="utf-8")
    (directory / "stdin.bin").write_bytes(stdin_text.encode("utf-8"))
    for name in ("merged.bin", "stdout.bin", "stderr.bin"):
        (directory / name).touch()
    record = {
        "command_id": cid,
        "workspace_id": str(payload.get("workspace_id") or WORKSPACE_ID),
        "status": "running",
        "cwd": logical_cwd,
        "actual_cwd": str(actual_cwd),
        "exit_code": None,
        "started_at": utc_now(),
        "finished_at": None,
        "truncated": False,
    }
    atomic_json(directory / "meta.json", record)
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "_command_worker", cid, remote_home],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )
    (directory / "worker.pid").write_text(str(proc.pid), encoding="ascii")
    return public_command(record, remote_home)


def run_command_worker(command_id: str, remote_home: str) -> int:
    directory = command_dir(command_id, remote_home)
    meta_path = directory / "meta.json"
    record = json.loads(meta_path.read_text(encoding="utf-8"))
    (directory / "worker.pid").write_text(str(os.getpid()), encoding="ascii")
    actual_cwd = str(record.get("actual_cwd") or remote_home)
    lock = threading.Lock()
    state = {"total": 0, "truncated": False}

    def append_bytes(stream_name: str, chunk: bytes) -> None:
        if not chunk:
            return
        with lock:
            remaining = max(0, MAX_OUTPUT_BYTES - state["total"])
            stored = chunk[:remaining]
            if stored:
                with (directory / f"{stream_name}.bin").open("ab") as s_handle:
                    s_handle.write(stored)
                with (directory / "merged.bin").open("ab") as m_handle:
                    m_handle.write(stored)
                state["total"] += len(stored)
            if len(stored) < len(chunk):
                state["truncated"] = True
                (directory / "truncated").touch(exist_ok=True)

    def drain(stream: Any, name: str) -> None:
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                append_bytes(name, chunk)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    if not os.path.isdir(actual_cwd):
        append_bytes("stderr", f"computer cwd unavailable: {actual_cwd}\n".encode("utf-8", errors="replace"))
        record.update(
            {
                "status": "completed",
                "exit_code": 72,
                "finished_at": utc_now(),
                "truncated": state["truncated"],
            }
        )
        atomic_json(meta_path, record)
        return 0

    proc: subprocess.Popen[bytes] | None = None
    try:
        with (directory / "stdin.bin").open("rb") as stdin_handle:
            env = dict(os.environ)
            env.setdefault("HOME", remote_home)
            proc = subprocess.Popen(
                ["/bin/bash", str(directory / "command.sh")],
                cwd=actual_cwd,
                stdin=stdin_handle,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
            (directory / "pid").write_text(str(proc.pid), encoding="ascii")
        assert proc.stdout is not None and proc.stderr is not None
        t_out = threading.Thread(target=drain, args=(proc.stdout, "stdout"), daemon=True)
        t_err = threading.Thread(target=drain, args=(proc.stderr, "stderr"), daemon=True)
        t_out.start()
        t_err.start()
        returncode = proc.wait()
        t_out.join()
        t_err.join()
        status = "stopped" if (directory / ".stop_requested").is_file() else "completed"
        record.update(
            {
                "status": status,
                "exit_code": int(returncode),
                "finished_at": utc_now(),
                "truncated": state["truncated"],
            }
        )
    except Exception as exc:
        append_bytes("stderr", f"computer command could not start: {exc}\n".encode("utf-8", errors="replace"))
        record.update(
            {
                "status": "interrupted",
                "exit_code": None,
                "finished_at": utc_now(),
                "truncated": state["truncated"],
            }
        )
    finally:
        atomic_json(meta_path, record)
    return 0


def handle_poll_command(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    cid = str(payload.get("command_id") or "")
    try:
        cursor = int(payload.get("cursor", 0))
    except (TypeError, ValueError) as exc:
        raise OperationError("invalid_argument", "cursor must be an integer") from exc
    record = load_command(cid, remote_home)
    return command_page(record, cursor, remote_home)


def handle_wait_command(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    cid = str(payload.get("command_id") or "")
    timeout = float(payload.get("timeout", 20.0) or 20.0)
    timeout = max(0.05, min(25.0, timeout))
    deadline = time.monotonic() + timeout
    record = load_command(cid, remote_home)
    while record.get("status") not in TERMINAL_STATUSES and time.monotonic() < deadline:
        time.sleep(0.15)
        record = load_command(cid, remote_home)
    return public_command(record, remote_home)


def handle_stop_command(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    cid = str(payload.get("command_id") or "")
    directory = command_dir(cid, remote_home)
    record = load_command(cid, remote_home)
    if record.get("status") in TERMINAL_STATUSES:
        return public_command(record, remote_home)
    (directory / ".stop_requested").touch(exist_ok=True)
    pid_path = directory / "pid"
    pid = 0
    for _ in range(20):
        if pid_path.is_file():
            try:
                pid = int(pid_path.read_text(encoding="ascii").strip())
                if pid > 1:
                    break
            except (OSError, ValueError):
                pass
        time.sleep(0.05)
    if pid > 1:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            record = load_command(cid, remote_home)
            if record.get("status") in TERMINAL_STATUSES:
                return public_command(record, remote_home)
            if not pid_alive(pid):
                break
            time.sleep(0.1)
        if pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        record = load_command(cid, remote_home)
        if record.get("status") in TERMINAL_STATUSES:
            return public_command(record, remote_home)
        time.sleep(0.08)
    record = load_command(cid, remote_home)
    if record.get("status") not in TERMINAL_STATUSES:
        record.update({"status": "stopped", "finished_at": utc_now()})
        atomic_json(directory / "meta.json", record)
    return public_command(record, remote_home)


# ── File operations (parity with image/file-ops.py) ─────────────────────────


def raw_text(path: Path) -> tuple[bytes, str, bool, str]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise OperationError("path_error", f"file could not be read: {exc}") from exc
    bom = raw.startswith(b"\xef\xbb\xbf")
    body = raw[3:] if bom else raw
    if b"\x00" in body:
        raise OperationError("binary_file", "file contains NUL bytes and is not treated as text")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OperationError("binary_file", "file is not valid UTF-8 text") from exc
    newline = "\r\n" if text.count("\r\n") > text.replace("\r\n", "").count("\n") else "\n"
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return raw, normalized, bom, newline


def revision(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def atomic_write(
    path: Path,
    raw: bytes,
    *,
    create_parents: bool = False,
    expected_revision: str | None = None,
    must_not_exist: bool = False,
) -> None:
    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    if not path.parent.is_dir():
        raise OperationError("path_error", "parent directory does not exist")
    previous = None
    try:
        previous = path.stat()
    except FileNotFoundError:
        pass
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        if previous is not None:
            os.fchmod(descriptor, previous.st_mode & 0o7777)
            try:
                os.fchown(descriptor, previous.st_uid, previous.st_gid)
            except PermissionError:
                pass
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if expected_revision is not None:
            try:
                current = path.read_bytes()
            except FileNotFoundError as exc:
                raise OperationError("stale_file", "file changed since it was read; read it again") from exc
            if revision(current) != expected_revision:
                raise OperationError("stale_file", "file changed since it was read; read it again")
        if must_not_exist:
            try:
                os.link(temp_name, path)
            except FileExistsError as exc:
                raise OperationError("stale_file", "file was created concurrently; read it before overwriting") from exc
            os.unlink(temp_name)
        else:
            os.replace(temp_name, path)
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def line_count(text: str) -> int:
    return 0 if not text else len(text.splitlines())


def file_read(params: dict[str, Any], remote_home: str) -> dict[str, Any]:
    path, _ = to_actual_path(params.get("path"), remote_home)
    resolved = path.resolve(strict=False)
    start = int(params.get("start_line", 1))
    count = int(params.get("line_count", MAX_READ_LINES))
    if start < 1 or count < 1 or count > MAX_READ_LINES:
        raise OperationError("invalid_argument", "start_line must be >= 1 and line_count must be in 1..2000")
    raw, text, _, _ = raw_text(resolved)
    lines = text.splitlines()
    total = len(lines)
    first_index = start - 1
    end_limit = min(total, first_index + count)
    selected_lines = lines[first_index:end_limit]
    if len("\n".join(selected_lines)) > MAX_READ_CONTENT_CHARS:
        raise OperationError("content_too_large", READ_CONTENT_TOO_LARGE_MESSAGE)
    selected = [f"{line_number}\t{line}" for line_number, line in enumerate(selected_lines, start=start)]
    index = first_index + len(selected_lines)
    end_line = index if selected else min(total, start - 1)
    has_more = index < total
    return {
        "path": to_logical_path(resolved, remote_home),
        "content": "\n".join(selected),
        "revision": revision(raw),
        "start_line": start,
        "end_line": end_line,
        "total_lines": total,
        "has_more": has_more,
        "next_line": index + 1 if has_more else None,
        "truncated_lines": [],
    }


def file_edit(params: dict[str, Any], remote_home: str) -> dict[str, Any]:
    path, _ = to_actual_path(params.get("path"), remote_home)
    resolved = path.resolve(strict=False)
    raw, text, bom, newline = raw_text(resolved)
    expected = str(params.get("expected_revision") or "")
    if not expected:
        raise OperationError("file_not_read", "read the file before editing it")
    if revision(raw) != expected:
        raise OperationError("stale_file", "file changed since it was read; read it again")
    edits = params.get("edits")
    if not isinstance(edits, list) or not edits:
        raise OperationError("invalid_argument", "edits must not be empty")
    working = text
    replacements = 0
    for item in edits:
        if not isinstance(item, dict):
            raise OperationError("invalid_argument", "each edit must be an object")
        old = item.get("old_text")
        new = item.get("new_text")
        if not isinstance(old, str) or not old:
            raise OperationError("invalid_argument", "old_text must be non-empty")
        if not isinstance(new, str):
            raise OperationError("invalid_argument", "new_text must be a string")
        if "\x00" in old or "\x00" in new:
            raise OperationError("invalid_argument", "edit text must not contain NUL")
        old = old.replace("\r\n", "\n").replace("\r", "\n")
        new = new.replace("\r\n", "\n").replace("\r", "\n")
        matches = working.count(old)
        if item.get("replace_all"):
            if matches < 1:
                raise OperationError("ambiguous_edit", "old_text was not found")
            working = working.replace(old, new)
            replacements += matches
        else:
            if matches != 1:
                raise OperationError("ambiguous_edit", f"old_text must match exactly once; found {matches}")
            working = working.replace(old, new, 1)
            replacements += 1
    encoded_body = encode_utf8(working.replace("\n", newline), "edited content")
    encoded = (b"\xef\xbb\xbf" if bom else b"") + encoded_body
    if len(encoded) > MAX_TEXT_BYTES:
        raise OperationError("invalid_argument", "edited file exceeds the 1 MiB limit")
    atomic_write(resolved, encoded, expected_revision=expected)
    return {
        "path": to_logical_path(resolved, remote_home),
        "revision": revision(encoded),
        "replacements": replacements,
        "size_bytes": len(encoded),
        "total_lines": line_count(working),
    }


def file_write(params: dict[str, Any], remote_home: str) -> dict[str, Any]:
    path, _ = to_actual_path(params.get("path"), remote_home)
    resolved = path.resolve(strict=False)
    content = params.get("content")
    if not isinstance(content, str):
        raise OperationError("invalid_argument", "content must be UTF-8 text")
    encoded = encode_utf8(content, "content")
    if len(encoded) > MAX_TEXT_BYTES:
        raise OperationError("invalid_argument", "content exceeds the 1 MiB limit")
    if "\x00" in content:
        raise OperationError("invalid_argument", "content must not contain NUL")
    exists = resolved.exists()
    expected = params.get("expected_revision")
    if exists:
        if not isinstance(expected, str) or not expected:
            raise OperationError("file_not_read", "read the complete file before overwriting it")
        current = resolved.read_bytes()
        if revision(current) != expected:
            raise OperationError("stale_file", "file changed since it was read; read it again")
    elif expected:
        raise OperationError("stale_file", "file no longer exists at the revision that was read")
    atomic_write(
        resolved,
        encoded,
        create_parents=bool(params.get("create_parents", False)),
        expected_revision=str(expected) if exists else None,
        must_not_exist=not exists,
    )
    return {
        "path": to_logical_path(resolved, remote_home),
        "revision": revision(encoded),
        "created": not exists,
        "size_bytes": len(encoded),
        "total_lines": line_count(content.replace("\r\n", "\n").replace("\r", "\n")),
    }


def paginate(lines: list[str], offset: int, limit: int, logical_root: str) -> dict[str, Any]:
    page = lines[:limit]
    selected: list[str] = []
    used = 0
    truncated = False
    for line in page:
        encoded_line = encode_utf8(line, "search result")
        size = len(encoded_line) + 1
        if selected and used + size > MAX_LIST_BYTES:
            truncated = True
            break
        if not selected and size > MAX_LIST_BYTES:
            suffix = "… [line truncated]"
            budget = max(0, MAX_LIST_BYTES - len(suffix.encode("utf-8")))
            line = encoded_line[:budget].decode("utf-8", errors="ignore") + suffix
            size = len(line.encode("utf-8"))
            truncated = True
        selected.append(line)
        used += size
    consumed = len(selected)
    next_offset = offset + consumed
    has_more = consumed < len(lines)
    return {
        "path": logical_root,
        "content": "\n".join(selected),
        "count": consumed,
        "offset": offset,
        "next_offset": next_offset if has_more else None,
        "has_more": has_more,
        "truncated": truncated,
    }


def run_rg(argv: list[str], *, skip_lines: int, max_lines: int) -> list[str]:
    lines: list[str] = []
    limited = False
    with tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=stderr_file)
        assert process.stdout is not None
        try:
            seen = 0
            for raw_line in process.stdout:
                if seen < skip_lines:
                    seen += 1
                    continue
                lines.append(raw_line.rstrip(b"\r\n").decode("utf-8", errors="replace"))
                if len(lines) >= max_lines:
                    limited = True
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                    break
            try:
                returncode = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait(timeout=5)
        finally:
            process.stdout.close()
        if not limited and returncode not in {0, 1}:
            stderr_file.seek(0)
            message = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise OperationError("path_error", message or "ripgrep failed")
    return lines


def _match_glob(rel_posix: str, name: str, pattern: str) -> bool:
    pat = pattern.lstrip("./")
    if "/" not in pat:
        return fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat)
    if pat.startswith("**/"):
        tail = pat[3:]
        if fnmatch.fnmatch(rel_posix, tail) or fnmatch.fnmatch(name, tail):
            return True
    return fnmatch.fnmatch(rel_posix, pat)


def _walk_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    if not root.exists():
        raise OperationError("path_error", f"path does not exist: {root}")
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for filename in sorted(filenames):
            found.append(Path(dirpath) / filename)
    return found


def file_find(params: dict[str, Any], remote_home: str) -> dict[str, Any]:
    path, _ = to_actual_path(params.get("path", AGENT_HOME), remote_home)
    root = path.resolve(strict=False)
    pattern = params.get("pattern")
    offset = int(params.get("offset", 0))
    limit = int(params.get("limit", 100))
    if not isinstance(pattern, str) or not pattern or "\x00" in pattern or offset < 0 or not 1 <= limit <= 500:
        raise OperationError("invalid_argument", "invalid pattern, offset, or limit")
    encode_utf8(pattern, "pattern")
    if shutil.which("rg"):
        lines = run_rg(
            ["rg", "--files", "--hidden", "--sort", "path", "--glob", "!.git/**", "--glob", pattern, str(root)],
            skip_lines=offset,
            max_lines=limit + 1,
        )
        mapped = sorted(to_logical_path(Path(line).resolve(strict=False), remote_home) for line in lines)
    else:
        matched: list[str] = []
        for candidate in _walk_files(root):
            try:
                rel = candidate.relative_to(root).as_posix()
            except ValueError:
                rel = candidate.name
            if _match_glob(rel, candidate.name, pattern):
                matched.append(to_logical_path(candidate.resolve(strict=False), remote_home))
        matched.sort()
        mapped = matched[offset : offset + limit + 1]
    return paginate(mapped, offset, limit, to_logical_path(root, remote_home))


def _rewrite_search_line(line: str, remote_home: str) -> str:
    resolved_home = str(Path(remote_home).resolve(strict=False))
    for prefix in (remote_home, resolved_home):
        if line == prefix:
            return AGENT_HOME
        if line.startswith(prefix + "/"):
            return AGENT_HOME + line[len(prefix) :]
        if line.startswith(prefix + ":") or line.startswith(prefix + "-"):
            return AGENT_HOME + line[len(prefix) :]
    return line


def file_search(params: dict[str, Any], remote_home: str) -> dict[str, Any]:
    path, _ = to_actual_path(params.get("path", AGENT_HOME), remote_home)
    root = path.resolve(strict=False)
    pattern = params.get("pattern")
    mode = str(params.get("mode", "content"))
    offset = int(params.get("offset", 0))
    limit = int(params.get("limit", 250))
    before = int(params.get("context_before", 0))
    after = int(params.get("context_after", 0))
    if not isinstance(pattern, str) or not pattern or "\x00" in pattern or mode not in {"content", "files_with_matches", "count"}:
        raise OperationError("invalid_argument", "invalid search pattern or mode")
    encode_utf8(pattern, "pattern")
    if offset < 0 or not 1 <= limit <= 1000 or not 0 <= before <= 20 or not 0 <= after <= 20:
        raise OperationError("invalid_argument", "invalid search pagination or context")
    glob = params.get("glob")
    if isinstance(glob, str) and glob:
        if "\x00" in glob:
            raise OperationError("invalid_argument", "glob must not contain NUL")
        encode_utf8(glob, "glob")
    if shutil.which("rg"):
        argv = ["rg", "--hidden", "--sort", "path", "--glob", "!.git/**"]
        if params.get("literal"):
            argv.append("--fixed-strings")
        if params.get("case_sensitive"):
            argv.append("--case-sensitive")
        else:
            argv.append("--ignore-case")
        if params.get("multiline"):
            argv.append("--multiline")
        if isinstance(glob, str) and glob:
            argv.extend(["--glob", glob])
        if mode == "files_with_matches":
            argv.append("--files-with-matches")
        elif mode == "count":
            argv.append("--count")
        else:
            argv.extend(["--no-heading", "--line-number", "--max-columns", "2000", "--max-columns-preview"])
            if before:
                argv.extend(["--before-context", str(before)])
            if after:
                argv.extend(["--after-context", str(after)])
        argv.extend(["--", pattern, str(root)])
        lines = [_rewrite_search_line(line, remote_home) for line in run_rg(argv, skip_lines=offset, max_lines=limit + 1)]
        return paginate(lines, offset, limit, to_logical_path(root, remote_home))

    # Pure-Python fallback when ripgrep is not installed
    flags = 0 if params.get("case_sensitive") else re.IGNORECASE
    if params.get("multiline"):
        flags |= re.MULTILINE | re.DOTALL
    try:
        regex = re.compile(re.escape(pattern) if params.get("literal") else pattern, flags)
    except re.error as exc:
        raise OperationError("invalid_argument", f"invalid regex: {exc}") from exc

    results: list[str] = []
    for candidate in _walk_files(root):
        if isinstance(glob, str) and glob:
            try:
                rel = candidate.relative_to(root).as_posix()
            except ValueError:
                rel = candidate.name
            if not _match_glob(rel, candidate.name, glob):
                continue
        try:
            raw = candidate.read_bytes()
            if b"\x00" in raw:
                continue
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        logical_file = to_logical_path(candidate.resolve(strict=False), remote_home)
        if mode == "files_with_matches":
            if regex.search(text):
                results.append(logical_file)
            continue
        text_lines = text.splitlines()
        matched_indices = [idx for idx, ln in enumerate(text_lines) if regex.search(ln)]
        if not matched_indices:
            continue
        if mode == "count":
            results.append(f"{logical_file}:{len(matched_indices)}")
            continue
        emitted: set[int] = set()
        for idx in matched_indices:
            lo = max(0, idx - before)
            hi = min(len(text_lines) - 1, idx + after)
            for cur in range(lo, hi + 1):
                if cur in emitted:
                    continue
                emitted.add(cur)
                sep = ":" if cur == idx else "-"
                results.append(f"{logical_file}{sep}{cur + 1}{sep}{text_lines[cur][:2000]}")
    return paginate(results[offset : offset + limit + 1], offset, limit, to_logical_path(root, remote_home))


def handle_file_op(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    op = str(payload.get("operation") or "")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    handlers = {
        "read_file": file_read,
        "edit_file": file_edit,
        "write_file": file_write,
        "find_files": file_find,
        "search": file_search,
    }
    handler = handlers.get(op)
    if handler is None:
        raise OperationError("invalid_argument", f"unknown file operation: {op}")
    return handler(params, remote_home)


# ── QQ file metadata operations (symlink-safe O_NOFOLLOW) ───────────────────


def handle_qq_file_op(payload: dict[str, Any]) -> dict[str, Any]:
    remote_home = normalize_remote_home(payload.get("remote_home"))
    action = payload.get("action")
    raw_parts = payload.get("parts")
    if not isinstance(raw_parts, list) or any(
        not isinstance(part, str) or not part or part in {".", ".."} or "/" in part or "\x00" in part
        for part in raw_parts
    ):
        return {"ok": False, "code": "invalid_path", "message": "invalid Agent-home-relative path"}

    def open_dir(relative: list[str]) -> int:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(remote_home, flags)
        try:
            for part in relative:
                next_fd = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            return fd
        except Exception:
            os.close(fd)
            raise

    try:
        if action == "free":
            info = os.statvfs(remote_home)
            return {"ok": True, "free_bytes": info.f_bavail * info.f_frsize}
        if action == "stat":
            if not raw_parts:
                return {"ok": False, "code": "not_regular", "message": "path is not a regular file"}
            parent = open_dir(raw_parts[:-1])
            try:
                info = os.stat(raw_parts[-1], dir_fd=parent, follow_symlinks=False)
                kind = (
                    "regular"
                    if stat.S_ISREG(info.st_mode)
                    else ("symlink" if stat.S_ISLNK(info.st_mode) else ("directory" if stat.S_ISDIR(info.st_mode) else "other"))
                )
                return {"ok": True, "kind": kind, "size_bytes": info.st_size, "modified_ns": info.st_mtime_ns}
            finally:
                os.close(parent)
        if action == "delete":
            if not raw_parts:
                return {"ok": False, "code": "not_regular", "message": "path is not a regular file"}
            parent = open_dir(raw_parts[:-1])
            try:
                info = os.stat(raw_parts[-1], dir_fd=parent, follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    return {"ok": False, "code": "symlink", "message": "path is a symbolic link"}
                if stat.S_ISDIR(info.st_mode):
                    return {"ok": False, "code": "directory", "message": "path is a directory"}
                if not stat.S_ISREG(info.st_mode):
                    return {"ok": False, "code": "not_regular", "message": "path is not a regular file"}
                os.unlink(raw_parts[-1], dir_fd=parent)
                os.fsync(parent)
                return {"ok": True, "size_bytes": info.st_size}
            finally:
                os.close(parent)
        if action in {"list", "cleanup_temps"}:
            base = open_dir(raw_parts)
            rows = []
            removed = 0
            stack = [(base, [])]
            while stack:
                directory, prefix = stack.pop()
                try:
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            name = entry.name
                            if name.startswith(".aicq-qq-file-"):
                                if action == "cleanup_temps" and entry.is_file(follow_symlinks=False):
                                    try:
                                        os.unlink(name, dir_fd=directory)
                                        removed += 1
                                    except OSError:
                                        pass
                                continue
                            child = prefix + [name]
                            if entry.is_symlink():
                                continue
                            if entry.is_file(follow_symlinks=False):
                                info = entry.stat(follow_symlinks=False)
                                rows.append({"parts": child, "size_bytes": info.st_size, "modified_ns": info.st_mtime_ns})
                            elif entry.is_dir(follow_symlinks=False):
                                try:
                                    child_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                                except OSError:
                                    continue
                                stack.append((child_fd, child))
                finally:
                    os.close(directory)
            if action == "cleanup_temps":
                return {"ok": True, "removed": removed}
            return {"ok": True, "files": rows}
        return {"ok": False, "code": "invalid_action", "message": "unsupported file operation"}
    except FileNotFoundError:
        return {"ok": False, "code": "not_found", "message": "file or parent directory does not exist"}
    except PermissionError:
        return {"ok": False, "code": "permission_denied", "message": "permission denied"}
    except OSError as exc:
        return {"ok": False, "code": "filesystem_error", "message": str(exc)}


# ── Browser loopback TCP tunnel (parity with image/browser-connect.py) ──────


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise BrokenPipeError("browser tunnel output closed")
        view = view[written:]


def run_browser_connect(args: list[str]) -> int:
    if len(args) != 2:
        print("browser connector requires a loopback host and port", file=sys.stderr, flush=True)
        return 64
    host = args[0].strip().rstrip(".").casefold()
    try:
        if host in {"localhost", "localhost.localdomain", "ip6-localhost", "loopback"} or host.endswith(".localhost"):
            host = "127.0.0.1"
        else:
            literal = ipaddress.ip_address(host)
            if not literal.is_loopback:
                raise ValueError("browser connector target must be loopback")
            host = str(literal)
        port = int(args[1])
        if port < 1 or port > 65535:
            raise ValueError("browser connector port must be within 1..65535")
        connection = socket.create_connection((host, port), timeout=10.0)
    except (OSError, ValueError) as exc:
        print(f"Agent localhost connection failed: {exc}", file=sys.stderr, flush=True)
        return 69

    connection.settimeout(None)
    _write_all(sys.stdout.fileno(), TUNNEL_HANDSHAKE)

    def forward_input() -> None:
        try:
            while True:
                chunk = os.read(sys.stdin.fileno(), 65536)
                if not chunk:
                    break
                connection.sendall(chunk)
        except (BrokenPipeError, ConnectionError, OSError):
            pass
        finally:
            try:
                connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    worker = threading.Thread(target=forward_input, name="browser-tunnel-input", daemon=True)
    worker.start()
    try:
        while True:
            chunk = connection.recv(65536)
            if not chunk:
                break
            _write_all(sys.stdout.fileno(), chunk)
    except (BrokenPipeError, ConnectionError, OSError):
        pass
    finally:
        connection.close()
        worker.join(timeout=1.0)
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        emit({"ok": False, "error": {"code": "invalid_argument", "message": "missing helper subcommand"}})
        return 0
    subcommand = sys.argv[1]
    if subcommand == "version":
        emit({"ok": True, "result": {"version": script_version()}})
        return 0
    if subcommand == "_command_worker":
        if len(sys.argv) != 4:
            return 64
        return run_command_worker(sys.argv[2], sys.argv[3])
    if subcommand == "browser_connect":
        return run_browser_connect(sys.argv[2:])

    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            raise OperationError("invalid_argument", "request must be a JSON object")
        if subcommand == "bootstrap":
            emit({"ok": True, "result": handle_bootstrap(payload)})
        elif subcommand == "file_op":
            emit({"ok": True, "result": handle_file_op(payload)})
        elif subcommand == "start_command":
            emit({"ok": True, "result": handle_start_command(payload)})
        elif subcommand == "poll_command":
            emit({"ok": True, "result": handle_poll_command(payload)})
        elif subcommand == "wait_command":
            emit({"ok": True, "result": handle_wait_command(payload)})
        elif subcommand == "stop_command":
            emit({"ok": True, "result": handle_stop_command(payload)})
        elif subcommand == "qq_file_op":
            emit(handle_qq_file_op(payload))
        else:
            raise OperationError("invalid_argument", f"unknown helper subcommand: {subcommand}")
    except OperationError as exc:
        emit({"ok": False, "error": {"code": exc.code, "message": exc.message, "details": exc.details}})
    except Exception as exc:
        emit({"ok": False, "error": {"code": "internal_error", "message": str(exc)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

REMOTE_HELPER_VERSION = hashlib.sha256(REMOTE_HELPER_SCRIPT.encode("utf-8")).hexdigest()[:16]

__all__ = [
    "REMOTE_HELPER_REL_PATH",
    "REMOTE_HELPER_SCRIPT",
    "REMOTE_HELPER_VERSION",
]
