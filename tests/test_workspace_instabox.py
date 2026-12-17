from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from quart import Quart

import app_state
from browser.gateway import BrowserNetworkError, InstaBoxProcessTunnel, WORKSPACE_HANDSHAKE
from web import routes_workspace
from workspace import (
    InstaBoxConfig,
    InstaBoxWorkspaceBackend,
    PROTOCOL_VERSION,
    WorkspaceError,
    WorkspaceErrorCode,
    WorkspaceProvisionConfig,
    WorkspaceService,
    create_workspace_backend,
)
from workspace.config import normalize_workspace_config_inplace
from workspace.control import WorkspaceControlPlane, detect_workspace_presence
from workspace.instabox_backend import BrowserTunnelCredentials
from workspace.instabox_helper import REMOTE_HELPER_SCRIPT, REMOTE_HELPER_VERSION


@pytest.fixture(autouse=True)
def isolate_from_live_control_lock(monkeypatch) -> None:
    monkeypatch.setattr("workspace.control.workspace_control_busy", lambda: False)


# ── 1. Config & backward compatibility ──────────────────────────────────────


def test_instabox_config_validation_and_public_masking() -> None:
    root = {
        "workspace": {
            "enabled": True,
            "backend": "instabox",
            "instabox": {
                "api_base_url": "https://api.instabox.sh/",
                "machine_id": "dev-box",
                "remote_home": "/data/home/",
                "idle_suspend_minutes": 12,
                "keepalive_interval_seconds": 180,
                "max_run_guard_minutes": 8,
                "browser_tunnel_enabled": True,
            },
        }
    }
    env = {"INSTABOX_API_KEY": "ibk_1234567890abcdef1234567890abcdef"}
    cfg = WorkspaceProvisionConfig.from_root_config(root, environ=env)
    assert cfg.backend == "instabox"
    assert cfg.instabox.api_base_url == "https://api.instabox.sh"
    assert cfg.instabox.machine_id == "dev-box"
    assert cfg.instabox.remote_home == "/data/home"
    assert cfg.instabox.idle_suspend_minutes == 12
    assert cfg.instabox.keepalive_interval_seconds == 180
    assert cfg.instabox.max_run_guard_minutes == 8

    # Raw secret must NEVER appear in config dict or public dict
    persisted = cfg.to_config_dict()
    assert persisted["backend"] == "instabox"
    assert "api_key" not in persisted["instabox"]
    assert "ibk_" not in json.dumps(persisted)

    public = cfg.to_public_dict(environ=env)
    assert public["backend"] == "instabox"
    assert public["instabox"]["api_key_configured"] is True
    assert public["instabox"]["api_key_masked"].startswith("ibk_")
    assert "1234567890abcdef" not in public["instabox"]["api_key_masked"]

    with pytest.raises(ValueError):
        InstaBoxConfig.from_mapping({"remote_home": "relative/path"})
    with pytest.raises(ValueError):
        InstaBoxConfig.from_mapping({"keepalive_interval_seconds": 10})
    with pytest.raises(ValueError):
        InstaBoxConfig.from_mapping({"api_base_url": "ftp://example.com"})


def test_wsl_default_config_keeps_legacy_shape() -> None:
    root = {"workspace": {"enabled": False, "install_root": "E:\\Aic_forQ\\wsl"}}
    normalize_workspace_config_inplace(root, environ={})
    assert "backend" not in root["workspace"]
    assert "instabox" not in root["workspace"]


def test_create_workspace_backend_factory() -> None:
    ib = create_workspace_backend(
        {"workspace": {"enabled": True, "backend": "instabox", "instabox": {"machine_id": "m_1"}}},
        environ={"INSTABOX_API_KEY": "ibk_test"},
    )
    assert isinstance(ib, InstaBoxWorkspaceBackend)
    assert ib.config.machine_id == "m_1"


# ── 2. Remote helper script direct verification ──────────────────────────────


def _load_helper_module(tmp_path: Path):
    helper_file = tmp_path / "workspace-helper.py"
    helper_file.write_text(REMOTE_HELPER_SCRIPT, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("aicq_instabox_helper_test", helper_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_remote_helper_file_ops_and_path_mapping(tmp_path: Path) -> None:
    compile(REMOTE_HELPER_SCRIPT, "workspace-helper.py", "exec")
    mod = _load_helper_module(tmp_path)
    remote_home = str((tmp_path / "data_home").resolve()).replace("\\", "/")
    Path(remote_home).mkdir(parents=True, exist_ok=True)

    # Monkeypatch posixpath/to_actual_path only for Windows drive-letter test environment:
    # on Linux (InstaBox), remote_home starts with "/". Here test logical rewrite helpers directly.
    assert mod.to_logical_path("/data/home/notes/a.txt", "/data/home") == "/home/agent/notes/a.txt"
    assert mod.to_logical_path("/data/home", "/data/home") == "/home/agent"
    assert mod.to_logical_path("/etc/hosts", "/data/home") == "/etc/hosts"
    actual, logical = mod.to_actual_path("/home/agent/sub/f.py", "/data/home")
    assert actual.as_posix() == "/data/home/sub/f.py"
    assert logical == "/home/agent/sub/f.py"
    rel_actual, rel_logical = mod.to_actual_path("sub/f.py", "/data/home")
    assert rel_actual.as_posix() == "/data/home/sub/f.py"
    assert rel_logical == "/home/agent/sub/f.py"

    # Test read/write/edit/paginate logic directly using temp path
    target_file = tmp_path / "sample.txt"
    mod.atomic_write(target_file, b"hello\r\nworld\r\n", create_parents=True)
    raw, norm, bom, nl = mod.raw_text(target_file)
    assert not bom
    assert nl == "\r\n"
    assert norm == "hello\nworld\n"
    assert mod.line_count(norm) == 2

    # Command preview truncation parity
    long_text = "x" * 2500
    preview = mod._model_content_preview(long_text)
    assert len(preview) <= mod.MAX_MODEL_CONTENT_CHARS
    assert mod.CONTENT_TRUNCATION_MARKER in preview


# ── 3. Native InstaBox REST backend (MockTransport) ─────────────────────────


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class MockInstaBoxServer:
    """In-memory mock of InstaBox v1 REST API."""

    def __init__(self) -> None:
        self.machine_id = "m_abc123"
        self.machine_name = "my-agent-box"
        self.state = "suspended"
        self.runtime_ready = False
        self.free = True
        self.max_run_minutes: int | None = 120
        self.run_started_at: str | None = None
        self.cooldown_until: str | None = None
        self.files: dict[str, bytes] = {}
        self.leases: dict[str, int] = {}
        self.requests: list[tuple[str, str]] = []
        self.operations: dict[str, dict[str, Any]] = {}
        self.helper_version = ""
        self.commands: dict[str, dict[str, Any]] = {}
        self.wait_polls_before_complete = 0

    def machine_doc(self) -> dict[str, Any]:
        return {
            "id": self.machine_id,
            "name": self.machine_name,
            "state": self.state,
            "free": self.free,
            "guestUser": "user",
            "maxRunMinutes": self.max_run_minutes,
            "runStartedAt": self.run_started_at,
            "cooldownUntil": self.cooldown_until,
            "autoSuspendAfterSeconds": 1800,
            "template": {"slug": "agent-browser"},
            "spec": {"vcpus": 4, "memMiB": 8192, "dataDiskGiB": 40},
            "runtime": {"ready": self.runtime_ready},
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        self.requests.append((method, path))

        if request.headers.get("X-API-Key") != "ibk_valid_test_key":
            return httpx.Response(401, json={"error": {"code": "invalid_key", "message": "bad key"}})

        if method == "GET" and path == "/v1/machines":
            return httpx.Response(200, json={"machines": [self.machine_doc()]})

        if method == "GET" and path == f"/v1/machines/{self.machine_id}":
            return httpx.Response(200, json=self.machine_doc())

        if method == "GET" and path == f"/v1/machines/{self.machine_name}":
            return httpx.Response(404, json={"error": {"code": "not_found", "message": "use id"}})

        if method == "POST" and path == f"/v1/machines/{self.machine_id}/resume":
            assert request.headers.get("Idempotency-Key"), "resume requires Idempotency-Key"
            if self.cooldown_until:
                return httpx.Response(
                    409,
                    json={"error": {"code": "machine_cooldown", "message": "in cooldown", "retryAfterSeconds": 420}},
                )
            self.state = "running"
            self.runtime_ready = True
            self.run_started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            op_id = "op_resume_1"
            self.operations[op_id] = {"id": op_id, "state": "succeeded", "machine": self.machine_doc()}
            return httpx.Response(202, json={"id": op_id, "state": "pending"})

        if method == "POST" and path == f"/v1/machines/{self.machine_id}/suspend":
            assert request.headers.get("Idempotency-Key"), "suspend requires Idempotency-Key"
            self.state = "suspended"
            self.runtime_ready = False
            self.run_started_at = None
            op_id = "op_suspend_1"
            self.operations[op_id] = {"id": op_id, "state": "succeeded", "machine": self.machine_doc()}
            return httpx.Response(202, json={"id": op_id, "state": "pending"})

        if method == "GET" and path.startswith("/v1/operations/"):
            op_id = path.rsplit("/", 1)[-1]
            op = self.operations.get(op_id, {"id": op_id, "state": "succeeded", "machine": self.machine_doc()})
            return httpx.Response(200, json=op)

        if method == "PUT" and path.startswith(f"/v1/machines/{self.machine_id}/activity-leases/"):
            lease_id = path.rsplit("/", 1)[-1]
            body = json.loads(request.content.decode("utf-8"))
            self.leases[lease_id] = int(body.get("ttlSeconds", 300))
            return httpx.Response(200, json={"id": lease_id, "machineId": self.machine_id, "expiresAt": "2099-01-01T00:00:00Z"})

        if method == "DELETE" and path.startswith(f"/v1/machines/{self.machine_id}/activity-leases/"):
            lease_id = path.rsplit("/", 1)[-1]
            self.leases.pop(lease_id, None)
            return httpx.Response(204)

        if method == "GET" and path == f"/v1/machines/{self.machine_id}/files":
            if self.state != "running":
                return httpx.Response(409, json={"error": {"code": "machine_not_running", "message": "paused"}})
            f_path = request.url.params.get("path", "/")
            return httpx.Response(200, json={"type": "dir", "path": f_path, "entries": []})

        if method == "PUT" and path == f"/v1/machines/{self.machine_id}/files":
            if self.state != "running":
                return httpx.Response(409, json={"error": {"code": "machine_not_running", "message": "paused"}})
            f_path = request.url.params.get("path", "")
            self.files[f_path] = bytes(request.content)
            if f_path.endswith("workspace-helper.py"):
                self.helper_version = REMOTE_HELPER_VERSION
            return httpx.Response(201, json={"created": True, "path": f_path, "size": len(request.content), "sha256": "abc"})

        if method == "GET" and path == f"/v1/machines/{self.machine_id}/files/content":
            if self.state != "running":
                return httpx.Response(409, json={"error": {"code": "machine_not_running", "message": "paused"}})
            f_path = request.url.params.get("path", "")
            if f_path not in self.files:
                return httpx.Response(404, json={"error": {"code": "not_found", "message": "missing"}})
            return httpx.Response(200, content=self.files[f_path], headers={"Content-Type": "application/octet-stream"})

        if method == "POST" and path == f"/v1/machines/{self.machine_id}/ssh-tokens":
            return httpx.Response(
                201,
                json={
                    "id": "cn_1",
                    "machineId": self.machine_id,
                    "host": "ssh.instabox.sh",
                    "port": 2222,
                    "token": "ibssh_testtoken1234567890",
                    "expiresAt": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                    "hostKeyFingerprint": "SHA256:testfp",
                },
            )

        if method == "GET" and path == f"/v1/machines/{self.machine_id}/connection-info":
            return httpx.Response(
                200,
                json={
                    "machineId": self.machine_id,
                    "host": "ssh.instabox.sh",
                    "port": 2222,
                    "transport": "ssh",
                    "username": self.machine_id,
                    "hostTrust": {
                        "type": "ca",
                        "publicKey": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestCAKey",
                        "principals": ["ssh.instabox.sh"],
                    },
                },
            )

        if method == "POST" and path == f"/v1/machines/{self.machine_id}/exec":
            if self.state != "running":
                return httpx.Response(409, json={"error": {"code": "machine_not_running", "message": "paused"}})
            body = json.loads(request.content.decode("utf-8"))
            argv = body.get("argv") or []
            stdin_payload = json.loads(body["stdin"]) if body.get("stdin") else {}
            subcmd = argv[2] if len(argv) >= 3 else ""
            if subcmd == "version":
                if not self.helper_version:
                    return httpx.Response(200, json={"exitCode": 2, "stdout": "", "stderr": "No such file"})
                return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": {"version": self.helper_version}}), "stderr": ""})
            if subcmd == "bootstrap":
                return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": {"version": self.helper_version, "agent_home_linked": True, "has_rg": True}}), "stderr": ""})
            if subcmd == "file_op":
                op = stdin_payload.get("operation")
                params = stdin_payload.get("params") or {}
                if op == "read_file":
                    return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": {
                        "path": params["path"],
                        "content": "1\thello",
                        "revision": "rev-1",
                        "start_line": 1,
                        "end_line": 1,
                        "total_lines": 1,
                        "has_more": False,
                        "next_line": None,
                        "truncated_lines": [],
                    }}), "stderr": ""})
                if op == "edit_file":
                    return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": {
                        "path": params["path"],
                        "revision": "rev-2",
                        "replacements": 1,
                        "size_bytes": 5,
                        "total_lines": 1,
                    }}), "stderr": ""})
            if subcmd == "start_command":
                cid = "a" * 32
                self.commands[cid] = {
                    "command_id": cid,
                    "workspace_id": "default",
                    "status": "running",
                    "cwd": "/home/agent",
                    "exit_code": None,
                    "started_at": "2026-12-09T00:00:00Z",
                    "finished_at": None,
                    "timed_out": False,
                    "truncated": False,
                }
                return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": self.commands[cid]}), "stderr": ""})
            if subcmd == "wait_command":
                cid = stdin_payload["command_id"]
                rec = dict(self.commands[cid])
                if self.wait_polls_before_complete > 0:
                    self.wait_polls_before_complete -= 1
                else:
                    rec["status"] = "completed"
                    rec["exit_code"] = 0
                    rec["finished_at"] = "2026-12-09T00:00:01Z"
                    self.commands[cid] = rec
                return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": rec}), "stderr": ""})
            if subcmd == "poll_command":
                cid = stdin_payload["command_id"]
                rec = dict(self.commands[cid])
                rec.update({"content": "ok\n", "cursor": 3, "has_more": False})
                return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": rec}), "stderr": ""})
            if subcmd == "qq_file_op":
                action = stdin_payload.get("action")
                parts = stdin_payload.get("parts") or []
                full_path = "/data/home/" + "/".join(parts) if parts else "/data/home"
                if action == "stat":
                    if full_path in self.files:
                        return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "kind": "regular", "size_bytes": len(self.files[full_path]), "modified_ns": 1}), "stderr": ""})
                    return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": False, "code": "not_found", "message": "not found"}), "stderr": ""})
                return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "free_bytes": 10**9}), "stderr": ""})
            return httpx.Response(200, json={"exitCode": 0, "stdout": json.dumps({"ok": True, "result": {}}), "stderr": ""})

        return httpx.Response(404, json={"error": {"code": "not_found", "message": f"unhandled {method} {path}"}})


def test_instabox_backend_auto_resume_helper_sync_and_native_file_io(tmp_path: Path) -> None:
    async def scenario() -> None:
        server = MockInstaBoxServer()
        clock = FakeClock()
        cfg = InstaBoxConfig(
            machine_id="my-agent-box",  # by name, not ID!
            idle_suspend_minutes=0,
            keepalive_interval_seconds=0,
            max_run_guard_minutes=0,
        )
        backend = InstaBoxWorkspaceBackend(
            cfg,
            environ={"INSTABOX_API_KEY": "ibk_valid_test_key"},
            transport=httpx.MockTransport(server.handler),
            monotonic=clock,
        )
        service = WorkspaceService(backend)
        try:
            # 1. Health does NOT wake a suspended machine
            health = await service.health()
            assert health.protocol_version == PROTOCOL_VERSION
            assert health.container_running is False
            assert server.state == "suspended"

            # 2. read_file wakes suspended machine, uploads helper via native PUT /files, runs bootstrap
            read = await service.read_file("/home/agent/hello.txt")
            assert server.state == "running"
            assert "/data/home/.aicq/workspace-helper.py" in server.files
            assert read.content == "1\thello"
            assert read.revision == "rev-1"

            # 3. edit_file reuses synced helper without re-uploading
            upload_count_before = sum(1 for m, p in server.requests if m == "PUT" and p.endswith("/files"))
            edited = await service.edit_file("/home/agent/hello.txt", [{"old_text": "hello", "new_text": "hi"}])
            assert edited["revision"] == "rev-2"
            upload_count_after = sum(1 for m, p in server.requests if m == "PUT" and p.endswith("/files"))
            assert upload_count_after == upload_count_before

            # 4. Native binary import & export through WorkspaceService
            src_bin = tmp_path / "payload.bin"
            src_bin.write_bytes(b"\x89PNG\r\n\x1a\nbinarydata")
            imported = await service.import_host_file("/home/agent/img/pic.png", src_bin)
            assert imported["ok"] is True
            assert server.files["/data/home/img/pic.png"] == b"\x89PNG\r\n\x1a\nbinarydata"

            # Duplicate import respects already_exists contract
            dup = await service.import_host_file("/home/agent/img/pic.png", src_bin)
            assert dup["ok"] is False and dup["code"] == "already_exists"

            # Streaming import via begin_file_import
            stream = await service.begin_file_import("/home/agent/img/streamed.bin", 6)
            await stream.write(b"abc")
            await stream.write(b"def")
            stream_res = await stream.finish()
            assert stream_res["ok"] is True
            assert server.files["/data/home/img/streamed.bin"] == b"abcdef"

            # Native export via stage_host_file -> GET /files/content
            async with service.stage_host_file("/home/agent/img/streamed.bin") as host_file:
                assert host_file.size == 6
                assert Path(host_file.host_path).read_bytes() == b"abcdef"
        finally:
            await service.close()

    asyncio.run(scenario())


def test_instabox_keepalive_and_idle_auto_suspend_and_running_command_guard() -> None:
    async def scenario() -> None:
        server = MockInstaBoxServer()
        clock = FakeClock(start=1000.0)
        cfg = InstaBoxConfig(
            machine_id="m_abc123",
            idle_suspend_minutes=10,
            keepalive_interval_seconds=120,
            max_run_guard_minutes=0,
        )
        backend = InstaBoxWorkspaceBackend(
            cfg,
            environ={"INSTABOX_API_KEY": "ibk_valid_test_key"},
            transport=httpx.MockTransport(server.handler),
            monotonic=clock,
            supervisor_tick_seconds=3600.0,  # drive _supervisor_step deterministically
        )
        try:
            await backend.request("ensure_default", {"workspace_id": "default"})
            assert server.state == "running"

            # After 130s (< 10m idle), supervisor renews Activity Lease AND performs native file touch
            clock.advance(130.0)
            keep_going = await backend._supervisor_step()
            assert keep_going is True
            assert server.state == "running"
            assert "aicq-workspace" in server.leases
            assert any(m == "GET" and p == f"/v1/machines/{server.machine_id}/files" for m, p in server.requests)

            # While a background command is running, even past idle_suspend_minutes we MUST NOT suspend!
            started = await backend.request("start_command", {"workspace_id": "default", "command": "sleep 999", "cwd": "/home/agent"})
            cid = started["command_id"]
            clock.advance(900.0)  # 15m > 10m idle threshold
            keep_going = await backend._supervisor_step()
            assert keep_going is True
            assert server.state == "running"

            # Once command completes and idle threshold passes, supervisor releases lease and suspends!
            await backend.request("wait_command", {"workspace_id": "default", "command_id": cid})
            clock.advance(605.0)  # > 10m after command completion
            keep_going = await backend._supervisor_step()
            assert keep_going is False
            assert server.state == "suspended"
            assert "aicq-workspace" not in server.leases
            assert any(m == "POST" and p == f"/v1/machines/{server.machine_id}/suspend" for m, p in server.requests)
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_instabox_max_run_guard_suspends_before_cooldown() -> None:
    async def scenario() -> None:
        server = MockInstaBoxServer()
        clock = FakeClock(start=2000.0)
        cfg = InstaBoxConfig(
            machine_id="m_abc123",
            idle_suspend_minutes=30,
            keepalive_interval_seconds=240,
            max_run_guard_minutes=10,
        )
        backend = InstaBoxWorkspaceBackend(
            cfg,
            environ={"INSTABOX_API_KEY": "ibk_valid_test_key"},
            transport=httpx.MockTransport(server.handler),
            monotonic=clock,
            supervisor_tick_seconds=3600.0,
        )
        try:
            await backend.request("ensure_default", {"workspace_id": "default"})
            # Simulate machine running for 115 minutes out of 120m maxRunMinutes (5m left <= 10m guard)
            server.run_started_at = (datetime.now(timezone.utc) - timedelta(minutes=115)).isoformat().replace("+00:00", "Z")
            server.max_run_minutes = 120
            clock.advance(90.0)  # idle >= 60s, but < 30m idle threshold
            keep_going = await backend._supervisor_step()
            assert keep_going is False
            assert server.state == "suspended"
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_instabox_cooldown_error_is_surfaced_cleanly() -> None:
    async def scenario() -> None:
        server = MockInstaBoxServer()
        server.cooldown_until = (datetime.now(timezone.utc) + timedelta(minutes=7)).isoformat()
        cfg = InstaBoxConfig(machine_id="m_abc123", idle_suspend_minutes=0, keepalive_interval_seconds=0)
        backend = InstaBoxWorkspaceBackend(
            cfg,
            environ={"INSTABOX_API_KEY": "ibk_valid_test_key"},
            transport=httpx.MockTransport(server.handler),
        )
        try:
            with pytest.raises(WorkspaceError) as exc_info:
                await backend.ensure_running()
            assert exc_info.value.code == WorkspaceErrorCode.WORKSPACE_BUSY
            assert "冷却期" in exc_info.value.message
        finally:
            await backend.close()

    asyncio.run(scenario())


# ── 4. Control plane, presence detection & WebUI routes ─────────────────────


def test_control_plane_probe_and_presence_for_instabox(monkeypatch) -> None:
    now_iso = (datetime.now(timezone.utc) - timedelta(minutes=25)).isoformat().replace("+00:00", "Z")
    monkeypatch.setattr(
        "workspace.instabox_backend.build_instabox_probe_sync",
        lambda cfg, environ=None: {
            "ok": True,
            "state": "running",
            "error": "",
            "machine": {
                "id": "m_999",
                "name": "box-1",
                "state": "running",
                "free": True,
                "guestUser": "user",
                "template": {"slug": "agent-browser"},
                "spec": {"vcpus": 4, "memMiB": 8192, "dataDiskGiB": 40},
                "runtime": {"ready": True},
                "runStartedAt": now_iso,
                "maxRunMinutes": 120,
            },
        },
    )
    cfg = WorkspaceProvisionConfig.from_root_config(
        {"workspace": {"enabled": True, "backend": "instabox", "instabox": {"machine_id": "m_999"}}},
        environ={"INSTABOX_API_KEY": "ibk_valid"},
    )
    control = WorkspaceControlPlane()
    observed = control.probe(cfg)
    assert observed.backend == "instabox"
    assert observed.state == "ready"
    assert observed.container_running is True
    assert observed.instabox is not None
    assert observed.instabox["machine_name"] == "box-1"
    assert observed.instabox["remaining_run_minutes"] is not None

    monkeypatch.setenv("INSTABOX_API_KEY", "ibk_valid")
    monkeypatch.setattr(app_state, "config", {
        "workspace": {"enabled": True, "backend": "instabox", "instabox": {"machine_id": "m_999"}}
    })
    assert detect_workspace_presence() == "present"

    monkeypatch.setattr(app_state, "config", {
        "workspace": {"enabled": True, "backend": "instabox", "instabox": {"machine_id": ""}}
    })
    assert detect_workspace_presence() == "absent"


def test_routes_workspace_saves_instabox_config_and_secret_to_env(monkeypatch) -> None:
    async def scenario() -> None:
        saved_yaml = []
        saved_env = []
        reloaded = []

        def fake_save_workspace(ws, *, base_config=None):
            merged = dict(base_config or {})
            merged["workspace"] = ws
            saved_yaml.append(merged)
            return merged

        def fake_persist_secret(key_env, raw_key, *, clear):
            saved_env.append((key_env, raw_key, clear))

        async def fake_reload(cfg):
            reloaded.append(cfg)

        class FakeCtrl:
            def status_payload(self, cfg):
                return {"ok": True, "state": "suspended", "config": cfg.to_public_dict(environ={}), "observed": {"state": "suspended", "backend": cfg.backend}, "job": None}

        monkeypatch.setattr(routes_workspace, "workspace_control", FakeCtrl())
        monkeypatch.setattr(routes_workspace, "save_workspace_config", fake_save_workspace)
        monkeypatch.setattr(routes_workspace, "_persist_instabox_secret", fake_persist_secret)
        monkeypatch.setattr(routes_workspace, "reload_workspace_service", fake_reload)
        monkeypatch.setattr(app_state, "workspace_service", SimpleNamespace(backend=None))
        monkeypatch.setattr(app_state, "config", {
            "workspace": {"enabled": False, "install_root": "E:\\Aic_forQ\\ws", "resources": {"cpus": 4, "memory_gib": 8, "disk_gib": 64}}
        })

        app = Quart(__name__)
        app.register_blueprint(routes_workspace.workspace_bp)
        client = app.test_client()
        resp = await client.put("/api/computer/config", json={
            "enabled": True,
            "backend": "instabox",
            "instabox": {
                "machine_id": "m_cloud_1",
                "remote_home": "/data/home",
                "idle_suspend_minutes": 15,
                "keepalive_interval_seconds": 240,
                "max_run_guard_minutes": 10,
            },
            "instabox_api_key": "ibk_super_secret_value_1234",
        })
        data = await resp.get_json()
        assert resp.status_code == 200
        assert data["ok"] is True
        assert saved_env == [("INSTABOX_API_KEY", "ibk_super_secret_value_1234", False)]
        assert saved_yaml[0]["workspace"]["backend"] == "instabox"
        assert saved_yaml[0]["workspace"]["instabox"]["machine_id"] == "m_cloud_1"
        assert "ibk_super_secret" not in json.dumps(saved_yaml[0])
        assert len(reloaded) == 1

    asyncio.run(scenario())


# ── 5. BrowserGateway InstaBoxProcessTunnel ─────────────────────────────────


def test_instabox_process_tunnel_ca_known_hosts_and_handshake(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    r_stdout, w_stdout = os.pipe()
    r_stdin, w_stdin = os.pipe()
    r_stderr, w_stderr = os.pipe()

    class FakePopen:
        def __init__(self, argv, **kwargs):
            captured["argv"] = list(argv)
            for item in argv:
                if item.startswith("UserKnownHostsFile="):
                    kh = item.split("=", 1)[1]
                    captured["known_hosts_path"] = kh
                    captured["known_hosts_content"] = Path(kh).read_text(encoding="utf-8")
            self.stdin = os.fdopen(w_stdin, "wb", buffering=0)
            self.stdout = os.fdopen(r_stdout, "rb", buffering=0)
            self.stderr = os.fdopen(r_stderr, "rb", buffering=0)
            os.write(w_stdout, WORKSPACE_HANDSHAKE + b"HTTP/1.1 200 OK\r\n\r\n")
            os.close(w_stdout)
            os.close(w_stderr)
            self._killed = False

        def poll(self):
            return 0 if self._killed else None

        def kill(self):
            self._killed = True

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("browser.gateway.subprocess.Popen", FakePopen)

    creds = BrowserTunnelCredentials(
        host="ssh.instabox.sh",
        port=2222,
        token="ibssh_token123",
        helper_path="/data/home/.aicq/workspace-helper.py",
        host_ca_public_key="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestCA",
        host_ca_principals=("ssh.instabox.sh",),
        host_key_fingerprint="SHA256:fp",
        expires_at=None,
    )
    tunnel = InstaBoxProcessTunnel("127.0.0.1", 7860, enabled=lambda: True, credentials=creds, ssh_executable="ssh.exe")
    try:
        assert "@cert-authority ssh.instabox.sh ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestCA" in captured["known_hosts_content"]
        assert "StrictHostKeyChecking=yes" in captured["argv"]
        assert "ibssh_token123@ssh.instabox.sh" in captured["argv"]
        assert captured["argv"][-4:] == ["/data/home/.aicq/workspace-helper.py", "browser_connect", "127.0.0.1", "7860"]

        left, right = socket.socketpair()
        try:
            tunnel.pump(left, initial=b"GET / HTTP/1.1\r\n\r\n")
            received = right.recv(1024)
            assert received == b"HTTP/1.1 200 OK\r\n\r\n"
        finally:
            left.close()
            right.close()
    finally:
        tunnel.close()
        os.close(r_stdin)
    assert not Path(captured["known_hosts_path"]).exists()

    # Rejects non-loopback targets
    with pytest.raises(BrowserNetworkError):
        InstaBoxProcessTunnel("8.8.8.8", 80, enabled=lambda: True, credentials=creds)


# ── 6. WSL -> InstaBox migration ────────────────────────────────────────────


def test_wsl_to_instabox_migration_validation_and_flow(monkeypatch, tmp_path: Path) -> None:
    from workspace.migration import migrate_wsl_home_to_instabox, normalize_target_subdir

    assert normalize_target_subdir("/wsl_workspace/") == "wsl_workspace"
    assert normalize_target_subdir("") == ""
    with pytest.raises(WorkspaceError):
        normalize_target_subdir("../escape")

    async def fake_pack(dest: Path, **kwargs) -> int:
        dest.write_bytes(b"fake-tar-gz-bytes")
        return len(b"fake-tar-gz-bytes")

    monkeypatch.setattr("workspace.migration._pack_wsl_home_to_tar_gz", fake_pack)

    async def scenario() -> None:
        server = MockInstaBoxServer()
        orig_handler = server.handler

        def extended_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == f"/v1/machines/{server.machine_id}/disk":
                return httpx.Response(200, json={"data": {"freeBytes": 15 * 1024**3}})
            if request.method == "POST" and request.url.path == f"/v1/machines/{server.machine_id}/exec":
                body = json.loads(request.content.decode("utf-8"))
                argv = body.get("argv") or []
                if len(argv) >= 2 and argv[0] == "python3" and argv[1] == "-c":
                    return httpx.Response(
                        200,
                        json={
                            "exitCode": 0,
                            "stdout": json.dumps({"ok": True, "entries": 42, "total_bytes": 123456, "qq_copied": True}),
                            "stderr": "",
                        },
                    )
            return orig_handler(request)

        cfg = InstaBoxConfig(machine_id="m_abc123", idle_suspend_minutes=0, keepalive_interval_seconds=0)
        backend = InstaBoxWorkspaceBackend(
            cfg,
            environ={"INSTABOX_API_KEY": "ibk_valid_test_key"},
            transport=httpx.MockTransport(extended_handler),
        )
        try:
            result = await migrate_wsl_home_to_instabox(backend, target_subdir="wsl_workspace")
            assert result.ok is True
            assert result.target_path == "/data/home/wsl_workspace"
            assert result.logical_path == "/home/agent/wsl_workspace"
            assert result.extracted_entries == 42
            assert result.qq_copied_to_home is True
            assert any(p.startswith("/data/home/.aicq/migrate-") for p in server.files)
        finally:
            await backend.close()

    asyncio.run(scenario())


def test_instabox_runtime_status_summary_states() -> None:
    from datetime import datetime, timedelta, timezone

    cfg = InstaBoxConfig(machine_id="m_abc123", idle_suspend_minutes=0, keepalive_interval_seconds=0)
    backend = InstaBoxWorkspaceBackend(cfg, environ={"INSTABOX_API_KEY": "ibk_valid_test_key"})

    # 尚未探测时返回待命提示
    standby = backend.get_runtime_status_summary()
    assert standby["backend"] == "instabox"
    assert standby["state"] == "standby"

    # 正常运行（含剩余时长）
    now = datetime.now(timezone.utc)
    backend._cache_machine_info(
        {
            "state": "running",
            "runtime": {"ready": True, "hostUnreachable": False},
            "runStartedAt": (now - timedelta(minutes=20)).isoformat(),
            "maxRunMinutes": 120,
        }
    )
    ready = backend.get_runtime_status_summary()
    assert ready["state"] == "ready"
    assert 98 <= ready["remaining_run_minutes"] <= 101
    assert "当前周期剩余约" in ready["hint"]

    # 刚唤醒短暂不可达
    backend._cache_machine_info(
        {
            "state": "running",
            "runtime": {"ready": False, "hostUnreachable": True},
            "runStartedAt": (now - timedelta(seconds=5)).isoformat(),
            "maxRunMinutes": 120,
        }
    )
    waking = backend.get_runtime_status_summary()
    assert waking["state"] == "waking_or_unreachable"
    assert "稍后重试" in waking["hint"]

    # 冷却期倒计时
    backend._cache_machine_info(
        {
            "state": "suspended",
            "runtime": {"ready": False},
            "cooldownUntil": (now + timedelta(minutes=8, seconds=10)).isoformat(),
        }
    )
    cooldown = backend.get_runtime_status_summary()
    assert cooldown["state"] == "cooldown"
    assert cooldown["cooldown_remaining_minutes"] >= 8
    assert "冷却期" in cooldown["hint"]


def test_computer_status_xml_and_error_attachment(monkeypatch) -> None:
    import app_state
    from llm.prompt.user_prompt_builder import _build_computer_status_xml
    from workspace.errors import WorkspaceError, WorkspaceErrorCode
    from workspace.tools import _common as ws_common

    fake_summary = {
        "backend": "instabox",
        "state": "ready",
        "remaining_run_minutes": 95,
        "hint": "云端电脑已就绪（本次剩余运行时长约 95 分钟）。",
    }

    class FakeWorkspaceService:
        def get_runtime_status_summary(self):
            return fake_summary

    monkeypatch.setattr(app_state, "workspace_service", FakeWorkspaceService(), raising=False)

    xml = _build_computer_status_xml()
    assert xml.startswith('<computer_status backend="instabox" state="ready" remaining_minutes="95">')
    assert "95 分钟" in xml

    class DummyLoop:
        def is_running(self):
            return True

    def raise_ws_error(coro, loop, timeout=None):
        coro.close()
        raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "InstaBox 宿主机暂时不可达，请稍后重试。")

    async def dummy():
        return None

    monkeypatch.setattr(ws_common, "run_coroutine_sync", raise_ws_error)
    err_result = ws_common.run_on_main_loop(dummy(), DummyLoop())
    assert err_result["ok"] is False
    assert err_result["error"]["code"] == "broker_unavailable"
    assert err_result["computer_status"] == fake_summary
