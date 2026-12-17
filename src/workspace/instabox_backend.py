"""Native InstaBox REST API workspace backend with active keepalive & auto-suspend."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import posixpath
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from .config import (
    DEFAULT_AGENT_HOME,
    DEFAULT_WORKSPACE_ID,
    InstaBoxConfig,
    PROTOCOL_VERSION,
)
from .errors import WorkspaceError, WorkspaceErrorCode
from .instabox_helper import (
    REMOTE_HELPER_REL_PATH,
    REMOTE_HELPER_SCRIPT,
    REMOTE_HELPER_VERSION,
)

logger = logging.getLogger("AICQ.workspace.instabox")

_LEASE_ID = "aicq-workspace"
_TERMINAL_COMMAND_STATUSES = {"completed", "timed_out", "stopped", "interrupted"}
_TERMINAL_OP_STATES = {"succeeded", "failed"}
_WAKEABLE_MACHINE_STATES = {"suspended", "stopped", "suspending", "stopping", "resuming", "starting", "creating"}


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _extract_api_error(response: httpx.Response) -> tuple[str, str, dict[str, Any]]:
    try:
        body = response.json()
    except Exception:
        text = response.text.strip()[:512]
        return f"http_{response.status_code}", text or f"HTTP {response.status_code}", {}
    if isinstance(body, Mapping):
        err = body.get("error")
        if isinstance(err, Mapping):
            code = str(err.get("code") or err.get("reason") or f"http_{response.status_code}")
            msg = str(err.get("message") or body.get("message") or f"HTTP {response.status_code}")
            return code, msg, dict(err)
        if "code" in body or "message" in body:
            return str(body.get("code") or f"http_{response.status_code}"), str(body.get("message") or ""), dict(body)
    return f"http_{response.status_code}", f"HTTP {response.status_code}", {}


@dataclass(frozen=True, slots=True)
class BrowserTunnelCredentials:
    host: str
    port: int
    token: str
    helper_path: str
    host_ca_public_key: str
    host_ca_principals: tuple[str, ...]
    host_key_fingerprint: str
    expires_at: datetime | None


class InstaBoxFileImportSession:
    """Atomic file import stream that uploads to InstaBox via native PUT /files."""

    def __init__(
        self,
        backend: "InstaBoxWorkspaceBackend",
        relative_parts: tuple[str, ...],
        expected_size: int,
        *,
        error_label: str = "文件",
    ) -> None:
        self.backend = backend
        self.relative_parts = relative_parts
        self.expected_size = int(expected_size)
        self.error_label = error_label
        self._finished = False
        self._written = 0
        self._overflow = False
        descriptor, temp_path = tempfile.mkstemp(prefix="aicq-instabox-import-")
        os.close(descriptor)
        self._temp_path = Path(temp_path)
        self._handle = self._temp_path.open("wb")

    async def write(self, chunk: bytes) -> None:
        if self._finished:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, f"{self.error_label}写入流已关闭")
        if not chunk:
            return
        self._written += len(chunk)
        if self._written > self.expected_size:
            self._overflow = True
            return
        await asyncio.to_thread(self._handle.write, chunk)

    async def finish(self) -> Mapping[str, Any]:
        if self._finished:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, f"{self.error_label}写入流已关闭")
        self._finished = True
        try:
            await asyncio.to_thread(self._handle.close)
            if self._overflow or self._written != self.expected_size:
                return {"ok": False, "code": "size_mismatch", "message": "import data size does not match expected size"}
            return await self.backend.import_file(self.relative_parts, self._temp_path, timeout=None)
        finally:
            try:
                self._temp_path.unlink(missing_ok=True)
            except OSError:
                pass

    async def abort(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            await asyncio.to_thread(self._handle.close)
        except OSError:
            pass
        try:
            self._temp_path.unlink(missing_ok=True)
        except OSError:
            pass


class InstaBoxWorkspaceBackend:
    """Native InstaBox REST API backend.

    Features:
    - Uses native ``POST /v1/machines/{id}/exec`` and ``GET/PUT /v1/machines/{id}/files``
      so all operations count as real sandbox activity.
    - Auto-deploys ``workspace-helper.py`` via ``PUT /files`` with zero manual setup.
    - Auto-wakes / auto-resumes paused or stopped machines transparently.
    - Holds native ``PUT /activity-leases/{leaseID}`` and sends lightweight native
      file-read touches while the Bot is actively using the machine (or while commands
      are running), preventing unexpected idle pauses and extending free-tier max-run.
    - Automatically suspends the machine via ``POST /suspend`` (which causes zero
      cooldown and resets consecutive max-run counters) once the Bot has been idle
      for ``idle_suspend_minutes`` with no active commands, or when approaching
      ``maxRunMinutes`` while idle.
    """

    def __init__(
        self,
        config: InstaBoxConfig,
        *,
        environ: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        supervisor_tick_seconds: float = 15.0,
        operation_poll_wait: str = "20s",
    ) -> None:
        self.config = config
        self._environ = environ
        self._transport = transport
        self._monotonic = monotonic
        self._supervisor_tick_seconds = max(0.05, float(supervisor_tick_seconds))
        self._operation_poll_wait = operation_poll_wait
        self._client: httpx.AsyncClient | None = None
        self._closed = False

        self._resolved_machine_id: str | None = None
        self._last_machine_info: dict[str, Any] | None = None
        self._last_machine_info_at: float = 0.0
        self._helper_synced_version: str | None = None
        self._ensure_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()

        # Activity, keepalive & auto-suspend state
        self._last_business_activity: float = 0.0
        self._last_active_touch: float = 0.0
        self._lease_expires_at: float = 0.0
        self._lease_held: bool = False
        self._machine_awake: bool = False
        self._user_suspended: bool = False
        self._active_commands: set[str] = set()
        self._supervisor_task: asyncio.Task[None] | None = None

        # Cached browser tunnel SSH token
        self._ssh_creds: BrowserTunnelCredentials | None = None
        self._ssh_creds_lock = asyncio.Lock()

    @property
    def helper_remote_path(self) -> str:
        return posixpath.join(self.config.remote_home, REMOTE_HELPER_REL_PATH)

    def _api_key(self) -> str:
        key = self.config.resolve_api_key(self._environ)
        if not key:
            raise WorkspaceError(
                WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
                f"未配置 InstaBox API Key（环境变量 {self.config.api_key_env}），请前往 Web 设置中的“Agent 电脑”页面填写。",
            )
        return key

    def _machine_ref(self) -> str:
        ref = str(self.config.machine_id or "").strip()
        if not ref:
            raise WorkspaceError(
                WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
                "未配置 InstaBox 沙箱 ID 或名称，请前往 Web 设置中的“Agent 电脑”页面选择沙箱。",
            )
        return ref

    def _get_client(self) -> httpx.AsyncClient:
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "InstaBox backend is closed")
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.config.api_base_url,
                transport=self._transport,
                timeout=httpx.Timeout(connect=15.0, read=120.0, write=120.0, pool=15.0),
                follow_redirects=True,
            )
        return self._client

    def _headers(self, *, idempotency_key: str | None = None, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "X-API-Key": self._api_key(),
            "Accept": "application/json",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _raise_for_api_error(self, response: httpx.Response, *, context: str = "InstaBox API") -> None:
        code, message, err = _extract_api_error(response)
        status = response.status_code
        if status == 401 or code in {
            "missing_key",
            "malformed_key",
            "invalid_key",
            "expired_key",
            "revoked_key",
            "unauthenticated",
        }:
            raise WorkspaceError(
                WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
                f"InstaBox API Key 无效或已过期 ({code}): {message}",
                details={"status": status, "api_code": code},
            )
        if status == 403:
            raise WorkspaceError(
                WorkspaceErrorCode.BROKER_UNAVAILABLE,
                f"InstaBox API 权限不足 ({code}): {message}",
                details={"status": status, "api_code": code},
            )
        if status == 404:
            raise WorkspaceError(
                WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
                f"找不到指定的 InstaBox 沙箱或资源 ({code}): {message}",
                details={"status": status, "api_code": code},
            )
        if code == "machine_cooldown":
            retry_after = err.get("retryAfterSeconds") or response.headers.get("Retry-After")
            hint = f"，请等待约 {retry_after} 秒后再试" if retry_after else ""
            raise WorkspaceError(
                WorkspaceErrorCode.WORKSPACE_BUSY,
                f"InstaBox 沙箱处于冷却期，暂时无法唤醒{hint}：{message}",
                details={"status": status, "api_code": code, "retry_after_seconds": retry_after},
            )
        raise WorkspaceError(
            WorkspaceErrorCode.BROKER_UNAVAILABLE,
            f"{context} 请求失败 ({status} {code}): {message}",
            details={"status": status, "api_code": code},
        )

    async def _raw_request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        client = self._get_client()
        req_headers = self._headers()
        if headers:
            req_headers.update(headers)
        kwargs: dict[str, Any] = {
            "params": params,
            "headers": req_headers,
        }
        if json_body is not None:
            kwargs["json"] = json_body
        if content is not None:
            kwargs["content"] = content
        if timeout is not None:
            kwargs["timeout"] = max(1.0, float(timeout))
        try:
            return await client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise WorkspaceError(
                WorkspaceErrorCode.BROKER_UNAVAILABLE,
                f"InstaBox 请求超时: {exc}",
                details={"transport_error": str(exc)},
            ) from exc
        except httpx.HTTPError as exc:
            raise WorkspaceError(
                WorkspaceErrorCode.BROKER_UNAVAILABLE,
                f"无法连接到 InstaBox 服务: {exc}",
                details={"transport_error": str(exc)},
            ) from exc

    async def list_machines(self) -> list[dict[str, Any]]:
        """List sandboxes visible to the configured API key."""
        response = await self._raw_request("GET", "/v1/machines", timeout=20.0)
        if response.status_code != 200:
            self._raise_for_api_error(response, context="列举 InstaBox 沙箱")
        payload = response.json()
        machines = payload.get("machines") if isinstance(payload, Mapping) else payload
        return [dict(item) for item in machines] if isinstance(machines, list) else []

    async def resolve_machine_id(self, *, force_refresh: bool = False) -> str:
        """Resolve a configured machine ID or name to its canonical machine ID."""
        if self._resolved_machine_id and not force_refresh:
            return self._resolved_machine_id
        ref = self._machine_ref()
        if ref.startswith("m_"):
            self._resolved_machine_id = ref
            return ref
        # Try direct lookup first; some servers accept name or ID directly.
        direct = await self._raw_request("GET", f"/v1/machines/{quote(ref, safe='')}", timeout=20.0)
        if direct.status_code == 200:
            data = direct.json()
            if isinstance(data, Mapping) and data.get("id"):
                self._resolved_machine_id = str(data["id"])
                self._cache_machine_info(dict(data))
                return self._resolved_machine_id
        machines = await self.list_machines()
        for item in machines:
            if str(item.get("id") or "") == ref or str(item.get("name") or "") == ref:
                mid = str(item.get("id") or "")
                if mid:
                    self._resolved_machine_id = mid
                    self._cache_machine_info(item)
                    return mid
        raise WorkspaceError(
            WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
            f"未找到名称或 ID 为 {ref!r} 的 InstaBox 沙箱，请检查配置。",
        )

    def _cache_machine_info(self, machine: Mapping[str, Any]) -> None:
        self._last_machine_info = dict(machine)
        self._last_machine_info_at = self._monotonic()
        state = str(machine.get("state") or "")
        if state == "running":
            self._machine_awake = True
        elif state in {"suspended", "stopped", "deleted"}:
            self._machine_awake = False

    def get_runtime_status_summary(self) -> dict[str, Any]:
        """Return a zero-I/O summary of the cached InstaBox cloud machine state for the model."""
        if self._closed:
            return {
                "backend": "instabox",
                "state": "closed",
                "hint": "云端电脑服务已关闭。",
            }

        machine = self._last_machine_info
        if not isinstance(machine, Mapping):
            if self._user_suspended:
                return {
                    "backend": "instabox",
                    "state": "suspended",
                    "hint": "云端电脑当前已暂停，调用电脑工具时会自动唤醒（约需 5~15 秒）。",
                }
            return {
                "backend": "instabox",
                "state": "standby",
                "hint": "云端电脑当前待命，首次调用电脑工具或读写 /home/agent 时会自动唤醒（约需 5~15 秒）。",
            }

        now_utc = datetime.now(timezone.utc)
        machine_state = str(machine.get("state") or "unknown")
        runtime = machine.get("runtime") if isinstance(machine.get("runtime"), Mapping) else {}
        runtime_ready = bool(runtime.get("ready"))
        host_unreachable = bool(runtime.get("hostUnreachable"))
        cooldown_until = _parse_iso_datetime(machine.get("cooldownUntil"))

        if cooldown_until is not None and cooldown_until > now_utc:
            left_minutes = max(1, int((cooldown_until - now_utc).total_seconds() + 59) // 60)
            return {
                "backend": "instabox",
                "state": "cooldown",
                "cooldown_remaining_minutes": left_minutes,
                "hint": f"云端电脑处于冷却期（剩余约 {left_minutes} 分钟），冷却结束前无法唤醒或读写 /home/agent。",
            }

        if machine_state == "running" and runtime_ready and not host_unreachable:
            remaining = self._remaining_max_run_minutes(machine)
            summary: dict[str, Any] = {
                "backend": "instabox",
                "state": "ready",
            }
            if remaining is not None:
                rem_min = max(0, int(round(remaining)))
                summary["remaining_run_minutes"] = rem_min
                raw_limit = machine.get("maxRunMinutes")
                if raw_limit is not None:
                    try:
                        summary["max_run_minutes"] = int(raw_limit)
                    except (TypeError, ValueError):
                        pass
                if rem_min <= 15:
                    summary["hint"] = (
                        f"云端电脑运行中（当前周期剩余约 {rem_min} 分钟；持续活动时云端会自动延期，闲置时将保护性休眠）。"
                    )
                else:
                    summary["hint"] = f"云端电脑已就绪（当前周期剩余约 {rem_min} 分钟）。"
            else:
                summary["hint"] = "云端电脑已就绪。"
            return summary

        if machine_state == "running" and host_unreachable:
            return {
                "backend": "instabox",
                "state": "waking_or_unreachable",
                "hint": "云端电脑刚唤醒或宿主机短暂不可达（通常几秒内恢复），稍后重试即可，不必判定为永久故障。",
            }

        if machine_state in {"starting", "resuming", "creating"} or (
            machine_state == "running" and not runtime_ready
        ):
            return {
                "backend": "instabox",
                "state": "starting",
                "hint": "云端电脑正在启动/唤醒中（通常需 5~15 秒），请稍后重试。",
            }

        if machine_state in {"suspended", "stopped", "suspending", "stopping"} or self._user_suspended:
            return {
                "backend": "instabox",
                "state": "suspended",
                "hint": "云端电脑当前处于休眠状态，调用电脑工具或读写 /home/agent 时会自动唤醒（约需 5~15 秒）。",
            }

        if machine_state == "error":
            last_err = machine.get("lastError") if isinstance(machine.get("lastError"), Mapping) else {}
            err_msg = str(last_err.get("message") or "unknown error").strip()
            return {
                "backend": "instabox",
                "state": "error",
                "hint": f"云端电脑处于异常状态：{err_msg}。",
            }

        return {
            "backend": "instabox",
            "state": machine_state or "unknown",
            "hint": f"云端电脑当前状态：{machine_state or 'unknown'}。",
        }

    async def inspect_machine(self) -> dict[str, Any]:
        """Read machine metadata without waking a paused sandbox."""
        mid = await self.resolve_machine_id()
        response = await self._raw_request("GET", f"/v1/machines/{quote(mid, safe='')}", timeout=20.0)
        if response.status_code == 404 and self._resolved_machine_id != self._machine_ref():
            self._resolved_machine_id = None
            mid = await self.resolve_machine_id(force_refresh=True)
            response = await self._raw_request("GET", f"/v1/machines/{quote(mid, safe='')}", timeout=20.0)
        if response.status_code != 200:
            self._raise_for_api_error(response, context="读取 InstaBox 沙箱状态")
        data = response.json()
        if not isinstance(data, Mapping):
            raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "InstaBox returned invalid machine payload")
        machine = dict(data)
        self._cache_machine_info(machine)
        return machine

    async def _wait_operation(self, operation_id: str, *, deadline_seconds: float = 180.0) -> dict[str, Any]:
        deadline = self._monotonic() + max(5.0, float(deadline_seconds))
        op_path = f"/v1/operations/{quote(operation_id, safe='')}"
        while True:
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise WorkspaceError(
                    WorkspaceErrorCode.BROKER_UNAVAILABLE,
                    f"等待 InstaBox 操作 {operation_id} 超时",
                )
            response = await self._raw_request(
                "GET",
                op_path,
                params={"wait": self._operation_poll_wait},
                timeout=min(40.0, remaining + 10.0),
            )
            if response.status_code != 200:
                self._raise_for_api_error(response, context="查询 InstaBox 操作进度")
            op = response.json()
            if not isinstance(op, Mapping):
                raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "Invalid InstaBox operation response")
            op_state = str(op.get("state") or "")
            if op_state == "succeeded":
                if isinstance(op.get("machine"), Mapping):
                    self._cache_machine_info(op["machine"])
                return dict(op)
            if op_state == "failed":
                err = op.get("error") if isinstance(op.get("error"), Mapping) else {}
                code = str(err.get("code") or "operation_failed")
                msg = str(err.get("message") or "InstaBox 操作失败")
                if code == "machine_cooldown":
                    raise WorkspaceError(
                        WorkspaceErrorCode.WORKSPACE_BUSY,
                        f"InstaBox 沙箱处于冷却期，暂时无法启动：{msg}",
                        details={"api_code": code, "retry_after_seconds": err.get("retryAfterSeconds")},
                    )
                raise WorkspaceError(
                    WorkspaceErrorCode.CONTAINER_START_FAILED,
                    f"InstaBox 操作失败 ({code}): {msg}",
                    details={"api_code": code, "operation_id": operation_id},
                )
            await asyncio.sleep(0.2)

    async def ensure_running(self, *, timeout: float = 180.0) -> dict[str, Any]:
        """Ensure the configured InstaBox sandbox is running and runtime.ready."""
        async with self._lifecycle_lock:
            self._user_suspended = False
            mid = await self.resolve_machine_id()
            deadline = self._monotonic() + max(15.0, float(timeout))
            while True:
                machine = await self.inspect_machine()
                state = str(machine.get("state") or "")
                runtime = machine.get("runtime") if isinstance(machine.get("runtime"), Mapping) else {}
                ready = bool(runtime.get("ready"))
                if state == "running" and ready:
                    self._machine_awake = True
                    return machine
                if state == "running" and runtime.get("hostUnreachable"):
                    started_at = _parse_iso_datetime(machine.get("runStartedAt"))
                    just_woke = bool(
                        started_at is not None
                        and (datetime.now(timezone.utc) - started_at).total_seconds() <= 30.0
                    )
                    message = (
                        "InstaBox 云端电脑刚唤醒，宿主机暂时不可达，通常几秒内恢复，请稍后重试。"
                        if just_woke
                        else "InstaBox 宿主机暂时不可达，请稍后重试。"
                    )
                    raise WorkspaceError(
                        WorkspaceErrorCode.BROKER_UNAVAILABLE,
                        message,
                    )
                if state in {"deleted", "deleting"}:
                    raise WorkspaceError(
                        WorkspaceErrorCode.WORKSPACE_NOT_BUILT,
                        "指定的 InstaBox 沙箱已被删除，请重新配置。",
                    )
                if state == "error":
                    last_err = machine.get("lastError") if isinstance(machine.get("lastError"), Mapping) else {}
                    raise WorkspaceError(
                        WorkspaceErrorCode.CONTAINER_START_FAILED,
                        f"InstaBox 沙箱处于错误状态: {last_err.get('message') or 'unknown error'}",
                    )

                active_op = machine.get("operationId")
                if isinstance(active_op, str) and active_op.strip():
                    await self._wait_operation(active_op.strip(), deadline_seconds=max(10.0, deadline - self._monotonic()))
                    continue

                if state == "suspended":
                    # Auto-paused machines can also use /wake, while user-paused require /resume.
                    # /resume works cleanly for both paused states and returns a tracked Operation.
                    resp = await self._raw_request(
                        "POST",
                        f"/v1/machines/{quote(mid, safe='')}/resume",
                        json_body={},
                        headers={"Idempotency-Key": uuid.uuid4().hex},
                        timeout=30.0,
                    )
                    if resp.status_code == 202:
                        op = resp.json()
                        if isinstance(op, Mapping) and op.get("id"):
                            await self._wait_operation(str(op["id"]), deadline_seconds=max(10.0, deadline - self._monotonic()))
                            continue
                    elif resp.status_code == 409:
                        code, _, err = _extract_api_error(resp)
                        if code == "operation_conflict" and err.get("operationId"):
                            await self._wait_operation(str(err["operationId"]), deadline_seconds=max(10.0, deadline - self._monotonic()))
                            continue
                        self._raise_for_api_error(resp, context="唤醒 InstaBox 沙箱")
                    elif resp.status_code != 200:
                        self._raise_for_api_error(resp, context="唤醒 InstaBox 沙箱")
                    continue

                if state == "stopped":
                    resp = await self._raw_request(
                        "POST",
                        f"/v1/machines/{quote(mid, safe='')}/start",
                        json_body={},
                        headers={"Idempotency-Key": uuid.uuid4().hex},
                        timeout=30.0,
                    )
                    if resp.status_code == 202:
                        op = resp.json()
                        if isinstance(op, Mapping) and op.get("id"):
                            await self._wait_operation(str(op["id"]), deadline_seconds=max(10.0, deadline - self._monotonic()))
                            continue
                    elif resp.status_code == 409:
                        code, _, err = _extract_api_error(resp)
                        if code == "operation_conflict" and err.get("operationId"):
                            await self._wait_operation(str(err["operationId"]), deadline_seconds=max(10.0, deadline - self._monotonic()))
                            continue
                        self._raise_for_api_error(resp, context="启动 InstaBox 沙箱")
                    elif resp.status_code != 200:
                        self._raise_for_api_error(resp, context="启动 InstaBox 沙箱")
                    continue

                if self._monotonic() >= deadline:
                    raise WorkspaceError(
                        WorkspaceErrorCode.CONTAINER_START_FAILED,
                        f"等待 InstaBox 沙箱就绪超时（当前状态: {state or 'unknown'}）",
                    )
                await asyncio.sleep(1.0)

    async def suspend_machine(self, *, reason: str = "manual", user_initiated: bool = True) -> dict[str, Any]:
        """Suspend (pause) the sandbox cleanly to avoid max-run cooldowns."""
        async with self._lifecycle_lock:
            if user_initiated:
                self._user_suspended = True
            await self._release_activity_lease_best_effort()
            mid = await self.resolve_machine_id()
            machine = await self.inspect_machine()
            state = str(machine.get("state") or "")
            if state in {"suspended", "stopped"}:
                self._machine_awake = False
                return machine
            if state == "suspending" and machine.get("operationId"):
                await self._wait_operation(str(machine["operationId"]), deadline_seconds=90.0)
                self._machine_awake = False
                return await self.inspect_machine()
            resp = await self._raw_request(
                "POST",
                f"/v1/machines/{quote(mid, safe='')}/suspend",
                json_body={},
                headers={"Idempotency-Key": uuid.uuid4().hex},
                timeout=30.0,
            )
            if resp.status_code == 202:
                op = resp.json()
                if isinstance(op, Mapping) and op.get("id"):
                    await self._wait_operation(str(op["id"]), deadline_seconds=90.0)
            elif resp.status_code == 409:
                code, _, err = _extract_api_error(resp)
                if code == "operation_conflict" and err.get("operationId"):
                    await self._wait_operation(str(err["operationId"]), deadline_seconds=90.0)
                elif code != "machine_not_running":
                    self._raise_for_api_error(resp, context="暂停 InstaBox 沙箱")
            elif resp.status_code not in {200, 204}:
                self._raise_for_api_error(resp, context="暂停 InstaBox 沙箱")
            self._machine_awake = False
            self._ssh_creds = None
            logger.info("[instabox] suspended machine %s (reason=%s)", mid, reason)
            return await self.inspect_machine()

    async def stop_machine(self) -> dict[str, Any]:
        """Stop the sandbox (keeps files, terminates processes)."""
        async with self._lifecycle_lock:
            self._user_suspended = True
            await self._release_activity_lease_best_effort()
            mid = await self.resolve_machine_id()
            machine = await self.inspect_machine()
            if str(machine.get("state") or "") == "stopped":
                self._machine_awake = False
                return machine
            resp = await self._raw_request(
                "POST",
                f"/v1/machines/{quote(mid, safe='')}/stop",
                json_body={},
                headers={"Idempotency-Key": uuid.uuid4().hex},
                timeout=30.0,
            )
            if resp.status_code == 202:
                op = resp.json()
                if isinstance(op, Mapping) and op.get("id"):
                    await self._wait_operation(str(op["id"]), deadline_seconds=90.0)
            elif resp.status_code not in {200, 204}:
                self._raise_for_api_error(resp, context="停止 InstaBox 沙箱")
            self._machine_awake = False
            self._ssh_creds = None
            return await self.inspect_machine()

    # ── Activity lease, active keepalive & idle auto-suspend ───────────────

    def _record_business_activity(self) -> None:
        now = self._monotonic()
        self._last_business_activity = now
        self._last_active_touch = now
        self._machine_awake = True
        self._user_suspended = False
        self._ensure_supervisor_running()

    def _ensure_supervisor_running(self) -> None:
        if self._closed:
            return
        if (
            self.config.idle_suspend_minutes <= 0
            and self.config.keepalive_interval_seconds <= 0
            and self.config.max_run_guard_minutes <= 0
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._supervisor_task is None or self._supervisor_task.done():
            self._supervisor_task = loop.create_task(
                self._supervisor_loop(),
                name="instabox-workspace-lifecycle",
            )

    async def _renew_activity_lease(self) -> None:
        if self._closed or not self._machine_awake or self._user_suspended:
            return
        mid = await self.resolve_machine_id()
        interval = self.config.keepalive_interval_seconds or 240
        ttl = max(120, min(3600, interval * 2 + 60))
        resp = await self._raw_request(
            "PUT",
            f"/v1/machines/{quote(mid, safe='')}/activity-leases/{_LEASE_ID}",
            json_body={"ttlSeconds": ttl},
            timeout=15.0,
        )
        if resp.status_code == 200:
            self._lease_held = True
            self._lease_expires_at = self._monotonic() + ttl
        elif resp.status_code == 409:
            code, _, _ = _extract_api_error(resp)
            if code in {"machine_not_running", "machine_cooldown"}:
                self._machine_awake = False
                self._lease_held = False

    async def _release_activity_lease_best_effort(self) -> None:
        if not self._lease_held or not self._resolved_machine_id:
            self._lease_held = False
            return
        try:
            await self._raw_request(
                "DELETE",
                f"/v1/machines/{quote(self._resolved_machine_id, safe='')}/activity-leases/{_LEASE_ID}",
                timeout=5.0,
            )
        except Exception:
            logger.debug("[instabox] best-effort lease release failed", exc_info=True)
        finally:
            self._lease_held = False
            self._lease_expires_at = 0.0

    async def _active_touch(self) -> None:
        """Send a lightweight native file-list read that counts as real machine use."""
        if self._closed or not self._machine_awake or self._user_suspended:
            return
        mid = await self.resolve_machine_id()
        resp = await self._raw_request(
            "GET",
            f"/v1/machines/{quote(mid, safe='')}/files",
            params={"path": self.config.remote_home},
            timeout=15.0,
        )
        if resp.status_code == 200:
            self._last_active_touch = self._monotonic()
        elif resp.status_code == 409:
            code, _, _ = _extract_api_error(resp)
            if code in {"machine_not_running", "machine_cooldown"}:
                self._machine_awake = False
                self._lease_held = False

    def _remaining_max_run_minutes(self, machine: Mapping[str, Any]) -> float | None:
        raw_limit = machine.get("maxRunMinutes")
        if raw_limit is None:
            return None
        try:
            limit_minutes = int(raw_limit)
        except (TypeError, ValueError):
            return None
        if limit_minutes <= 0:
            return None
        started = _parse_iso_datetime(machine.get("runStartedAt"))
        if started is None:
            return None
        elapsed = (datetime.now(timezone.utc) - started).total_seconds() / 60.0
        return float(limit_minutes) - elapsed

    async def _supervisor_step(self) -> bool:
        """Run one keepalive/auto-suspend check. Returns False when loop may sleep/stop."""
        if self._closed or not self._machine_awake or self._user_suspended:
            return False

        now = self._monotonic()
        idle_seconds = max(0.0, now - self._last_business_activity) if self._last_business_activity > 0 else 0.0

        # 1. Idle auto-suspend (only when no background commands are running)
        if (
            self.config.idle_suspend_minutes > 0
            and not self._active_commands
            and idle_seconds >= self.config.idle_suspend_minutes * 60
        ):
            logger.info(
                "[instabox] idle for %.1fs (threshold %dm) with no active commands; auto-suspending",
                idle_seconds,
                self.config.idle_suspend_minutes,
            )
            await self.suspend_machine(reason="idle_timeout", user_initiated=False)
            return False

        # 2. Max-run guard: proactively pause before hitting maxRunMinutes cooldown when idle >= 60s
        if self.config.max_run_guard_minutes > 0 and not self._active_commands and idle_seconds >= 60.0:
            if self._last_machine_info is None or (now - self._last_machine_info_at) >= 60.0:
                try:
                    await self.inspect_machine()
                except Exception:
                    logger.debug("[instabox] max-run guard inspect failed", exc_info=True)
            if self._last_machine_info is not None:
                remaining = self._remaining_max_run_minutes(self._last_machine_info)
                if remaining is not None and remaining <= float(self.config.max_run_guard_minutes):
                    logger.info(
                        "[instabox] %.1fm left before maxRunMinutes while idle; suspending to avoid cooldown",
                        remaining,
                    )
                    await self.suspend_machine(reason="max_run_guard", user_initiated=False)
                    return False

        # 2.5 Periodic machine metadata refresh so dynamic maxRunMinutes extensions
        # (e.g. activity-based renewal before maxRunMinutes) stay accurate in status hints.
        cached_remaining = (
            self._remaining_max_run_minutes(self._last_machine_info)
            if self._last_machine_info is not None
            else None
        )
        refresh_interval = 60.0 if (cached_remaining is not None and cached_remaining <= 35.0) else 300.0
        if self._last_machine_info is None or (now - self._last_machine_info_at) >= refresh_interval:
            try:
                await self.inspect_machine()
            except Exception:
                logger.debug("[instabox] periodic machine status refresh failed", exc_info=True)

        # 3. Active keepalive: renew native activity lease + perform native file touch
        if self.config.keepalive_interval_seconds > 0:
            if not self._lease_held or (self._lease_expires_at - now) <= max(60.0, self.config.keepalive_interval_seconds / 2):
                await self._renew_activity_lease()
            if (now - self._last_active_touch) >= float(self.config.keepalive_interval_seconds):
                await self._active_touch()
        elif self._active_commands:
            # Even if periodic touch is disabled, keep an activity lease while commands run.
            if not self._lease_held or (self._lease_expires_at - now) <= 60.0:
                await self._renew_activity_lease()

        return True

    async def _supervisor_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(self._supervisor_tick_seconds)
                try:
                    keep_running = await self._supervisor_step()
                    if not keep_running:
                        return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.warning("[instabox] lifecycle supervisor step failed", exc_info=True)
        except asyncio.CancelledError:
            return

    # ── Native Exec & Helper sync ──────────────────────────────────────────

    async def _exec_raw(
        self,
        *,
        argv: Sequence[str],
        stdin: str = "",
        cwd: str | None = None,
        timeout_seconds: int = 60,
        no_history: bool = True,
        history_command: str | None = None,
        allow_auto_wake: bool = True,
    ) -> dict[str, Any]:
        mid = await self.resolve_machine_id()
        body: dict[str, Any] = {
            "argv": [str(part) for part in argv],
            "timeoutSeconds": max(1, min(600, int(timeout_seconds))),
            "noHistory": bool(no_history),
        }
        if stdin:
            body["stdin"] = stdin
        if cwd:
            body["cwd"] = cwd
        if history_command:
            body["historyCommand"] = history_command[:4096]

        for attempt in range(2):
            resp = await self._raw_request(
                "POST",
                f"/v1/machines/{quote(mid, safe='')}/exec",
                json_body=body,
                timeout=max(30.0, float(timeout_seconds) + 45.0),
            )
            if resp.status_code == 200:
                self._machine_awake = True
                data = resp.json()
                if not isinstance(data, Mapping):
                    raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "Invalid InstaBox exec response")
                return dict(data)
            if resp.status_code == 409:
                code, _, err = _extract_api_error(resp)
                if attempt == 0 and allow_auto_wake and not self._user_suspended:
                    if code == "machine_not_running":
                        await self.ensure_running()
                        continue
                    if code == "operation_conflict" and err.get("operationId"):
                        await self._wait_operation(str(err["operationId"]), deadline_seconds=90.0)
                        continue
            if resp.status_code == 503 and attempt == 0:
                code, _, err = _extract_api_error(resp)
                if err.get("retryable"):
                    await asyncio.sleep(1.5)
                    continue
            self._raise_for_api_error(resp, context="InstaBox 命令执行")
        raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "InstaBox exec retry exhausted")

    async def sync_helper(self, *, force: bool = False) -> dict[str, Any]:
        """Upload workspace-helper.py via native PUT /files and bootstrap /home/agent."""
        async with self._ensure_lock:
            if not force and self._helper_synced_version == REMOTE_HELPER_VERSION and self._machine_awake:
                return {"version": REMOTE_HELPER_VERSION, "synced": False}
            await self.ensure_running()
            mid = await self.resolve_machine_id()
            need_upload = force
            if not need_upload:
                check = await self._exec_raw(
                    argv=["python3", self.helper_remote_path, "version"],
                    timeout_seconds=15,
                    no_history=True,
                )
                if check.get("exitCode") == 0:
                    try:
                        parsed = json.loads(str(check.get("stdout") or ""))
                        if (
                            isinstance(parsed, Mapping)
                            and parsed.get("ok") is True
                            and isinstance(parsed.get("result"), Mapping)
                            and parsed["result"].get("version") == REMOTE_HELPER_VERSION
                        ):
                            need_upload = False
                        else:
                            need_upload = True
                    except json.JSONDecodeError:
                        need_upload = True
                else:
                    need_upload = True

            if need_upload:
                upload = await self._raw_request(
                    "PUT",
                    f"/v1/machines/{quote(mid, safe='')}/files",
                    params={
                        "path": self.helper_remote_path,
                        "parents": "true",
                        "mode": "0755",
                    },
                    content=REMOTE_HELPER_SCRIPT.encode("utf-8"),
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=30.0,
                )
                if upload.status_code not in {200, 201}:
                    self._raise_for_api_error(upload, context="同步 InstaBox 助手脚本")

            boot = await self._exec_raw(
                argv=["python3", self.helper_remote_path, "bootstrap"],
                stdin=json.dumps({"remote_home": self.config.remote_home}, ensure_ascii=False, separators=(",", ":")),
                timeout_seconds=20,
                no_history=True,
            )
            if boot.get("exitCode") != 0:
                raise WorkspaceError(
                    WorkspaceErrorCode.CONTAINER_START_FAILED,
                    f"InstaBox 助手初始化失败: {str(boot.get('stderr') or '').strip()[-1024:]}",
                )
            try:
                boot_payload = json.loads(str(boot.get("stdout") or ""))
            except json.JSONDecodeError as exc:
                raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "InstaBox helper bootstrap returned invalid JSON") from exc
            if not isinstance(boot_payload, Mapping) or boot_payload.get("ok") is not True:
                err = boot_payload.get("error") if isinstance(boot_payload, Mapping) and isinstance(boot_payload.get("error"), Mapping) else {}
                raise WorkspaceError(
                    str(err.get("code") or WorkspaceErrorCode.CONTAINER_START_FAILED.value),
                    str(err.get("message") or "InstaBox helper bootstrap failed"),
                )
            self._helper_synced_version = REMOTE_HELPER_VERSION
            return dict(boot_payload.get("result") or {})

    async def _helper_call(
        self,
        subcommand: str,
        payload: Mapping[str, Any],
        *,
        timeout_seconds: int = 35,
        no_history: bool = True,
        history_command: str | None = None,
        allow_auto_wake: bool = True,
    ) -> dict[str, Any]:
        if allow_auto_wake and self._helper_synced_version != REMOTE_HELPER_VERSION:
            await self.sync_helper()
        enriched = {**dict(payload), "remote_home": self.config.remote_home}
        stdin_str = json.dumps(enriched, ensure_ascii=False, separators=(",", ":"))
        exec_res = await self._exec_raw(
            argv=["python3", self.helper_remote_path, subcommand],
            stdin=stdin_str,
            timeout_seconds=timeout_seconds,
            no_history=no_history,
            history_command=history_command,
            allow_auto_wake=allow_auto_wake,
        )
        if exec_res.get("exitCode") != 0:
            # Helper may have been deleted/reset on sandbox rebuild; re-sync once and retry.
            stderr_text = str(exec_res.get("stderr") or "").strip()
            if allow_auto_wake and ("No such file" in stderr_text or exec_res.get("exitCode") in {2, 127}):
                await self.sync_helper(force=True)
                exec_res = await self._exec_raw(
                    argv=["python3", self.helper_remote_path, subcommand],
                    stdin=stdin_str,
                    timeout_seconds=timeout_seconds,
                    no_history=no_history,
                    history_command=history_command,
                    allow_auto_wake=allow_auto_wake,
                )
            if exec_res.get("exitCode") != 0:
                stderr_tail = str(exec_res.get("stderr") or "").strip()[-1024:]
                exit_code = exec_res.get("exitCode")
                raise WorkspaceError(
                    WorkspaceErrorCode.BROKER_UNAVAILABLE,
                    f"InstaBox 远端助手执行失败: {stderr_tail or f'exit {exit_code}'}",
                )
        try:
            decoded = json.loads(str(exec_res.get("stdout") or ""))
        except json.JSONDecodeError as exc:
            raise WorkspaceError(
                WorkspaceErrorCode.PROTOCOL_MISMATCH,
                "InstaBox 远端助手返回了无效 JSON",
            ) from exc
        if not isinstance(decoded, Mapping):
            raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "InstaBox helper response is not an object")
        return dict(decoded)

    # ── WorkspaceBackend Protocol: request() ───────────────────────────────

    async def request(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        timeout: float | None = None,
    ) -> Mapping[str, Any]:
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")

        if method == "health":
            machine = await self.inspect_machine()
            state = str(machine.get("state") or "")
            runtime = machine.get("runtime") if isinstance(machine.get("runtime"), Mapping) else {}
            return {
                "protocol_version": PROTOCOL_VERSION,
                "broker_version": f"instabox-{REMOTE_HELPER_VERSION[:8]}",
                "distro": f"InstaBox:{machine.get('name') or machine.get('id') or self.config.machine_id}",
                "container_exists": state not in {"deleted", "deleting", ""},
                "container_running": state == "running" and bool(runtime.get("ready")),
                "image_digest": str(
                    (machine.get("template") or {}).get("slug")
                    or (machine.get("template") or {}).get("name")
                    or "instabox"
                    if isinstance(machine.get("template"), Mapping)
                    else "instabox"
                ),
                "firewall_active": True,
            }

        if method == "ensure_default":
            self._record_business_activity()
            machine = await self.ensure_running(timeout=float(timeout or 180.0))
            await self.sync_helper()
            spec = machine.get("spec") if isinstance(machine.get("spec"), Mapping) else {}
            return {
                "workspace_id": DEFAULT_WORKSPACE_ID,
                "container_name": str(machine.get("name") or machine.get("id") or self.config.machine_id),
                "created": False,
                "started": True,
                "image_digest": str(
                    (machine.get("template") or {}).get("slug")
                    or (machine.get("template") or {}).get("name")
                    or "instabox"
                    if isinstance(machine.get("template"), Mapping)
                    else "instabox"
                ),
                "limits": {
                    "cpus": spec.get("vcpus"),
                    "memory_mib": spec.get("memMiB"),
                    "max_run_minutes": machine.get("maxRunMinutes"),
                },
            }

        if method == "start_command":
            self._record_business_activity()
            await self.sync_helper()
            cmd_preview = str(params.get("command") or "").strip().splitlines()[0][:200] if params.get("command") else ""
            resp = await self._helper_call(
                "start_command",
                params,
                timeout_seconds=30,
                no_history=False,
                history_command=cmd_preview or None,
            )
            result = self._unwrap_helper_result(resp)
            cid = str(result.get("command_id") or "")
            if cid and str(result.get("status") or "") not in _TERMINAL_COMMAND_STATUSES:
                self._active_commands.add(cid)
            return result

        if method == "poll_command":
            self._record_business_activity()
            resp = await self._helper_call("poll_command", params, timeout_seconds=25, no_history=True)
            result = self._unwrap_helper_result(resp)
            cid = str(result.get("command_id") or params.get("command_id") or "")
            if cid and str(result.get("status") or "") in _TERMINAL_COMMAND_STATUSES:
                self._active_commands.discard(cid)
            return result

        if method == "wait_command":
            cid = str(params.get("command_id") or "")
            deadline = None if timeout is None else (self._monotonic() + max(0.1, float(timeout)))
            while True:
                if self._closed:
                    raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")
                if self._user_suspended:
                    raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "InstaBox 沙箱已手动暂停")
                step_timeout = 20.0
                if deadline is not None:
                    remaining = deadline - self._monotonic()
                    if remaining <= 0:
                        raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "wait_command timed out")
                    step_timeout = min(20.0, max(0.2, remaining))
                resp = await self._helper_call(
                    "wait_command",
                    {"command_id": cid, "timeout": step_timeout},
                    timeout_seconds=int(step_timeout) + 15,
                    no_history=True,
                    allow_auto_wake=not self._user_suspended,
                )
                result = self._unwrap_helper_result(resp)
                if str(result.get("status") or "") in _TERMINAL_COMMAND_STATUSES:
                    self._active_commands.discard(cid)
                    self._record_business_activity()
                    return result
                self._active_commands.add(cid)
                self._last_active_touch = self._monotonic()

        if method == "stop_command":
            self._record_business_activity()
            resp = await self._helper_call("stop_command", params, timeout_seconds=30, no_history=True)
            result = self._unwrap_helper_result(resp)
            cid = str(result.get("command_id") or params.get("command_id") or "")
            if cid:
                self._active_commands.discard(cid)
            return result

        if method in {"read_file", "edit_file", "write_file", "find_files", "search"}:
            self._record_business_activity()
            await self.sync_helper()
            resp = await self._helper_call(
                "file_op",
                {"operation": method, "params": dict(params)},
                timeout_seconds=35,
                no_history=True,
            )
            return self._unwrap_helper_result(resp)

        raise WorkspaceError(WorkspaceErrorCode.INVALID_ARGUMENT, f"unsupported workspace method: {method}")

    def _unwrap_helper_result(self, response: Mapping[str, Any]) -> dict[str, Any]:
        if response.get("ok") is not True:
            err = response.get("error") if isinstance(response.get("error"), Mapping) else {}
            raise WorkspaceError(
                str(err.get("code") or WorkspaceErrorCode.INTERNAL_ERROR.value),
                str(err.get("message") or "InstaBox workspace operation failed"),
                details=err.get("details") if isinstance(err.get("details"), Mapping) else {},
            )
        result = response.get("result")
        if not isinstance(result, Mapping):
            raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "InstaBox helper returned no result object")
        return dict(result)

    # ── Native binary file import/export & QQ file metadata ────────────────

    def _remote_home_path(self, relative_parts: Sequence[str]) -> str:
        clean: list[str] = []
        for part in relative_parts:
            text = str(part)
            if not text or text in {".", ".."} or "/" in text or "\\" in text or "\x00" in text:
                raise WorkspaceError(WorkspaceErrorCode.INVALID_ARGUMENT, "invalid Agent-home-relative path")
            clean.append(text)
        return posixpath.join(self.config.remote_home, *clean) if clean else self.config.remote_home

    async def export_file(
        self,
        relative_parts: Sequence[str],
        destination: Path,
        *,
        timeout: float | None = 120.0,
    ) -> int:
        """Stream one remote home file via native GET /v1/machines/{id}/files/content."""
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")
        self._record_business_activity()
        remote_path = self._remote_home_path(relative_parts)
        mid = await self.resolve_machine_id()
        client = self._get_client()

        for attempt in range(2):
            req_timeout = None if timeout is None else max(5.0, float(timeout))
            try:
                async with client.stream(
                    "GET",
                    f"/v1/machines/{quote(mid, safe='')}/files/content",
                    params={"path": remote_path},
                    headers=self._headers(),
                    timeout=req_timeout,
                ) as resp:
                    if resp.status_code == 409 and attempt == 0:
                        await resp.aread()
                        code, _, err = _extract_api_error(resp)
                        if code == "machine_not_running":
                            await self.ensure_running()
                            continue
                        if code == "operation_conflict" and err.get("operationId"):
                            await self._wait_operation(str(err["operationId"]), deadline_seconds=90.0)
                            continue
                        self._raise_for_api_error(resp, context="导出 InstaBox 文件")
                    if resp.status_code == 404:
                        await resp.aread()
                        raise WorkspaceError(WorkspaceErrorCode.PATH_ERROR, f"文件不存在: {remote_path}")
                    if resp.status_code != 200:
                        await resp.aread()
                        self._raise_for_api_error(resp, context="导出 InstaBox 文件")
                    size = 0
                    with destination.open("wb") as output:
                        async for chunk in resp.aiter_bytes(1024 * 1024):
                            if not chunk:
                                continue
                            output.write(chunk)
                            size += len(chunk)
                        output.flush()
                    self._machine_awake = True
                    return size
            except WorkspaceError:
                destination.unlink(missing_ok=True)
                raise
            except httpx.HTTPError as exc:
                destination.unlink(missing_ok=True)
                raise WorkspaceError(
                    WorkspaceErrorCode.BROKER_UNAVAILABLE,
                    f"导出 InstaBox 文件失败: {exc}",
                    details={"transport_error": str(exc)},
                ) from exc
        raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "导出 InstaBox 文件重试失败")

    async def import_file(
        self,
        relative_parts: Sequence[str],
        source: Path,
        *,
        timeout: float | None = None,
    ) -> Mapping[str, Any]:
        """Atomically upload a local file via native PUT /v1/machines/{id}/files."""
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")
        self._record_business_activity()
        remote_path = self._remote_home_path(relative_parts)
        mid = await self.resolve_machine_id()

        # Preserve atomic no-overwrite semantics expected by QQ file/image importers.
        stat_result = await self.qq_file_operation("stat", relative_parts, timeout=30.0)
        if stat_result.get("ok") is True:
            return {"ok": False, "code": "already_exists", "message": "target file already exists"}
        if stat_result.get("code") not in {"not_found"}:
            return stat_result

        raw_bytes = await asyncio.to_thread(source.read_bytes)
        for attempt in range(2):
            resp = await self._raw_request(
                "PUT",
                f"/v1/machines/{quote(mid, safe='')}/files",
                params={"path": remote_path, "parents": "true", "mode": "0600"},
                content=raw_bytes,
                headers={"Content-Type": "application/octet-stream"},
                timeout=timeout or 120.0,
            )
            if resp.status_code in {200, 201}:
                data = resp.json() if resp.content else {}
                size_written = int(data.get("size", len(raw_bytes))) if isinstance(data, Mapping) else len(raw_bytes)
                return {"ok": True, "size_bytes": size_written}
            if resp.status_code == 409 and attempt == 0:
                code, _, err = _extract_api_error(resp)
                if code == "machine_not_running":
                    await self.ensure_running()
                    continue
                if code == "operation_conflict" and err.get("operationId"):
                    await self._wait_operation(str(err["operationId"]), deadline_seconds=90.0)
                    continue
            self._raise_for_api_error(resp, context="上传文件到 InstaBox")
        return {"ok": False, "code": "filesystem_error", "message": "upload failed"}

    async def begin_file_import(
        self,
        relative_parts: Sequence[str],
        expected_size: int,
    ) -> InstaBoxFileImportSession:
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")
        size = int(expected_size)
        if size < 0:
            raise WorkspaceError(WorkspaceErrorCode.INVALID_ARGUMENT, "文件大小无效")
        parts = tuple(str(part) for part in relative_parts)
        return InstaBoxFileImportSession(self, parts, size, error_label="文件")

    async def begin_qq_file_import(
        self,
        relative_parts: Sequence[str],
        expected_size: int,
    ) -> InstaBoxFileImportSession:
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")
        size = int(expected_size)
        if size < 0:
            raise WorkspaceError(WorkspaceErrorCode.INVALID_ARGUMENT, "QQ 文件大小无效")
        parts = tuple(str(part) for part in relative_parts)
        return InstaBoxFileImportSession(self, parts, size, error_label="QQ 文件")

    async def qq_file_operation(
        self,
        action: str,
        relative_parts: Sequence[str],
        *,
        timeout: float = 120.0,
    ) -> Mapping[str, Any]:
        if self._closed:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "computer backend is closed")
        self._record_business_activity()
        await self.sync_helper()
        resp = await self._helper_call(
            "qq_file_op",
            {"action": str(action), "parts": [str(part) for part in relative_parts]},
            timeout_seconds=int(min(120, max(10, timeout))),
            no_history=True,
        )
        return resp

    # ── Browser loopback tunnel SSH credentials ────────────────────────────

    async def get_browser_tunnel_credentials(self) -> BrowserTunnelCredentials:
        """Ensure sandbox & helper ready and return a fresh non-background SSH token."""
        if not self.config.browser_tunnel_enabled:
            raise WorkspaceError(WorkspaceErrorCode.BROKER_UNAVAILABLE, "InstaBox 浏览器 localhost 隧道已关闭")
        self._record_business_activity()
        async with self._ssh_creds_lock:
            now_utc = datetime.now(timezone.utc)
            if (
                self._ssh_creds is not None
                and self._machine_awake
                and (
                    self._ssh_creds.expires_at is None
                    or (self._ssh_creds.expires_at - now_utc).total_seconds() > 300
                )
            ):
                return self._ssh_creds

            await self.sync_helper()
            mid = await self.resolve_machine_id()
            tok_resp = await self._raw_request(
                "POST",
                f"/v1/machines/{quote(mid, safe='')}/ssh-tokens",
                json_body={
                    "name": "aicq-browser-tunnel",
                    "ttlSeconds": 3600,
                    "background": False,
                },
                timeout=20.0,
            )
            if tok_resp.status_code not in {200, 201}:
                self._raise_for_api_error(tok_resp, context="签发 InstaBox SSH 隧道凭证")
            tok_data = tok_resp.json()
            if not isinstance(tok_data, Mapping) or not tok_data.get("token") or not tok_data.get("host"):
                raise WorkspaceError(WorkspaceErrorCode.PROTOCOL_MISMATCH, "InstaBox 返回了无效的 SSH 隧道凭证")

            host_ca_key = ""
            principals: tuple[str, ...] = ()
            info_resp = await self._raw_request(
                "GET",
                f"/v1/machines/{quote(mid, safe='')}/connection-info",
                timeout=15.0,
            )
            if info_resp.status_code == 200:
                info_data = info_resp.json()
                host_trust = info_data.get("hostTrust") if isinstance(info_data, Mapping) else None
                if isinstance(host_trust, Mapping):
                    host_ca_key = str(host_trust.get("publicKey") or "").strip()
                    raw_principals = host_trust.get("principals")
                    if isinstance(raw_principals, list):
                        principals = tuple(str(p).strip() for p in raw_principals if str(p).strip())

            creds = BrowserTunnelCredentials(
                host=str(tok_data["host"]).strip(),
                port=int(tok_data.get("port") or 22),
                token=str(tok_data["token"]).strip(),
                helper_path=self.helper_remote_path,
                host_ca_public_key=host_ca_key,
                host_ca_principals=principals,
                host_key_fingerprint=str(tok_data.get("hostKeyFingerprint") or "").strip(),
                expires_at=_parse_iso_datetime(tok_data.get("expiresAt")),
            )
            self._ssh_creds = creds
            return creds

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        task = self._supervisor_task
        self._supervisor_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        # Best-effort lease release before closing HTTP client (must temporarily allow client access)
        if self._lease_held and self._resolved_machine_id and self._client is not None:
            try:
                await self._client.request(
                    "DELETE",
                    f"/v1/machines/{quote(self._resolved_machine_id, safe='')}/activity-leases/{_LEASE_ID}",
                    headers=self._headers(),
                    timeout=3.0,
                )
            except Exception:
                pass
            finally:
                self._lease_held = False
        client = self._client
        self._client = None
        if client is not None:
            await client.aclose()


def build_instabox_probe_sync(
    config: InstaBoxConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Synchronously inspect an InstaBox machine without waking it (for control plane)."""
    api_key = config.resolve_api_key(environ)
    if not api_key:
        return {
            "ok": False,
            "state": "not_configured",
            "error": f"尚未配置 InstaBox API Key（环境变量 {config.api_key_env}）。",
            "machine": None,
        }
    ref = str(config.machine_id or "").strip()
    if not ref:
        return {
            "ok": False,
            "state": "not_configured",
            "error": "尚未填写或选择 InstaBox 沙箱 ID / 名称。",
            "machine": None,
        }
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    try:
        with httpx.Client(base_url=config.api_base_url, timeout=15.0, follow_redirects=True) as client:
            resp = client.get(f"/v1/machines/{quote(ref, safe='')}", headers=headers)
            if resp.status_code == 404 and not ref.startswith("m_"):
                list_resp = client.get("/v1/machines", headers=headers)
                if list_resp.status_code == 200:
                    payload = list_resp.json()
                    machines = payload.get("machines") if isinstance(payload, Mapping) else payload
                    if isinstance(machines, list):
                        for item in machines:
                            if str(item.get("name") or "") == ref or str(item.get("id") or "") == ref:
                                mid = str(item.get("id") or "")
                                if mid:
                                    resp = client.get(f"/v1/machines/{quote(mid, safe='')}", headers=headers)
                                    break
            if resp.status_code != 200:
                code, message, _ = _extract_api_error(resp)
                return {
                    "ok": False,
                    "state": "failed",
                    "error": f"连接 InstaBox 失败 ({resp.status_code} {code}): {message}",
                    "machine": None,
                }
            machine = resp.json()
            if not isinstance(machine, Mapping):
                return {"ok": False, "state": "failed", "error": "InstaBox 返回了无效数据", "machine": None}
            return {"ok": True, "state": str(machine.get("state") or "unknown"), "error": "", "machine": dict(machine)}
    except httpx.HTTPError as exc:
        return {"ok": False, "state": "failed", "error": f"无法连接 InstaBox: {exc}", "machine": None}


__all__ = [
    "BrowserTunnelCredentials",
    "InstaBoxFileImportSession",
    "InstaBoxWorkspaceBackend",
    "build_instabox_probe_sync",
]
