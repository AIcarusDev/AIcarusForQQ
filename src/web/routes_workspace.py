"""Workspace settings, status, and user-owned lifecycle APIs."""

from __future__ import annotations

import asyncio
import os
from copy import deepcopy
from typing import Any, Mapping

from dotenv import load_dotenv
from quart import Blueprint, jsonify, request

import app_state
from config_loader import save_env_key, save_env_value, save_workspace_config
from database import save_namespace_runtime_state
from tools.namespaces import NamespaceClosedEvent, append_namespace_closed_system_info
from workspace import reload_workspace_service
from workspace.config import InstaBoxConfig, WorkspaceProvisionConfig
from workspace.control import (
    WorkspaceControlError,
    WorkspaceControlPlane,
    consume_workspace_directory_selection,
)
from workspace.errors import WorkspaceError
from workspace.instabox_backend import InstaBoxWorkspaceBackend


workspace_bp = Blueprint("workspace_control", __name__)
workspace_control = WorkspaceControlPlane()


def _current_workspace_config() -> WorkspaceProvisionConfig:
    return WorkspaceProvisionConfig.from_root_config(
        app_state.config,
        environ=os.environ,
    )


def _persist_instabox_secret(key_env: str, raw_key: Any, *, clear: bool) -> None:
    if clear:
        save_env_value(key_env, "")
        os.environ.pop(key_env, None)
        load_dotenv(override=False)
        return
    if not isinstance(raw_key, str):
        return
    cleaned = raw_key.strip()
    if not cleaned or "*" in cleaned:
        return
    save_env_key(key_env, cleaned)
    os.environ[key_env] = cleaned
    load_dotenv(override=True)


def _summarize_machine(item: Mapping[str, Any]) -> dict[str, Any]:
    spec = item.get("spec") if isinstance(item.get("spec"), Mapping) else {}
    template = item.get("template") if isinstance(item.get("template"), Mapping) else {}
    runtime = item.get("runtime") if isinstance(item.get("runtime"), Mapping) else {}
    return {
        "id": str(item.get("id") or ""),
        "name": str(item.get("name") or ""),
        "state": str(item.get("state") or "unknown"),
        "runtime_ready": bool(runtime.get("ready")),
        "free": bool(item.get("free", False)),
        "guest_user": str(item.get("guestUser") or "user"),
        "template": str(template.get("slug") or template.get("name") or ""),
        "vcpus": spec.get("vcpus"),
        "mem_mib": spec.get("memMiB"),
        "max_run_minutes": item.get("maxRunMinutes"),
        "cooldown_until": item.get("cooldownUntil"),
    }


@workspace_bp.route("/api/computer", methods=["GET"])
async def workspace_status():
    try:
        config = _current_workspace_config()
        payload = await asyncio.to_thread(workspace_control.status_payload, config)
        return jsonify(payload)
    except (ValueError, WorkspaceControlError) as exc:
        status = exc.status_code if isinstance(exc, WorkspaceControlError) else 400
        return jsonify({"ok": False, "error": str(exc)}), status


@workspace_bp.route("/api/computer/config", methods=["PUT"])
async def workspace_config_save():
    data = await request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Agent 电脑配置必须是对象"}), 400
    try:
        current = _current_workspace_config()
        raw_instabox = data.get("instabox")
        if raw_instabox is None:
            merged_instabox = current.instabox.to_config_dict()
        elif isinstance(raw_instabox, Mapping):
            merged_instabox = {**current.instabox.to_config_dict(), **dict(raw_instabox)}
        else:
            raise ValueError("InstaBox 配置必须是对象")

        candidate_backend = str(data.get("backend") or current.backend).strip().lower()
        candidate_root = {"workspace": {
            "enabled": data.get("enabled") is True,
            "backend": candidate_backend,
            "install_root": data.get("install_root", current.install_root),
            "resources": data.get("resources", {
                "cpus": current.cpus,
                "memory_gib": current.memory_gib,
                "disk_gib": current.disk_gib,
            }),
            "instabox": merged_instabox,
        }}
        candidate = WorkspaceProvisionConfig.from_root_config(
            candidate_root,
            environ=os.environ,
        )
        if candidate.backend == "wsl" and current.backend == "wsl":
            observed = await asyncio.to_thread(workspace_control.probe, current)
            if observed.path_locked and candidate.install_root.casefold() != current.install_root.casefold():
                raise WorkspaceControlError("Agent 电脑建成后安装路径已锁定；请先完全卸载")
            if observed.installed_resources and candidate.disk_gib < observed.installed_resources.get("disk_gib", 0):
                raise WorkspaceControlError("Agent 电脑磁盘只支持扩容；缩容需要完全卸载后重建")

        clear_key = data.get("instabox_api_key_clear") is True
        raw_api_key = data.get("instabox_api_key")
        if clear_key or (isinstance(raw_api_key, str) and raw_api_key.strip()):
            await asyncio.to_thread(
                _persist_instabox_secret,
                candidate.instabox.api_key_env,
                raw_api_key,
                clear=clear_key,
            )

        new_config = await asyncio.to_thread(
            save_workspace_config,
            candidate.to_config_dict(),
            base_config=deepcopy(app_state.config),
        )
        app_state.config = new_config

        if getattr(app_state, "workspace_service", None) is not None:
            await reload_workspace_service(new_config)

        if not candidate.enabled:
            state = getattr(app_state, "namespace_runtime_state", None)
            if state is not None:
                from tools.namespaces import load_namespace_registry

                if state.close("computer", load_namespace_registry()) == "closed":
                    append_namespace_closed_system_info(
                        getattr(app_state, "consciousness_flow", None),
                        [NamespaceClosedEvent(
                            namespace="computer",
                            reason="unavailable",
                        )],
                    )
                    await save_namespace_runtime_state(state.to_snapshot())
        return jsonify(await asyncio.to_thread(workspace_control.status_payload, candidate))
    except (ValueError, WorkspaceControlError) as exc:
        status = exc.status_code if isinstance(exc, WorkspaceControlError) else 400
        return jsonify({"ok": False, "error": str(exc)}), status


@workspace_bp.route("/api/computer/instabox/machines", methods=["GET", "POST"])
async def workspace_instabox_machines():
    data = await request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        data = {}
    try:
        current = _current_workspace_config()
        override_ib = {
            **current.instabox.to_config_dict(),
            **({k: v for k, v in data.items() if k in {"api_base_url", "api_key_env"}}),
        }
        ib_cfg = InstaBoxConfig.from_mapping(override_ib)
        environ: dict[str, str] | None = None
        inline_key = str(data.get("api_key") or "").strip()
        if inline_key and "*" not in inline_key:
            environ = {**dict(os.environ), ib_cfg.api_key_env: inline_key}
        backend = InstaBoxWorkspaceBackend(ib_cfg, environ=environ)
        try:
            machines = await backend.list_machines()
        finally:
            await backend.close()
        return jsonify({
            "ok": True,
            "machines": [_summarize_machine(m) for m in machines],
        })
    except (ValueError, WorkspaceError) as exc:
        msg = exc.message if isinstance(exc, WorkspaceError) else str(exc)
        return jsonify({"ok": False, "error": msg}), 400


@workspace_bp.route("/api/computer/instabox/action", methods=["POST"])
async def workspace_instabox_action():
    data = await request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "请求体必须是对象"}), 400
    action = str(data.get("action") or "").strip().lower()
    if action not in {"resume", "start", "suspend", "stop", "sync_helper"}:
        return jsonify({"ok": False, "error": f"不支持的 InstaBox 操作: {action}"}), 400
    try:
        config = _current_workspace_config()
        if config.backend != "instabox":
            return jsonify({"ok": False, "error": "当前工作区未切换到 InstaBox 模式"}), 400
        ws_service = getattr(app_state, "workspace_service", None)
        live_backend = getattr(ws_service, "backend", None) if ws_service is not None else None
        owns_backend = False
        if isinstance(live_backend, InstaBoxWorkspaceBackend):
            backend = live_backend
        else:
            backend = InstaBoxWorkspaceBackend(config.instabox)
            owns_backend = True
        try:
            if action in {"resume", "start"}:
                await backend.ensure_running()
                await backend.sync_helper()
            elif action == "suspend":
                await backend.suspend_machine(reason="webui_manual", user_initiated=True)
            elif action == "stop":
                await backend.stop_machine()
            elif action == "sync_helper":
                await backend.sync_helper(force=True)
        finally:
            if owns_backend:
                await backend.close()
        payload = await asyncio.to_thread(workspace_control.status_payload, config)
        payload["action"] = action
        return jsonify(payload)
    except (ValueError, WorkspaceError, WorkspaceControlError) as exc:
        msg = exc.message if isinstance(exc, WorkspaceError) else str(exc)
        status = exc.status_code if isinstance(exc, WorkspaceControlError) else 400
        return jsonify({"ok": False, "error": msg}), status


@workspace_bp.route("/api/computer/instabox/migrate", methods=["POST"])
async def workspace_instabox_migrate():
    from workspace.migration import DEFAULT_MIGRATION_SUBDIR, migrate_wsl_home_to_instabox

    data = await request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "请求体必须是对象"}), 400
    target_subdir = str(data.get("target_subdir", DEFAULT_MIGRATION_SUBDIR) or "")
    exclude_caches = data.get("exclude_caches", True) is not False
    copy_qq_to_home = data.get("copy_qq_to_home", True) is not False
    try:
        config = _current_workspace_config()
        if config.backend != "instabox":
            return jsonify({"ok": False, "error": "请先切换并保存为 InstaBox 模式后再执行迁移"}), 400
        ws_service = getattr(app_state, "workspace_service", None)
        live_backend = getattr(ws_service, "backend", None) if ws_service is not None else None
        owns_backend = False
        if isinstance(live_backend, InstaBoxWorkspaceBackend):
            backend = live_backend
        else:
            backend = InstaBoxWorkspaceBackend(config.instabox)
            owns_backend = True
        try:
            result = await migrate_wsl_home_to_instabox(
                backend,
                target_subdir=target_subdir,
                exclude_caches=exclude_caches,
                copy_qq_to_home=copy_qq_to_home,
            )
        finally:
            if owns_backend:
                await backend.close()
        return jsonify(result.to_dict())
    except (ValueError, WorkspaceError, WorkspaceControlError) as exc:
        msg = exc.message if isinstance(exc, WorkspaceError) else str(exc)
        status = exc.status_code if isinstance(exc, WorkspaceControlError) else 400
        return jsonify({"ok": False, "error": msg}), status


@workspace_bp.route("/api/computer/directory-selections/<selection_id>", methods=["GET"])
async def workspace_directory_selection_get(selection_id: str):
    try:
        selection = await asyncio.to_thread(
            consume_workspace_directory_selection,
            selection_id,
        )
        if selection is None:
            return "", 204
        return jsonify({"ok": True, "selection": selection})
    except WorkspaceControlError as exc:
        return jsonify({"ok": False, "error": str(exc)}), exc.status_code


@workspace_bp.route("/api/computer/jobs", methods=["POST"])
async def workspace_job_start():
    data = await request.get_json(silent=True) or {}
    try:
        config = _current_workspace_config()
        job = await asyncio.to_thread(
            workspace_control.start_job,
            str(data.get("action") or ""),
            config,
            confirmation=str(data.get("confirmation") or ""),
        )
        return jsonify({"ok": True, "job": job}), 202
    except (ValueError, WorkspaceControlError) as exc:
        status = exc.status_code if isinstance(exc, WorkspaceControlError) else 400
        return jsonify({"ok": False, "error": str(exc)}), status


@workspace_bp.route("/api/computer/jobs/<job_id>", methods=["GET"])
async def workspace_job_get(job_id: str):
    try:
        cursor = max(0, int(request.args.get("cursor", "0") or 0))
        return jsonify({"ok": True, "job": await asyncio.to_thread(workspace_control.get_job, job_id, cursor=cursor)})
    except (ValueError, WorkspaceControlError) as exc:
        status = exc.status_code if isinstance(exc, WorkspaceControlError) else 400
        return jsonify({"ok": False, "error": str(exc)}), status


__all__ = ["workspace_bp"]
