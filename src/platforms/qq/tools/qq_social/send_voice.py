"""send_voice - send one synthesized voice message."""

from __future__ import annotations

import asyncio
import base64
import copy
import logging
import math
import uuid
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pydantic import Field

from tools._async_bridge import run_coroutine_sync
from tools.contract import ToolArgsModel, ToolContract
from tools.prompt_signatures import build_prompt_signature
from platforms.qq.adapter.conversation import format_adapter_error
from platforms.qq.session_context import NO_CURRENT_SESSION_ERROR, ensure_session_provider

logger = logging.getLogger("AICQ.tools")

class SendVoiceArgs(ToolArgsModel):
    text: str = Field(
        min_length=1,
        description="语音内容，注意不要带任何括号，简短。",
    )


TOOL_CONTRACT = ToolContract(
    name="send_voice",
    description=(
        "向当前会话发送一条语音消息。"
        "当你想用语音而不是文字表达时使用。"
        "仅在 TTS 连接且有效时可用。"
    ),
    args_model=SendVoiceArgs,
)

EXTERNALLY_PERCEPTIBLE: bool = True
TOOL_EFFECT: dict[str, str] = {"surface": "qq", "kind": "session_write"}


_WORKER_SCHEMA_PASSTHROUGH_KEYS = (
    "anyOf",
    "oneOf",
    "allOf",
    "additionalProperties",
    "minProperties",
    "maxProperties",
)


def _should_inherit_default_text(worker_schema: dict[str, Any]) -> bool:
    if worker_schema.get("requires_text") is False or worker_schema.get("text_required") is False:
        return False
    if isinstance(worker_schema.get("required"), list):
        return False
    for key in ("oneOf", "anyOf"):
        variants = worker_schema.get(key)
        if isinstance(variants, list) and variants:
            return False
    return True


def _build_worker_branch_schema(
    plugin: dict[str, Any],
    base_text_schema: dict[str, Any],
    *,
    include_plugin_id: bool,
) -> dict[str, Any]:
    pid = str(plugin.get("plugin_id") or "").strip()
    raw_schema = plugin.get("llm_schema")
    worker_schema = raw_schema if isinstance(raw_schema, dict) else {}
    raw_props = worker_schema.get("properties")
    worker_props = raw_props if isinstance(raw_props, dict) else {}
    inherit_text = _should_inherit_default_text(worker_schema)

    properties: dict[str, Any] = {}
    if include_plugin_id:
        desc = str(worker_schema.get("description") or "").strip()
        pid_desc = f"使用 Worker {pid}：{desc}" if desc else f"使用 Worker {pid}"
        properties["plugin_id"] = {
            "type": "string",
            "const": pid,
            "description": pid_desc,
        }

    if inherit_text and "text" not in worker_props:
        properties["text"] = copy.deepcopy(base_text_schema)

    for key, prop_schema in worker_props.items():
        if key == "plugin_id" and include_plugin_id:
            continue
        properties[key] = copy.deepcopy(prop_schema)

    required: list[str] = []
    if include_plugin_id:
        required.append("plugin_id")
    if inherit_text:
        required.append("text")
    raw_required = worker_schema.get("required")
    if isinstance(raw_required, list):
        for item in raw_required:
            if isinstance(item, str) and item.strip() and item not in required:
                required.append(item)

    branch: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        branch["required"] = required
    desc = str(worker_schema.get("description") or "").strip()
    if desc:
        branch["description"] = desc
    for key in _WORKER_SCHEMA_PASSTHROUGH_KEYS:
        if key in worker_schema:
            branch[key] = copy.deepcopy(worker_schema[key])
    return branch


def get_declaration(**_kwargs: Any) -> dict:
    """运行时动态构建工具 schema，按在线 Worker 独立隔离参数契约。"""
    import app_state

    decl = copy.deepcopy(TOOL_CONTRACT.declaration())
    tts_server = app_state.tts_server
    if tts_server is None:
        return decl

    plugins = tts_server.list_plugins()
    if not plugins:
        return decl

    base_text_schema = copy.deepcopy(
        ((decl.get("parameters") or {}).get("properties") or {}).get("text") or {}
    )

    if len(plugins) == 1:
        plugin = plugins[0]
        branch = _build_worker_branch_schema(
            plugin,
            base_text_schema,
            include_plugin_id=False,
        )
        decl["parameters"] = branch
        worker_desc = str(branch.get("description") or "").strip()
        if worker_desc:
            decl["description"] = f"{decl['description']} 当前在线 Worker：{worker_desc}。"
        return decl

    # 多插件：构建以 plugin_id 为 discriminator 的 Discriminated Union，避免同名参数覆盖和 required 丢失
    branches = [
        _build_worker_branch_schema(
            plugin,
            base_text_schema,
            include_plugin_id=True,
        )
        for plugin in plugins
    ]
    decl["parameters"] = {
        "type": "object",
        "discriminator": {"propertyName": "plugin_id"},
        "oneOf": branches,
    }
    decl["description"] = (
        "向当前会话发送一条语音消息。"
        "通过 plugin_id 参数选择使用哪个 Worker，各 Worker 的参数与必填项见对应分支。"
    )
    return decl


def get_prompt_signature(**_kwargs: Any) -> str:
    """Return a generated prompt signature that mirrors dynamic TTS workers."""
    return build_prompt_signature(get_declaration())

REQUIRES_CONTEXT: list[str] = ["qq_session_provider", "qq_client"]


def condition(config: dict) -> bool:
    return True


def _select_active_branch(params: dict[str, Any], plugin_id: str | None) -> dict[str, Any] | None:
    variants = params.get("oneOf")
    if not isinstance(variants, list) or not variants:
        return params
    if not plugin_id:
        return None
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        props = variant.get("properties")
        if not isinstance(props, dict):
            continue
        pid_schema = props.get("plugin_id")
        if isinstance(pid_schema, dict) and pid_schema.get("const") == plugin_id:
            return variant
    return None


def sanitize_semantic_args(args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None]:
    changes: list[str] = []
    repaired = args

    raw_plugin_id = repaired.get("plugin_id")
    plugin_id: str | None = None
    if isinstance(raw_plugin_id, str):
        trimmed_pid = raw_plugin_id.strip()
        if trimmed_pid != raw_plugin_id:
            repaired = dict(repaired)
            repaired["plugin_id"] = trimmed_pid
            changes.append("trimmed plugin_id")
        plugin_id = trimmed_pid or None

    decl = get_declaration()
    params = decl.get("parameters") or {}
    branch = _select_active_branch(params, plugin_id)
    if branch is None:
        return repaired, changes, None

    required = branch.get("required") or []
    if "text" in required:
        text = str(repaired.get("text") or "").strip()
        if not text:
            return repaired, changes, "text is empty"
        if text != repaired.get("text"):
            if repaired is args:
                repaired = dict(repaired)
            repaired["text"] = text
            changes.append("trimmed text")
    return repaired, changes, None


def _tts_cache_dir() -> Path:
    core_dir = Path(__file__).resolve().parents[2]
    path = core_dir / "cache" / "tts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_pcm_wav(pcm: bytes, audio_format: dict[str, Any]) -> Path:
    sample_rate = int(audio_format.get("sample_rate", 16000) or 16000)
    channels = int(audio_format.get("channels", 1) or 1)
    bit_depth = int(audio_format.get("bit_depth", 16) or 16)
    sample_width = max(1, bit_depth // 8)
    wav_path = _tts_cache_dir() / f"tts_{uuid.uuid4().hex}.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return wav_path


def _wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wav_file:
        frame_rate = wav_file.getframerate()
        if frame_rate <= 0:
            return 0.0
        return wav_file.getnframes() / frame_rate


def _resolve_task_timeout(tts_cfg: dict[str, Any], plugin_info: dict[str, Any] | None = None) -> float:
    default_timeout = max(1.0, float(tts_cfg.get("task_timeout", 60) or 60))
    max_timeout = max(1.0, float(tts_cfg.get("max_task_timeout", 300) or 300))
    raw_worker_timeout = (plugin_info or {}).get("task_timeout")
    if raw_worker_timeout is not None and not isinstance(raw_worker_timeout, bool):
        try:
            worker_timeout = float(raw_worker_timeout)
        except (TypeError, ValueError):
            worker_timeout = None
        if worker_timeout is not None and math.isfinite(worker_timeout) and worker_timeout > 0:
            return min(max(worker_timeout, 1.0), max_timeout)
    return default_timeout


async def _synthesize_to_wav(text: str, *, plugin_id: str | None = None, **kwargs: Any) -> tuple[Path, str, dict[str, Any]]:
    import app_state

    tts_server = app_state.tts_server
    if tts_server is None:
        raise RuntimeError("TTS 服务端未启用")

    tts_cfg = app_state.tts_cfg or {}
    preferred_plugin_id = plugin_id or str(tts_cfg.get("default_plugin_id") or "").strip() or None
    resolved_id = tts_server.select_plugin_id(preferred_plugin_id)
    if not resolved_id:
        raise RuntimeError("没有在线 TTS Worker")

    plugin_info = tts_server.get_plugin_info(resolved_id)
    if plugin_info is None:
        raise RuntimeError(f"TTS Worker {resolved_id!r} 不在线")

    effective_timeout = _resolve_task_timeout(tts_cfg, plugin_info)
    task_id = await tts_server.dispatch_task(resolved_id, text, kwargs or {})
    try:
        task_meta = await tts_server.wait_task(task_id, timeout=effective_timeout)
        pcm = bytes(app_state.tts_audio_buffers.pop(task_id, b""))
    except Exception:
        app_state.tts_audio_buffers.pop(task_id, None)
        raise

    if not pcm:
        raise RuntimeError("TTS Worker 未返回音频数据")

    wav_path = _write_pcm_wav(pcm, plugin_info.get("audio_format") or {})
    result_info = dict(plugin_info)
    if isinstance(task_meta, dict) and isinstance(task_meta.get("transcript"), str):
        result_info["transcript"] = task_meta["transcript"]
    return wav_path, resolved_id, result_info


def make_handler(qq_session_provider: Callable[[], Any | None], qq_client: Any) -> Callable:
    qq_session_provider = ensure_session_provider(qq_session_provider)

    def execute(text: str = "", **kwargs) -> dict:
        import app_state
        from database import save_chat_message
        from llm.core.round_context import get_current_inner_state
        from web.debug_server import broadcast_chat_event

        plugin_id: str | None = kwargs.pop("plugin_id", None) or None

        loop: asyncio.AbstractEventLoop | None = getattr(app_state, "main_loop", None)
        if loop is None or not loop.is_running():
            return {"error": "主事件循环不可用"}
        if not qq_client or not qq_client.connected:
            return {"error": "QQ adapter 未连接"}

        session = qq_session_provider()
        if session is None:
            return {"error": NO_CURRENT_SESSION_ERROR}

        conv_type = session.conv_type
        conv_id = session.conv_id
        try:
            group_id = int(conv_id) if conv_type == "group" else None
            user_id = int(conv_id) if conv_type in {"private", "temp"} else None
            temp_source_group_id = None
            if conv_type == "temp":
                source_group_id = str(getattr(session, "temp_source_group_id", "") or "").strip()
                if not source_group_id:
                    return {"error": "临时会话缺少来源群，无法发送语音。请先从可用群聊打开该临时会话。"}
                temp_source_group_id = int(source_group_id)
        except (ValueError, TypeError):
            return {"error": f"会话 ID 无效: {conv_id}"}
        if conv_type not in {"group", "private", "temp"}:
            return {"error": f"当前会话类型不支持发送 QQ 语音: {conv_type or 'unknown'}"}

        tts_cfg = app_state.tts_cfg or {}
        target_plugin_info: dict[str, Any] | None = None
        tts_server = getattr(app_state, "tts_server", None)
        if tts_server is not None:
            preferred_id = plugin_id or str(tts_cfg.get("default_plugin_id") or "").strip() or None
            resolved_preview_id = tts_server.select_plugin_id(preferred_id)
            if resolved_preview_id:
                target_plugin_info = tts_server.get_plugin_info(resolved_preview_id)
        sync_timeout = _resolve_task_timeout(tts_cfg, target_plugin_info) + 5

        try:
            wav_path, plugin_id, plugin_info = run_coroutine_sync(
                _synthesize_to_wav(text, plugin_id=plugin_id, **kwargs),
                loop,
                timeout=sync_timeout,
            )
            duration_seconds = _wav_duration_seconds(wav_path)
        except Exception:
            logger.warning("[send_voice] TTS 合成失败", exc_info=True)
            return {"error": "TTS 合成失败"}

        try:
            # The adapter may run in a container without access to host paths.
            audio_file = "base64://" + base64.b64encode(wav_path.read_bytes()).decode("ascii")
            message = [{"type": "record", "data": {"file": audio_file}}]
            send_result = run_coroutine_sync(
                qq_client.send_message(
                    group_id=group_id,
                    user_id=user_id,
                    temp_source_group_id=temp_source_group_id,
                    message=message,
                    llm_elapsed=0.0,
                ),
                loop,
                timeout=30,
            )
        except Exception as exc:
            logger.warning("[send_voice] 语音发送失败: %s", exc)
            send_result = None

        conversation_id = f"{conv_type}_{conv_id}"
        now_ts = datetime.now(app_state.TIMEZONE).isoformat()
        if send_result and send_result.get("message_id") is not None:
            real_id = str(send_result["message_id"])
            content_type = "voice"
        else:
            real_id = f"failed_{uuid.uuid4().hex[:8]}"
            content_type = "send_failed"

        raw_transcript = plugin_info.get("transcript") if isinstance(plugin_info, dict) else None
        transcript = (
            raw_transcript.strip()
            if isinstance(raw_transcript, str) and raw_transcript.strip()
            else text
        )

        entry = {
            "role": "bot",
            "message_id": real_id,
            "sender_id": session._qq_id or "bot",
            "sender_name": session._qq_name or "",
            "sender_role": "",
            "timestamp": now_ts,
            "content": transcript,
            "content_type": content_type,
            "content_segments": [
                {"type": "voice", "duration": duration_seconds, "transcript": transcript},
            ],
        }
        session.add_to_context(entry)
        asyncio.run_coroutine_threadsafe(save_chat_message(conversation_id, entry), loop)
        asyncio.run_coroutine_threadsafe(
            broadcast_chat_event({
                "type": "bot_turn",
                "conv_id": conversation_id,
                "conv_name": session.conv_name or conversation_id,
                "conv_type": conv_type or "unknown",
                "entries": [entry],
                "inner_state": get_current_inner_state(),
            }),
            loop,
        )

        result = {
            "success": content_type == "voice",
            "message_id": real_id,
            "plugin_id": plugin_id,
            "audio_format": plugin_info.get("audio_format") or {},
            "duration": duration_seconds,
        }
        if transcript:
            result["transcript"] = transcript
        if content_type != "voice":
            result["error"] = format_adapter_error(
                getattr(qq_client, "last_api_error", None),
                "语音消息发送失败",
            )
        return result

    return execute


