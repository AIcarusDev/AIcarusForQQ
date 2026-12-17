from __future__ import annotations

import asyncio
import base64
import io
import wave
from types import SimpleNamespace

import pytest

from platforms.qq.tools.qq_social import send_voice


@pytest.mark.parametrize("delivered", [True, False])
def test_voice_sends_portable_wav_and_tracks_delivery(monkeypatch, tmp_path, fake_session, delivered):
    import app_state

    audio_format = {"sample_rate": 24000, "channels": 1, "bit_depth": 16}
    pcm = b"\x01\x00" * 2400
    monkeypatch.setattr(send_voice, "_tts_cache_dir", lambda: tmp_path)
    wav_path = send_voice._write_pcm_wav(pcm, audio_format)

    async def synthesize(text, **kwargs):
        return wav_path, "test-worker", {"audio_format": audio_format}

    class Adapter:
        connected = True
        last_api_error = {"action": "send_msg", "status": "failed", "retcode": 1200}

        async def send_message(self, **kwargs):
            assert kwargs["group_id"] == int(fake_session.conv_id)
            segment, = kwargs["message"]
            assert segment["type"] == "record"
            uri = segment["data"]["file"]
            assert uri.startswith("base64://")
            # A remote adapter can decode the complete WAV without reading the host file.
            payload = base64.b64decode(uri.removeprefix("base64://"), validate=True)
            assert payload == wav_path.read_bytes()
            with wave.open(io.BytesIO(payload), "rb") as audio:
                assert audio.getframerate() == 24000
                assert audio.readframes(audio.getnframes()) == pcm
            return {"message_id": 123} if delivered else None

    monkeypatch.setattr(send_voice, "_synthesize_to_wav", synthesize)
    monkeypatch.setattr(app_state, "main_loop", SimpleNamespace(is_running=lambda: True))
    monkeypatch.setattr(send_voice, "run_coroutine_sync", lambda coro, loop, timeout: asyncio.run(coro))
    # Do not persist chat records or broadcast UI events in this unit test.
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", lambda coro, loop: coro.close())

    result = send_voice.make_handler(lambda: fake_session, Adapter())("test")

    assert result["success"] is delivered
    assert result["duration"] == pytest.approx(0.1)
    assert fake_session.context_messages[-1]["content_type"] == ("voice" if delivered else "send_failed")
    if delivered:
        assert result["message_id"] == "123"
    else:
        assert "1200" in result["error"]


def test_voice_prefers_worker_transcript_over_text(monkeypatch, tmp_path, fake_session):
    import app_state

    audio_format = {"sample_rate": 24000, "channels": 1, "bit_depth": 16}
    pcm = b"\x01\x00" * 2400
    monkeypatch.setattr(send_voice, "_tts_cache_dir", lambda: tmp_path)
    wav_path = send_voice._write_pcm_wav(pcm, audio_format)

    async def synthesize(text, **kwargs):
        return wav_path, "utau-sing", {
            "audio_format": audio_format,
            "transcript": "♪ 闪烁的小星星 ♪",
        }

    class Adapter:
        connected = True
        last_api_error = None

        async def send_message(self, **kwargs):
            return {"message_id": 456}

    monkeypatch.setattr(send_voice, "_synthesize_to_wav", synthesize)
    monkeypatch.setattr(app_state, "main_loop", SimpleNamespace(is_running=lambda: True))
    monkeypatch.setattr(send_voice, "run_coroutine_sync", lambda coro, loop, timeout: asyncio.run(coro))
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", lambda coro, loop: coro.close())

    result = send_voice.make_handler(lambda: fake_session, Adapter())(
        plugin_id="utau-sing",
        notes="C4:1:la",
    )

    assert result["success"] is True
    assert result["transcript"] == "♪ 闪烁的小星星 ♪"
    entry = fake_session.context_messages[-1]
    assert entry["content"] == "♪ 闪烁的小星星 ♪"
    assert entry["content_segments"][0]["transcript"] == "♪ 闪烁的小星星 ♪"


def test_send_voice_discriminated_union_validation_and_isolation(monkeypatch):
    import app_state
    from llm.core.tool_calling.schema import validate_arguments_by_declaration

    class TTS:
        def list_plugins(self):
            return [
                {
                    "plugin_id": "omnivoice",
                    "llm_schema": {
                        "description": "普通说话 TTS",
                        "properties": {
                            "style": {"type": "string", "enum": ["calm", "excited"]},
                        },
                    },
                },
                {
                    "plugin_id": "utau_sing",
                    "llm_schema": {
                        "description": "UTAU 连续音歌声合成",
                        "properties": {
                            "notes": {"type": "string", "minLength": 1},
                            "song_id": {"type": "string", "minLength": 1},
                            "style": {"type": "string", "enum": ["soft", "bright"]},
                        },
                        "oneOf": [
                            {"required": ["notes"]},
                            {"required": ["song_id"]},
                        ],
                    },
                },
            ]

    monkeypatch.setattr(app_state, "tts_server", TTS(), raising=False)
    decl = send_voice.get_declaration()

    # 普通 TTS 缺少 text 必须拦截
    ok, _, _ = validate_arguments_by_declaration({"plugin_id": "omnivoice", "style": "calm"}, decl)
    assert not ok
    _, _, sem_err = send_voice.sanitize_semantic_args({"plugin_id": "omnivoice", "text": "   "})
    assert sem_err == "text is empty"

    # 普通 TTS 合法参数通过
    ok, _, _ = validate_arguments_by_declaration(
        {"plugin_id": "omnivoice", "text": "你好", "style": "calm"},
        decl,
    )
    assert ok

    # 同名参数 style 不会互相覆盖：omnivoice 不接受 utau_sing 的枚举值
    ok, _, _ = validate_arguments_by_declaration(
        {"plugin_id": "omnivoice", "text": "你好", "style": "bright"},
        decl,
    )
    assert not ok

    # Singing Worker 无需 text，传 notes 通过
    ok, _, _ = validate_arguments_by_declaration(
        {"plugin_id": "utau_sing", "notes": "C4:1:la", "style": "bright"},
        decl,
    )
    assert ok
    _, _, sem_err = send_voice.sanitize_semantic_args({"plugin_id": "utau_sing", "notes": "C4:1:la"})
    assert sem_err is None

    # Singing Worker 双模式约束（notes / song_id 二选一）生效
    ok, _, _ = validate_arguments_by_declaration({"plugin_id": "utau_sing"}, decl)
    assert not ok
    ok, _, _ = validate_arguments_by_declaration(
        {"plugin_id": "utau_sing", "notes": "C4:1:la", "song_id": "twinkle"},
        decl,
    )
    assert not ok


def test_send_voice_single_singing_worker_does_not_require_text(monkeypatch):
    import app_state
    from llm.core.tool_calling.schema import validate_arguments_by_declaration

    class TTS:
        def list_plugins(self):
            return [
                {
                    "plugin_id": "utau_sing",
                    "llm_schema": {
                        "description": "UTAU 唱歌",
                        "properties": {
                            "song_id": {"type": "string", "minLength": 1},
                        },
                        "required": ["song_id"],
                    },
                }
            ]

    monkeypatch.setattr(app_state, "tts_server", TTS(), raising=False)
    decl = send_voice.get_declaration()

    assert decl["parameters"]["required"] == ["song_id"]
    assert "text" not in decl["parameters"]["properties"]
    ok, _, _ = validate_arguments_by_declaration({"song_id": "twinkle"}, decl)
    assert ok
    ok, _, _ = validate_arguments_by_declaration({}, decl)
    assert not ok


def test_tts_server_register_task_timeout_cap_and_completed_transcript():
    import json
    from tts.server import TTSServer

    class FakeWS:
        def __init__(self):
            self.sent = []

        async def send(self, payload):
            self.sent.append(payload)

        async def close(self):
            pass

    async def scenario():
        server = TTSServer(max_task_timeout=180.0)
        ws_sing = FakeWS()
        session = await server._on_register(
            ws_sing,
            {
                "type": "register",
                "protocol_version": "1.0",
                "plugin_id": "utau_sing",
                "audio_format": {"sample_rate": 24000, "channels": 1, "bit_depth": 16},
                "task_timeout": 999,
            },
        )
        assert session is not None
        assert session.task_timeout == 180.0
        assert server.get_plugin_info("utau_sing")["task_timeout"] == 180.0

        # Wait briefly for sender loop to flush register_ack
        await asyncio.sleep(0.02)
        ack = json.loads(ws_sing.sent[0])
        assert ack["accepted"] is True
        assert ack["task_timeout"] == 180.0

        task_id = await server.dispatch_task("utau_sing", "", {"song_id": "twinkle"})
        server._handle_status(
            {
                "type": "status",
                "task_id": task_id,
                "status": "completed",
                "transcript": "♪ 一闪一闪亮晶晶 ♪",
            }
        )
        meta = await server.wait_task(task_id, timeout=5.0)
        assert meta == {"transcript": "♪ 一闪一闪亮晶晶 ♪"}

        # 无 transcript 时向后兼容返回空 dict
        task_id_2 = await server.dispatch_task("utau_sing", "hi", {})
        server._handle_status({"type": "status", "task_id": task_id_2, "status": "completed"})
        meta_2 = await server.wait_task(task_id_2, timeout=5.0)
        assert meta_2 == {}

        await server.stop()

    asyncio.run(scenario())


def test_resolve_task_timeout_respects_worker_and_cap():
    assert send_voice._resolve_task_timeout({"task_timeout": 60, "max_task_timeout": 180}, None) == 60.0
    assert (
        send_voice._resolve_task_timeout(
            {"task_timeout": 60, "max_task_timeout": 180},
            {"task_timeout": 120},
        )
        == 120.0
    )
    assert (
        send_voice._resolve_task_timeout(
            {"task_timeout": 60, "max_task_timeout": 180},
            {"task_timeout": 500},
        )
        == 180.0
    )
