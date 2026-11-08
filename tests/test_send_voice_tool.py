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
