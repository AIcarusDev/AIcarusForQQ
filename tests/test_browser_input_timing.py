from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from browser import input_timing
from browser.session import BrowserSession
from tools.browser.browser_use import browser_locator
from tools.browser.browser_use.browser_control import browser_control


GESTURES = [
    {"action": "click", "index": 0},
    {"action": "click_xy", "x": 10, "y": 20},
    {"action": "confirm_click"},
    {"strategy": "css", "query": "canvas", "op": "click"},
    {"strategy": "css", "query": "canvas", "op": "press", "key": "Enter"},
]


@pytest.mark.parametrize("gesture", GESTURES)
@pytest.mark.parametrize("delay_ms", [None, 0, 250, 1000])
def test_tool_gestures_hold_input_and_report_actual_duration(monkeypatch, gesture, delay_ms):
    """Exercise schema, tool dispatch, session and the Playwright boundary together."""
    random_delay = Mock(return_value=97)
    monkeypatch.setattr(input_timing.random, "randint", random_delay)
    target = Mock()
    target.count.return_value = 1
    page = Mock()
    page.url = "https://example.com/"
    page.title.return_value = "Test"
    page.locator.return_value = target
    session = BrowserSession.__new__(BrowserSession)
    session.ensure = Mock()
    session.require_page = lambda: page
    session.wait_ready = lambda **kwargs: []
    session.result = lambda **kwargs: {"url": page.url}
    session.latest_click_targets = [{"center": {"x": 10, "y": 20}}]
    session.pending_click_xy = (10, 20)
    module = browser_control if "action" in gesture else browser_locator
    schema = module.TOOL_CONTRACT.args_model
    args = schema.model_validate({**gesture, "delay_ms": delay_ms}).model_dump()
    monkeypatch.setattr(module, "get_browser_session", lambda: session)
    raw = module._execute_in_browser_thread(**args)
    expected = 97 if delay_ms is None else delay_ms
    if module is browser_control:
        result = module._compact_tool_result(gesture["action"], raw)
        page.mouse.click.assert_called_once_with(10, 20, delay=expected)
        assert result["clicked"]["delay_ms"] == expected
    else:
        result = module._compact_locator_result(gesture["op"], raw)
        if gesture["op"] == "press":
            target.press.assert_called_once_with("Enter", timeout=10000, delay=expected)
        else:
            target.click.assert_called_once_with(timeout=10000, delay=expected)
        assert result["locator"]["delay_ms"] == expected
    assert result["ok"] is True
    if delay_ms is None:
        random_delay.assert_called_once_with(80, 120)
    else:
        random_delay.assert_not_called()


@pytest.mark.parametrize("gesture", GESTURES)
@pytest.mark.parametrize("invalid", [-1, 1001, True, 1.5, "100", float("inf")])
def test_invalid_delay_is_rejected_by_tool_contract(gesture, invalid):
    module = browser_control if "action" in gesture else browser_locator
    with pytest.raises(ValidationError):
        module.TOOL_CONTRACT.args_model.model_validate({**gesture, "delay_ms": invalid})


@pytest.mark.parametrize("gesture", GESTURES)
def test_existing_calls_without_delay_remain_valid(gesture):
    module = browser_control if "action" in gesture else browser_locator
    assert module.TOOL_CONTRACT.args_model.model_validate(gesture).root.delay_ms is None


@pytest.mark.parametrize("module", [browser_control, browser_locator])
def test_model_sees_hold_semantics_in_prompt_signature(module):
    signature = module.TOOL_CONTRACT.prompt_signature()
    assert "按下到松开" in signature
    assert "80–120ms" in signature


def test_direct_session_call_rejects_invalid_delay_before_sending_input():
    session = BrowserSession.__new__(BrowserSession)
    session.require_page = Mock()
    with pytest.raises(ValidationError):
        session.click_xy(10, 20, delay_ms=-1)
    session.require_page.assert_not_called()


def test_missing_pending_click_sends_nothing():
    session = BrowserSession.__new__(BrowserSession)
    session.pending_click_xy = None
    session.require_page = Mock()
    assert session.confirm_pending_click()["ok"] is False
    session.require_page.assert_not_called()
