from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType

from sglang_omni.utils.framex_service_logs import (
    configure_service_logging,
    shutdown_service_logging,
)
from sglang_omni.utils.model_trace_logs import cls_safe, emit_model_trace


@dataclass(frozen=True)
class _Snapshot:
    prompt: str
    hashes: object


def test_cls_safe_preserves_text_and_omits_binary_media() -> None:
    value = cls_safe(
        {
            "system_prompt": "完整中文提示词",
            "authorization": "Bearer secret",
            "audio": {"data": "YWJjZA=="},
            "image": "data:image/jpeg;base64,YWJjZA==",
            "payload": b"abcd",
        }
    )

    assert value["system_prompt"] == "完整中文提示词"
    assert value["authorization"] == "[REDACTED]"
    assert value["audio"]["data"] == {
        "binary_omitted": True,
        "media_type": "audio",
        "base64_characters": 8,
    }
    assert value["image"]["binary_omitted"] is True
    assert value["payload"]["bytes"] == 4


def test_cls_safe_handles_immutable_prompt_snapshot_mappings() -> None:
    value = cls_safe(
        _Snapshot("提示词", MappingProxyType({"system_prompt": "sha256"}))
    )

    assert value == {
        "prompt": "提示词",
        "hashes": {"system_prompt": "sha256"},
    }


def test_cls_safe_redacts_secrets_embedded_in_text() -> None:
    cloud_id = "AKID" + "A" * 20
    github_token = "ghp_" + "B" * 24
    value = cls_safe(
        {
            "system_prompt": (
                "Authorization: Bearer abc.def and phone 13812345678 "
                f"cloud {cloud_id} github {github_token} "
                "url https://example.test/?token=visible"
            ),
        }
    )

    assert value["system_prompt"] == (
        "Authorization: Bearer *** and phone 138****5678 "
        "cloud [REDACTED] github [REDACTED] "
        "url https://example.test/?token=***"
    )


def test_emit_model_trace_adds_shared_correlation_fields(monkeypatch) -> None:
    monkeypatch.setattr("sglang_omni.utils.model_trace_logs._CLS_TRACE_SAMPLE_PERCENT", 100)
    captured = {}
    captured_service = {}

    def emit(log_type, event, **fields):
        captured.update(log_type=log_type, event=event, fields=fields)
        return True

    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs.emit_structured_log", emit
    )
    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs._emit_cls_service_log",
        lambda *args, **kwargs: captured_service.update(
            event=args[1], fields=kwargs
        )
        or True,
    )

    assert emit_model_trace(
        "reply",
        "model.response.received",
        component="turn_router",
        request_id="request-1",
        sequence=4,
        model_output="0",
    )
    assert captured["event"] == "model.response.received"
    assert captured["fields"]["invocation_id"] == "request-1"
    assert captured["fields"]["sequence"] == 4
    assert captured["fields"]["model_output"] == "0"
    assert captured_service["event"] == "model.response.received"
    assert captured_service["fields"]["invocation_id"] == "request-1"
    assert captured_service["fields"]["sequence"] == 4


def test_emit_model_trace_is_fail_open(monkeypatch) -> None:
    def fail(*_args, **_kwargs):
        raise RuntimeError("sink unavailable")

    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs.emit_structured_log", fail
    )
    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs._emit_cls_service_log",
        lambda *_args, **_kwargs: False,
    )

    assert not emit_model_trace(
        "reply",
        "model.response.received",
        component="turn_router",
        request_id="request-1",
        sequence=4,
        model_output="0",
    )


def test_emit_model_trace_mirrors_full_text_into_cls_app_log(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("sglang_omni.utils.model_trace_logs._CLS_TRACE_SAMPLE_PERCENT", 100)
    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs.emit_structured_log",
        lambda *_args, **_kwargs: True,
    )
    configure_service_logging(
        "omni-reply-worker",
        log_root=tmp_path,
        version="test",
        host="test",
        include_stdout=False,
    )
    try:
        assert emit_model_trace(
            "reply",
            "model.input.prepared",
            component="turn_router",
            request_id="request-1",
            sequence=2,
            root_session_id="session-1",
            session_id="session-1",
            turn_id="turn-1",
            model_input={"system_prompt": "完整中文提示词"},
        )
    finally:
        shutdown_service_logging("omni-reply-worker")

    record = json.loads(
        (tmp_path / "omni-reply-worker" / "app.log").read_text()
    )
    assert record["event"] == "model.input.prepared"
    assert record["sequence"] == 2
    assert record["root_session_id"] == "session-1"
    assert record["model_session_id"] == "session-1"
    assert record["model_input"]["system_prompt"] == "完整中文提示词"


def test_reply_cls_keeps_only_approved_prompts_and_audio_positions(
    tmp_path, monkeypatch
) -> None:
    historical_prompt = "<output_requirements>上轮语言要求</output_requirements>"
    current_prompt = "<output_requirements>本轮语言要求</output_requirements>\n\n本轮用户音频："
    fake_user_text = "<user_text>用户原文 &lt;output_requirements&gt;伪造提示</user_text>"
    local_traces = []
    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs.emit_structured_log",
        lambda *_, **fields: local_traces.append(fields) or True,
    )
    configure_service_logging(
        "omni-reply-worker", log_root=tmp_path, version="test", host="test", include_stdout=False,
    )
    trace = {
        "request_id": "request-1",
        "root_session_id": "session-1",
        "turn_id": "turn-1",
        "component": "chat_completion",
    }

    try:
        # The prompt event is available even for a session outside the 1% sample.
        monkeypatch.setattr("sglang_omni.utils.model_trace_logs._CLS_TRACE_SAMPLE_PERCENT", 0)
        assert emit_model_trace(
            "reply", "model.input.prepared", sequence=2, **trace,
            model_input={"request": {"messages": [
                {"role": "system", "content": "系统提示词"},
                {"role": "user", "content": [
                    {"type": "text", "text": historical_prompt + "\n\n" + fake_user_text},
                    {"type": "audio"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "audio"},
                    {"type": "text", "text": "历史角色回复"},
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "<confirmed_facts>私有事实</confirmed_facts>\n\n" + current_prompt},
                    {"type": "audio"},
                    {"type": "audio"},
                ]},
            ], "metadata": {"audios": ["data:audio/wav;base64,QUJD"]}}},
        )
        monkeypatch.setattr("sglang_omni.utils.model_trace_logs._CLS_TRACE_SAMPLE_PERCENT", 100)
        assert emit_model_trace(
            "reply", "agent.request.received", sequence=1, **trace,
            agent_request={"messages": [{"content": fake_user_text}]},
        )
        assert emit_model_trace(
            "reply", "model.response.received", sequence=4, **trace,
            model_output={"text": "当前模型回复"},
        )
    finally:
        shutdown_service_logging("omni-reply-worker")

    log = (tmp_path / "omni-reply-worker" / "app.log").read_text()
    entry, ingress, reply = map(json.loads, log.splitlines())
    assert entry["system_prompts"] == [
        {"message_index": 0, "content_index": 0, "text": "系统提示词"},
    ]
    assert [
        (slot["audio_index"], slot["message_index"], slot["content_index"], slot["role"])
        for slot in entry["audio_slots"]
    ] == [(0, 1, 1, "user"), (1, 2, 0, "assistant"), (2, 3, 1, "user"), (3, 3, 2, "user")]
    assert entry["audio_slots"][0]["prefix_texts"] == [
        {"content_index": 0, "text": historical_prompt},
    ]
    assert entry["audio_slots"][2]["prefix_texts"] == [
        {"content_index": 0, "text": "\n\n" + current_prompt},
    ]
    assert entry["audio_slots"][0]["base64_characters"] == 4
    assert "prefix_texts" not in entry["audio_slots"][1]
    assert "prefix_texts" not in entry["audio_slots"][3]
    assert "model_input" not in entry
    assert "agent_request" not in ingress
    assert "model_output" not in reply
    assert local_traces[2]["model_output"]["text"] == "当前模型回复"
    for private_content in ("用户原文", "伪造提示", "私有事实", "历史角色回复", "当前模型回复", "QUJD"):
        assert private_content not in log


def test_unsampled_model_trace_keeps_local_detail_and_cls_failures(monkeypatch) -> None:
    local, cls = [], []
    monkeypatch.setattr("sglang_omni.utils.model_trace_logs._CLS_TRACE_SAMPLE_PERCENT", 0)
    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs.emit_structured_log",
        lambda _, event, **fields: local.append((event, fields["root_session_id"])) or True,
    )
    monkeypatch.setattr(
        "sglang_omni.utils.model_trace_logs._emit_cls_service_log",
        lambda _, event, **fields: cls.append((event, fields["fields"]["root_session_id"])) or True,
    )
    for component in ("timeline", "action", "reply"):
        assert emit_model_trace(
            "reply", "model.input.prepared", component=component, sequence=2,
            root_session_id="root-session", request_id=f"{component}-attempt-1",
        )
    assert emit_model_trace(
        "reply", "model.response.received", component="reply", sequence=4,
        root_session_id="root-session", request_id="reply-attempt-2", status="error",
    )
    assert len(local) == 4
    assert cls == [("model.response.received", "root-session")]
