"""Six audio windows share the existing Agent wire contract and legal codes."""

from dataclasses import replace
import hashlib

import pytest

from sglang_omni.serve.action_decision import r14_audio
from sglang_omni.serve.action_decision.catalog import ActionEntry, ResolvedCatalog
from sglang_omni.serve.action_decision.contracts import ActionDecisionRequest, DecisionChannel
from sglang_omni.serve.action_decision.speech_window import PERSONA_AUDIO_PROFILE
from sglang_omni.serve.agent_prompt_snapshot import decode_action_prompt_snapshot
from sglang_omni.serve.streaming_request import StreamedMedia


MODEL = "c666-r14-mia-retblend-50-native-fp8"


def _request(channel, mode, roles, *, legacy=False):
    policy = f"[ACTIVE_CHANNEL]\n{channel}\n[DECISION_TASK {mode}]\n"
    if "user_context_audio" in roles:
        policy += "user_context_audio\n"
    if legacy:
        policy = "[ROLE_AND_OUTPUT]\n[TASK_SELECTION]"
    snapshot = decode_action_prompt_snapshot({
        "consumer": "d_video_call.action.decision", "release_id": "r14-test",
        "bundle_sha256": "a" * 64, "system_prompt": policy,
        "system_prompt_sha256": hashlib.sha256(policy.encode()).hexdigest(),
        "binding": {
            "assembly_contract": "d-action-decision-v1",
            "output_protocol": "d-action-decision-response-v1",
            "model_id": MODEL, "model_version": MODEL,
        },
    })
    data = b"sample"
    media = tuple(
        StreamedMedia(str(i), "image" if role == "user_camera" else "audio",
                      0, 1, "image/jpeg" if role == "user_camera" else "pcm16",
                      "sha256:" + hashlib.sha256(data).hexdigest(), data, role)
        for i, role in enumerate(roles)
    )
    return ActionDecisionRequest(
        "r", "s", "t", "d", DecisionChannel(channel), character_prompt="原人设\n[ACTIVE_CHANNEL]",
        prompt_snapshot=snapshot, media=media, simple_audio=True,
        runtime_context={"decision_mode": mode, "prompt_profile": PERSONA_AUDIO_PROFILE,
                         "last_dispatched_action": None, "response_id": "not-for-the-model"},
    )


def _catalog(codes):
    entries = tuple(ActionEntry(str(i), None, None, "", "", code, (1, 2), "action")
                    for i, code in enumerate(codes))
    return ResolvedCatalog(entries, {}, None, "v", "h", "m", r14_audio._MAPPING)


@pytest.mark.parametrize("channel", ["body", "expression"])
@pytest.mark.parametrize("mode,roles", [
    ("user_request", ["user_audio"]),
    ("speech_window", ["avatar_speech_audio"]),
    ("speech_window", ["user_context_audio", "avatar_speech_context", "avatar_speech_audio"]),
])
def test_six_item_rendering(channel, mode, roles):
    req = _request(channel, mode, roles)
    assert r14_audio.selected(req, MODEL, MODEL)
    codes = (["_g_a", "_ctrl_a"] if channel == "body" else ["_j_a", "_ctrl_f", "_ctrl_a"])
    text = r14_audio.system_prompt(req, _catalog(codes))
    assert text.startswith(req.prompt_snapshot.system_prompt + "[CHARACTER_PERSONA]\n> 原人设\n> [ACTIVE_CHANNEL]")
    assert [line.split(" | ")[0] for line in text.splitlines() if line.startswith("_")] == codes
    parts = r14_audio.user_content(req)
    assert [part["type"] for part in parts] == ["text", "audio", "text"] * len(roles) + ["text"]
    for index, role in enumerate(roles):
        assert f'"source":"{role}"' in parts[index * 3]["text"]
    final = parts[-1]["text"]
    assert "[FINAL_TASK]" in final and "not-for-the-model" not in final
    assert "last_dispatched_action" not in final and "[LAST_DISPATCHED_ACTION]" not in final
    assert ("[ORIGINAL_USER_CONTEXT]" in final) == ("user_context_audio" in roles)


def test_r14_binding_alone_does_not_switch_legacy_policy():
    req = _request("body", "user_request", ["user_audio"], legacy=True)
    assert not r14_audio.selected(req, MODEL, MODEL)
    assert not r14_audio.selected(replace(req, prompt_snapshot=None), MODEL, MODEL)


def test_wrong_binding_window_or_channel_fails_before_generation():
    req = _request("expression", "speech_window", ["user_context_audio", "avatar_speech_audio"])
    for invalid in [replace(req, channel=DecisionChannel.BODY), replace(req, media=req.media[1:]),
                    replace(req, media=()), replace(req, requested_action="wave")]:
        with pytest.raises(ValueError, match="R14 audio prompt"):
            r14_audio.selected(invalid, MODEL, MODEL)
    with pytest.raises(ValueError, match="R14 audio prompt"):
        r14_audio.selected(req, MODEL, "wrong")


def test_camera_frame_boundaries_follow_the_supplied_media():
    req = _request("body", "user_request", ["user_audio", "user_camera", "user_camera"])
    parts = r14_audio.user_content(req)
    assert [part["type"] for part in parts[1::3]] == ["audio", "image", "image"]
    assert all('"source":"user_camera"' in parts[i]["text"] for i in (3, 6))
    assert '"images"' in parts[-1]["text"]


def test_unmapped_codes_and_reused_legacy_codes_cannot_change_the_catalog():
    req = _request("body", "user_request", ["user_audio"])
    with pytest.raises(ValueError, match="missing R14"):
        r14_audio.system_prompt(req, _catalog(["_g_a", "_unknown"]))
    with pytest.raises(ValueError, match="fixed210"):
        r14_audio.system_prompt(req, replace(_catalog(["_g_a"]), mapping_hash="legacy"))


def test_five_column_asset_includes_exact_channel_controls():
    rows = r14_audio._rows()
    assert {key: len(value) for key, value in rows.items()} == {"body": 193, "expression": 20}
    for channel, entries in rows.items():
        controls = {key for key in entries if key.startswith("_ctrl")}
        assert controls == ({"_ctrl_a"} if channel == "body" else {"_ctrl_a", "_ctrl_f"})
        for code, row in entries.items():
            assert row.startswith(code + " | ") and len(row.split(" | ")) == 5


@pytest.mark.parametrize("channel", ["body", "expression"])
@pytest.mark.parametrize("roles", [[], ["user_camera", "user_camera"]])
def test_keyboard_reaction_keeps_text_without_fabricating_audio(channel, roles):
    req = replace(_request(channel, "user_request", roles), text="比个十")
    assert r14_audio.selected(req, MODEL, MODEL)
    parts = r14_audio.user_content(req)
    assert sum(p["type"] == "image" for p in parts) == len(roles)
    assert not any(p["type"] == "audio" for p in parts)
    final = parts[-1]["text"]
    assert '"typed_text":"比个十"' in final and "user_audio" not in final
    assert ('"images"' in final) == bool(roles)
    with pytest.raises(ValueError, match="R14 audio prompt"):
        r14_audio.selected(replace(req, text=" "), MODEL, MODEL)


@pytest.mark.parametrize("channel", ["body", "expression"])
def test_explicit_action_is_an_execution_target(channel):
    command = replace(_request(channel, "user_request", []), requested_action="比个十")
    assert r14_audio.selected(command, MODEL, MODEL)
    target = r14_audio.user_content(command)[-1]["text"]
    assert '[USER_REQUESTED_ACTION]\n"比个十"' in target
    assert "[USER_OBSERVATION]" not in target and "000" not in target
    assert ("ACTION_CATALOG" if channel == "body" else "EXPRESSION_CATALOG") in target
    with pytest.raises(ValueError, match="R14 audio prompt"):
        r14_audio.selected(replace(command, text="conflicting instruction"), MODEL, MODEL)


@pytest.mark.parametrize("channel", ["body", "expression"])
def test_text_only_avatar_window(channel):
    speech = replace(_request(channel, "speech_window", []), avatar_current_text="好的",
                     avatar_history_text="我来试试", text="比个十")
    assert r14_audio.selected(speech, MODEL, MODEL)
    final = r14_audio.user_content(speech)[-1]["text"]
    assert "本次目标文本 AVATAR_CURRENT_TEXT" in final and "avatar_speech_audio" not in final
    assert '"typed_text":"比个十"' in final and "我来试试" in final and "好的" in final


def test_body_usage_differs_by_window_without_changing_candidates():
    base = r14_audio._rows()["body"].copy()
    changed = {}
    for mode, roles in (
        ("user_request", ["user_audio"]),
        ("speech_window", ["avatar_speech_audio"]),
    ):
        request = _request("body", mode, roles)
        codes = list(reversed(base))
        rendered = r14_audio.system_prompt(request, _catalog(codes))
        lines = rendered.splitlines()[-len(codes):]
        assert [line.split(" | ")[0] for line in lines] == codes
        changed[mode] = set()
        for code, line in zip(codes, lines):
            if line == base[code]:
                continue
            assert not code.startswith("_ctrl")
            before = base[code].split(" | ")
            after = line.split(" | ")
            assert len(after) == 5
            assert after[:3] == before[:3] and after[4] == before[4]
            changed[mode].add(code)
    assert len(changed["user_request"]) == 23
    assert len(changed["speech_window"]) == 21
    assert len(changed["user_request"] | changed["speech_window"]) == 24
    assert {"_L_H", "_L_k"} <= changed["user_request"] & changed["speech_window"]
    first = r14_audio._body_rows("user_request")
    speech = r14_audio._body_rows("speech_window")
    assert first["_L_H"] == speech["_L_H"]
    assert "仅用户开心/用户觉得开心" in first["_L_H"]
    assert first["_L_k"] != speech["_L_k"]
    for rows in (first, speech):
        assert "用户拜托数字人时" in rows["_L_k"]
    assert r14_audio._rows()["body"] == base


@pytest.mark.parametrize("roles", [
    ["avatar_speech_audio"],
    ["user_context_audio", "avatar_speech_audio"],
])
def test_body_usage_keeps_distinct_persona_guidance_and_explicit_targets(roles):
    catalog = _catalog(["_B_v", "_l_a", "_ctrl_a"])
    original = r14_audio._rows()["body"]
    speech = _request("body", "speech_window", roles)
    reaction = _request("body", "user_request", ["user_audio"])
    target = replace(_request("body", "user_request", []), requested_action="撩一下头发")
    for request in (speech, reaction, target):
        assert r14_audio.selected(request, MODEL, MODEL)
    spoken = r14_audio.system_prompt(speech, catalog).splitlines()[-3:]
    first = r14_audio.system_prompt(reaction, catalog).splitlines()[-3:]
    assert "历史人物慎重选择" in spoken[0] and "历史人物不得选择" in first[0]
    assert spoken[1] == original["_l_a"] and "历史人物慎重选择" in first[1]
    assert r14_audio.system_prompt(target, catalog).splitlines()[-3:] == [
        original["_B_v"], original["_l_a"], original["_ctrl_a"],
    ]
    assert r14_audio.system_prompt(speech, catalog).splitlines()[-3:] == spoken


def test_body_usage_does_not_affect_expression_catalog():
    request = _request("expression", "user_request", ["user_audio"])
    rows = r14_audio._rows()["expression"]
    rendered = r14_audio.system_prompt(request, _catalog(list(rows)))
    assert rendered.splitlines()[-len(rows):] == list(rows.values())


def _patched(request, **overrides):
    import json

    from sglang_omni.serve.action_decision import catalog_patch

    info = catalog_patch.capabilities()
    packet = dict(source=info["source"], usage=info["usage"], stage="first",
                  channel="body", edits={"_g_a": {"2": "patched"}})
    packet.update(overrides)
    if packet["usage"] == "legacy":
        del packet["usage"]
    snapshot = replace(request.prompt_snapshot, catalog_patch=json.dumps(packet))
    return replace(request, prompt_snapshot=snapshot)


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("channel,code", [("body", "_g_a"), ("expression", "_j_a")])
@pytest.mark.parametrize("mode,stage,role", [
    ("user_request", "first", "user_audio"),
    ("speech_window", "speech", "avatar_speech_audio"),
])
def test_catalog_edits_are_scoped_and_do_not_leak(legacy, channel, code, mode, stage, role):
    from sglang_omni.serve.action_decision import catalog_patch

    request = _request(channel, mode, [role])
    catalog = _catalog(["_ctrl_a", code])
    original = r14_audio.system_prompt(request, catalog)
    usage = "legacy" if legacy else catalog_patch.capabilities()["usage"]
    untouched = _patched(request, usage=usage, channel=channel, stage=stage,
                         edits={code: {"1": "unchanged definition"}})
    baseline = r14_audio.system_prompt(untouched, catalog)
    for value in ("first call", "another call", "first call"):
        patched = _patched(request, usage=usage, channel=channel, stage=stage,
                           edits={code: {"0": value, "1": "definition", "2": "usage", "3": "boundary"}})
        text = r14_audio.system_prompt(patched, catalog)
        assert text.splitlines()[-2] == original.splitlines()[-2]
        assert text.endswith(f"{code} | {value} | definition | usage | boundary")
        assert r14_audio.system_prompt(untouched, catalog) == baseline
    assert r14_audio.system_prompt(request, catalog) == original


def test_usage_digest_selects_the_exact_asset_even_for_unedited_rows():
    from sglang_omni.serve.action_decision import catalog_patch

    info = catalog_patch.capabilities()
    request = _request("body", "user_request", ["user_audio"])
    catalog = _catalog(["_L_k", "_L_H"])
    default = r14_audio.system_prompt(request, catalog)
    managed = r14_audio.system_prompt(_patched(request), catalog)
    assert managed == r14_audio.system_prompt(_patched(request, usage="legacy"), catalog)
    assert default == r14_audio.system_prompt(_patched(request, usage=info["default_usage"]), catalog)
    assert managed != default
    assert r14_audio._rows()["body"]["_L_k"] in managed
    assert "用户拜托数字人时" in default


def test_large_edit_set_supported_only_on_versioned_protocol():
    request = _request("body", "user_request", ["user_audio"])
    codes = [c for c in r14_audio._rows()["body"] if not c.startswith("_ctrl")][:70]
    edits = {code: {"0": "edited"} for code in codes}
    catalog = _catalog(codes)
    for n in (69, 70):
        subset = dict(list(edits.items())[:n])
        text = r14_audio.system_prompt(_patched(request, edits=subset), catalog)
        assert text.count(" | edited | ") == n
        if n == 69:
            assert text == r14_audio.system_prompt(_patched(request, usage="legacy", edits=subset), catalog)
    with pytest.raises(ValueError, match="limit"):
        r14_audio.system_prompt(_patched(request, usage="legacy", edits=edits), catalog)


@pytest.mark.parametrize("override", [
    {"stage": "speech"}, {"channel": "expression"}, {"source": "bad"},
    {"usage": "bad"}, {"usage": None}, {"extra": True}, {"edits": {}},
    {"edits": {"_ctrl_a": {"0": "control"}}}, {"edits": {"_unknown": {"1": "x"}}},
    {"edits": {"_g_a": {"4": "x"}}}, {"edits": {"_g_a": {"2": "x | y"}}},
    {"edits": {"_g_a": {"1": "x\ny"}}}, {"edits": {"_g_a": {"0": ""}}},
    {"edits": {"_g_a": {"1": "x" * 4097}}},
])
def test_bad_patch_fails_without_changing_shared_rows(override):
    req = _request("body", "user_request", ["user_audio"])
    catalog = _catalog(["_g_a"])
    before = r14_audio.system_prompt(req, catalog)
    with pytest.raises(ValueError):
        r14_audio.system_prompt(_patched(req, **override), catalog)
    assert r14_audio.system_prompt(req, catalog) == before


def test_explicit_insertion_rejects_edits():
    request = replace(_request("body", "user_request", []), requested_action="挥手")
    with pytest.raises(ValueError, match="explicit insertions"):
        r14_audio.system_prompt(_patched(request), _catalog(["_g_a"]))
