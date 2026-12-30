"""Render the Knowledge R14 audio contract using the resolved per-channel catalog."""

from __future__ import annotations

import json
from functools import lru_cache

from . import catalog_patch
from .catalog import ResolvedCatalog
from .contracts import ActionDecisionRequest, DecisionChannel
from .prompt_text import quoted_text
from .requested_action import requested_action_user_section
from .speech_window import PERSONA_AUDIO_PROFILE

_MODEL = "c666-r14-mia-retblend-50-native-fp8"
# action-v10-fixed210-no481-20261127. Older maps reuse codes for different actions.
_MAPPING = "sha256:a314040305aecd437a9a22dab6a94260dbfd1b0c213fb53ba6156ca1b1837c34"
_HEADER = "格式：code | 名称 | 定义 | 表达含义及适用与排除场景 | 易混边界"
_MEDIA = {
    "user_audio": "本轮用户原始音频，直接理解，不是数字人回复。",
    "user_context_audio": "原用户问题音频，仅作为数字人本次回复的背景；不是当前目标片段，也不是新一轮用户输入，不为它单独召回。",
    "user_camera": "用户侧画面，不是数字人画面。",
    "avatar_speech_context": "数字人前文音频，仅供理解，不为这段前文重新选择动作。",
    "avatar_speech_audio": "数字人本次目标语音focus，为这段待表达内容选择一个动作。",
}
_FACE_MEDIA = {
    **_MEDIA,
    "avatar_speech_context": "数字人前文音频，仅供理解，不为这段前文重新选择表情。",
    "avatar_speech_audio": "数字人本次目标语音focus，为这段当前表达选择一个面部表情。",
}
_FINAL = {
    ("body", "user_request"): "遵循上述规则，结合数字人人设、本轮用户原始输入和真实动作状态，从 ACTION_CATALOG 中选择数字人本次应做的一个身体动作。只输出所选动作的 code。",
    ("body", "speech_window"): "遵循上述规则，结合数字人人设、本次目标音频 avatar_speech_audio、前文语境和真实动作状态，从 ACTION_CATALOG 中选择数字人本次讲话应配合的一个身体动作。只输出所选动作的 code。",
    ("expression", "user_request"): "遵循上述规则，结合数字人人设、本轮用户原始输入和已知表情状态，从 EXPRESSION_CATALOG 中选择数字人本次应呈现的一个表情；明确能力不支持按上述规则处理。只输出所选项的 code。",
    ("expression", "speech_window"): "遵循上述规则，结合数字人人设、本次目标音频 avatar_speech_audio 的语义与语气及前文语境，从 EXPRESSION_CATALOG 中选择数字人本次讲话应呈现的一个面部表情；明确能力不支持按上述规则处理。只输出所选项的 code。",
}


def selected(request: ActionDecisionRequest, model_id: str, model_version: str) -> bool:
    """Knowledge enforces both section markers on each of the six items.

    The legacy system_prompt can bind the very same model. Never opt it in
    based on the model name, release ID or text supplied by the end user.
    """
    snapshot = request.prompt_snapshot
    if snapshot is None:
        return False
    policy = snapshot.system_prompt
    if "[ACTIVE_CHANNEL]" not in policy or "[DECISION_TASK " not in policy:
        return False
    binding = snapshot.binding
    mode = request.runtime_context.get("decision_mode")
    roles = {item.evidence_role for item in request.media}
    if (
        (binding.model_id, binding.model_version) != (_MODEL, _MODEL)
        or (model_id, model_version) != (_MODEL, _MODEL)
        or request.runtime_context.get("prompt_profile") != PERSONA_AUDIO_PROFILE
        or (request.requested_action is not None and (
            mode != "user_request" or bool(request.media) or bool(request.text)
        ))
        or mode not in ("speech_window", "user_request")
        or policy.count("[ACTIVE_CHANNEL]") != 1
        or policy.count("[DECISION_TASK ") != 1
        or f"[ACTIVE_CHANNEL]\n{request.channel.value}\n" not in policy
        or f"[DECISION_TASK {mode}]" not in policy
        or (mode == "user_request" and "user_audio" not in roles
            and not (request.requested_action or request.text or "").strip())
        or (mode == "speech_window" and (
            ("avatar_speech_audio" not in roles and not (request.avatar_current_text or "").strip())
            or ("user_context_audio" in roles) != ("user_context_audio" in policy)
        ))
    ):
        raise ValueError("R14 audio prompt does not match the model, channel or evidence")
    return True


def catalog_capabilities(model_id: str, model_version: str, mapping_hash: str) -> dict:
    if (model_id, model_version, mapping_hash) != (_MODEL, _MODEL, _MAPPING):
        return {}
    return {"managed_action_catalog": catalog_patch.capabilities()}


def _rows() -> dict[str, dict[str, str]]:
    return catalog_patch.asset(catalog_patch.SOURCE)[1]


@lru_cache(maxsize=4)
def _body_rows(mode: str, usage_asset: str = catalog_patch.DEFAULT_USAGE) -> dict[str, str]:
    """Apply the stage-specific usage column without changing the base catalog."""
    usages = catalog_patch.asset(usage_asset)[1][mode]
    rows = _rows()["body"].copy()
    for code, usage in usages.items():
        if code.startswith("_ctrl") or code not in rows:
            raise ValueError(f"invalid R14 body usage code: {code}")
        if not isinstance(usage, str) or not usage.strip() or any(c in usage for c in "|\r\n"):
            raise ValueError(f"invalid R14 body usage text: {code}")
        key, name, definition, _, boundary = rows[code].split(" | ")
        rows[code] = " | ".join((key, name, definition, usage, boundary))
    return rows


def system_prompt(request: ActionDecisionRequest, catalog: ResolvedCatalog) -> str:
    if catalog.mapping_hash != _MAPPING:
        raise ValueError("R14 audio requires the fixed210 token mapping")
    patch = request.prompt_snapshot.catalog_patch
    usage, edits = catalog_patch.DEFAULT_USAGE, {}
    if patch:
        if request.requested_action is not None:
            raise ValueError("explicit insertions do not use catalog patches")
        usage, edits = catalog_patch.decode(
            patch, request.channel.value, request.runtime_context["decision_mode"]
        )
    # Explicit insertions use the original five columns without stage overrides.
    if request.channel is DecisionChannel.BODY and request.requested_action is None:
        rows = _body_rows(request.runtime_context["decision_mode"], usage)
    else:
        rows = _rows()[request.channel.value]
    if edits:
        rows = catalog_patch.apply(rows, edits)
    tag = "ACTION" if request.channel is DecisionChannel.BODY else "EXPRESSION"
    # Reuse the exact entries (including controls) and ordering of the grammar.
    # Never silently shrink the Agent's candidate list to match the asset.
    lines = [
        request.prompt_snapshot.system_prompt.rstrip("\n"),
        "[CHARACTER_PERSONA]", quoted_text(request.character_prompt or ""),
        f"[{tag}_CATALOG]", _HEADER,
    ]
    for entry in catalog.entries:
        if entry.code not in rows:
            raise ValueError(f"missing R14 catalog description for {entry.code}")
        lines.append(rows[entry.code])
    return "\n".join(lines)


def _json(**fields: str) -> str:
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def user_content(request: ActionDecisionRequest) -> list[dict[str, str]]:
    face = request.channel is DecisionChannel.EXPRESSION
    descriptions = _FACE_MEDIA if face else _MEDIA
    parts = []
    roles = set()
    for item in request.media:
        role = item.evidence_role
        roles.add(role)
        label = _json(source=role, description=descriptions[role])
        parts.extend((
            {"type": "text", "text": "[MEDIA_EVIDENCE]\n" + label + "\n"},
            {"type": "audio" if item.kind == "audio" else "image"},
            {"type": "text", "text": "\n"},
        ))
    mode = request.runtime_context["decision_mode"]
    channel = request.channel.value
    lines = ["[TRUSTED_DECISION_CONTEXT]", _json(channel=channel, decision_mode=mode)]
    if request.requested_action is not None:
        # An explicit insertion is an execution target, not a chat observation.
        catalog = "EXPRESSION_CATALOG" if face else "ACTION_CATALOG"
        lines.extend((
            requested_action_user_section(request.requested_action),
            "[FINAL_TASK]",
            "根据 USER_REQUESTED_ACTION 的原文匹配下一刻明确目标。"
            f"从 {catalog} 中选择能真正完成该目标的一项；没有匹配项按上述规则处理。只输出所选项的 code。",
        ))
        return [{"type": "text", "text": "\n".join(lines)}]
    if mode == "user_request":
        observation = (
            {"audio": "user_audio：本轮用户原始音频，无ASR副本"}
            if "user_audio" in roles else {"typed_text": request.text}
        )
        if "user_camera" in roles:
            observation["images"] = "按时间顺序提供的用户侧画面，不是数字人画面"
        lines.extend(("[USER_OBSERVATION]", _json(**observation)))
    else:
        if request.avatar_current_text is not None:
            lines.extend(("[AVATAR_CURRENT_TEXT]", _json(text=request.avatar_current_text)))
        elif face:
            lines.extend(("[AVATAR_SPEECH_OBSERVATION]",
                          _json(audio="avatar_speech_audio：数字人当前目标语音；前文仅供理解")))
        if request.avatar_history_text is not None:
            lines.extend(("[AVATAR_HISTORY_TEXT]", _json(text=request.avatar_history_text)))
        if "user_context_audio" in roles:
            lines.extend(("[ORIGINAL_USER_CONTEXT]", _json(audio="user_context_audio")))
        elif request.text:
            lines.extend(("[ORIGINAL_USER_CONTEXT]", _json(typed_text=request.text)))
    task = _FINAL[channel, mode]
    if mode == "speech_window" and request.avatar_current_text is not None:
        task = task.replace("本次目标音频 avatar_speech_audio", "本次目标文本 AVATAR_CURRENT_TEXT")
        task = task.replace("的语义与语气", "的语义")
    lines.extend(("[FINAL_TASK]", task))
    parts.append({"type": "text", "text": "\n".join(lines)})
    return parts
