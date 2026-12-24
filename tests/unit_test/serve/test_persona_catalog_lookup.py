# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from unittest.mock import Mock

from sglang_omni.serve.action_decision import persona_prompt
from sglang_omni.serve.action_decision.catalog import ActionEntry, ResolvedCatalog
from sglang_omni.serve.action_decision.contracts import (
    ActionDecisionRequest,
    DecisionChannel,
)
from sglang_omni.serve.action_decision.speech_window import PERSONA_AUDIO_PROFILE


def test_body_prompt_indexes_only_current_candidates_once(monkeypatch):
    request = ActionDecisionRequest(
        "r", "s", "t", "d", DecisionChannel.BODY, character_prompt="自然回应"
    )
    nod = ActionEntry(
        "1", "1", "2", "点头", "", "_g_a", (1, 2), "action", motion_definition="轻点头"
    )
    wave = replace(
        nod, candidate_id="2", label="挥手", code="_g_b", motion_definition="挥右手"
    )
    catalog = ResolvedCatalog(
        (nod, wave),
        {"prompt_profile": PERSONA_AUDIO_PROFILE, "decision_mode": "user_request"},
        None,
        "v",
        "hash",
        "m",
        "mapping",
    )
    usage = Mock()
    usage.for_entry.side_effect = lambda entry, _: Mock(
        meaning="适用于问好时选择。",
        confusable_candidate_ids=("2",) if entry == nod else ("1",),
    )
    monkeypatch.setattr(persona_prompt, "load_body_usage_scenarios", lambda: usage)
    lookup = Mock(wraps=ResolvedCatalog.by_candidate_id.fget)
    monkeypatch.setattr(ResolvedCatalog, "by_candidate_id", property(lookup))

    def render(current):
        return persona_prompt.build_persona_system_prompt(
            request, current, agent_system_prompt="规则"
        ).splitlines()

    assert render(catalog)[-2:] == [
        "_g_a | 点头 | 轻点头 | 问好 | ≠挥手",
        "_g_b | 挥手 | 挥右手 | 问好 | ≠点头",
    ]
    lookup.assert_called_once_with(catalog)

    restricted = replace(catalog, entries=(nod,))
    lookup.reset_mock()
    assert render(restricted)[-1] == "_g_a | 点头 | 轻点头 | 问好 | ≠相似动作"
    lookup.assert_called_once_with(restricted)
