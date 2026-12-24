# SPDX-License-Identifier: Apache-2.0
import msgpack
import pytest

from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.proto import OmniRequest, StagePayload, SubmitMessage


@pytest.mark.parametrize("workload,shared", [
    ("committed_reply", True),
    ("committed_reply", False),
    ("speculative_reply", True),
    ("action", True),
])
def test_audio_round_trip(workload, shared):
    clips = ["a" * 4096, "b"]
    meta = {"runtime_workload_class": workload, "audios": clips if shared else ["other"]}
    request = OmniRequest(inputs={"audios": clips}, metadata=meta)
    message = SubmitMessage("r", StagePayload("r", request, {}))
    original = msgpack.packb(message.to_dict(), use_bin_type=True)
    wire = serialize_message(message)
    if shared and workload == "committed_reply":
        assert len(wire) < len(original) - 4000
    else:
        assert wire == original
    assert msgpack.packb(message.to_dict(), use_bin_type=True) == original
    restored = deserialize_message(wire).data.request
    assert restored == request
    assert restored.metadata["audios"] is not restored.inputs["audios"]
    assert deserialize_message(original).data.request == request
