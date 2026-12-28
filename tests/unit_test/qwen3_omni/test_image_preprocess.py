# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Qwen2VLImageProcessor

from sglang_omni.models.qwen3_omni.components.image_preprocess import (
    optimize_image_processor,
)


def processors():
    kwargs = {
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "min_pixels": 1024,
        "max_pixels": 65536,
    }
    base, fast = Qwen2VLImageProcessor(**kwargs), Qwen2VLImageProcessor(**kwargs)
    assert optimize_image_processor(fast)
    return base, fast


@pytest.mark.parametrize(
    "kind",
    ["pil", "numpy", "tensor", "float", "grayscale", "rgba", "mixed", "same_size"],
)
@pytest.mark.parametrize("grouping", [None, False, True])
def test_exact_inputs_and_order(kind, grouping):
    base, fast = processors()
    rng = np.random.default_rng(42)
    array = rng.integers(0, 256, (127, 213, 3), dtype=np.uint8)
    image = Image.fromarray(array)
    value = {
        "pil": image,
        "numpy": array,
        "tensor": torch.from_numpy(array).permute(2, 0, 1),
        "float": array.astype(np.float32),
        "grayscale": image.convert("L"),
        "rgba": image.convert("RGBA"),
        "mixed": [image, image.resize((93, 131)), image],
        "same_size": [image, image],
    }[kind]
    before = array.copy()
    expected = base(images=value, return_tensors="pt", disable_grouping=grouping)
    actual = fast(images=value, return_tensors="pt", disable_grouping=grouping)
    for key in expected:
        assert torch.equal(actual[key], expected[key])
    actual["pixel_values"].zero_()
    assert np.array_equal(array, before)
    # No shared output scratch buffer may corrupt an earlier request.
    again = fast(images=value, return_tensors="pt", disable_grouping=grouping)
    assert torch.equal(again["pixel_values"], expected["pixel_values"])
    assert torch.count_nonzero(actual["pixel_values"]) == 0


@pytest.mark.parametrize(
    "options",
    [
        {"do_resize": False},
        {"do_rescale": False},
        {"do_normalize": False},
        {
            "image_mean": [0.1, 0.2, 0.3],
            "image_std": [0.3, 0.4, 0.5],
            "rescale_factor": 0.0123,
        },
        {"temporal_patch_size": 1},
        {"return_tensors": "np"},
        {"return_tensors": None},
    ],
)
def test_options_and_fallback(options):
    base, fast = processors()
    value = torch.arange(3 * 64 * 96).reshape(3, 64, 96).to(torch.uint8)
    options = {"return_tensors": "pt", **options}
    expected, actual = base(images=value, **options), fast(images=value, **options)
    for key in expected:
        assert np.array_equal(np.asarray(actual[key]), np.asarray(expected[key]))


def test_config_and_opt_out(monkeypatch):
    p = Qwen2VLImageProcessor()
    config = p.to_dict()
    monkeypatch.setenv("SGLANG_OMNI_FAST_IMAGE_PREPROCESS", "0")
    assert not optimize_image_processor(p)
    monkeypatch.delenv("SGLANG_OMNI_FAST_IMAGE_PREPROCESS")
    assert optimize_image_processor(p)
    assert (
        p.rescale_and_normalize.__func__ is Qwen2VLImageProcessor.rescale_and_normalize
    )
    assert p.to_dict() == config
    assert Qwen2VLImageProcessor.from_dict(p.to_dict()).to_dict() == config
    assert "_preprocess" not in p.to_json_string()
    assert not optimize_image_processor(None)


@pytest.mark.parametrize("temporal_patch_size", [1, 2])
@pytest.mark.parametrize("grouping", [False, True])
def test_large_uint8_pack_preserves_channels_and_rounding(
    temporal_patch_size, grouping
):
    kwargs = {
        "patch_size": 16,
        "temporal_patch_size": temporal_patch_size,
        "merge_size": 2,
        "min_pixels": 1024,
        "max_pixels": 1024 * 1024,
    }
    base, fast = Qwen2VLImageProcessor(**kwargs), Qwen2VLImageProcessor(**kwargs)
    assert optimize_image_processor(fast)
    # Above the large-image threshold; distinct channel patterns catch accidental
    # normalization across patch/temporal dimensions instead of color channels.
    values = torch.arange(3 * 384 * 1024).reshape(3, 384, 1024).to(torch.uint8)
    options = {
        "return_tensors": "pt",
        "disable_grouping": grouping,
        "image_mean": [0.17, 0.29, 0.43],
        "image_std": [0.13, 0.37, 0.71],
        "rescale_factor": 0.00392156862745098,
    }
    original = values.clone()
    expected, actual = base(images=values, **options), fast(images=values, **options)
    for key in expected:
        assert torch.equal(actual[key], expected[key])
    assert torch.equal(values, original)


@pytest.mark.parametrize("grouping", [None, False, True])
@pytest.mark.parametrize("count", [2, 5, 6])
def test_reply_frame_sequence_matches_hf(monkeypatch, grouping, count):
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "reply")
    opts = dict(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        min_pixels=1024,
        max_pixels=512 * 1024,
    )
    base, fast = Qwen2VLImageProcessor(**opts), Qwen2VLImageProcessor(**opts)
    assert optimize_image_processor(fast)
    rng = np.random.default_rng(66)
    frames = [
        Image.fromarray(rng.integers(0, 256, (405, 720, 3), dtype=np.uint8))
        for _ in range(count)
    ]
    for inputs in (frames, frames[::-1], frames[:-1] + frames[:1]):
        kwargs = dict(images=inputs, disable_grouping=grouping, return_tensors="pt")
        expected = base(**kwargs)
        actual = fast(**kwargs)
        for key in expected:
            assert torch.equal(actual[key], expected[key])


def test_reply_batch_uses_fast_path_only_for_uniform_frames(monkeypatch):
    from unittest.mock import patch

    _, fast = processors()
    frame = Image.new("RGB", (160, 128))
    with patch.object(
        Qwen2VLImageProcessor, "_preprocess", wraps=Qwen2VLImageProcessor._preprocess
    ) as fallback:
        monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "reply")
        fast(images=[frame] * 5, return_tensors="pt")
        fallback.assert_not_called()
        fast(images=[frame, frame.resize((96, 96))], return_tensors="pt")
        fast(images=[frame] * 6, return_tensors="pt")
        monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "action")
        fast(images=[frame] * 5, return_tensors="pt")
        assert fallback.call_count == 3
