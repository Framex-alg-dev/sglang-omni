# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from deploy.prepare_pro5000_moe import CONFIG, generate

_ROOT = Path(__file__).resolve().parents[3]
_ASSET = _ROOT / "deploy" / "kernel_configs" / "blackwell" / CONFIG.name


def _nearest(configs: dict[int, dict], tokens: int) -> dict:
    # SGLang chooses the nearest key, including between two tuned ranges.
    return configs[min(configs, key=lambda key: abs(key - tokens))]


class TestPro5000MoeProfiles(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name) / "base"
        self.output = Path(temp.name) / "private"
        self.source = self.base / CONFIG
        self.source.parent.mkdir(parents=True)
        # Reproduce the Linux asset even on checkouts with Git autocrlf.
        self.raw = _ASSET.read_bytes().replace(b"\r\n", b"\n")
        self.source.write_bytes(self.raw)

    def test_event_changes_only_single_window_prefills(self) -> None:
        other = self.source.with_name("other.json")
        other.write_bytes(b"{}\n")
        generate(self.base, self.output, profile="event-1115")

        configs = self.output / "configs"
        self.assertEqual(self.source.read_bytes(), self.raw)
        self.assertEqual((configs / CONFIG.parent / other.name).read_bytes(), b"{}\n")
        original = {int(k): v for k, v in json.loads(self.raw).items()}
        raw = (configs / CONFIG).read_bytes()
        tuned = {int(k): v for k, v in json.loads(raw).items()}
        # Cover both sides of every boundary, including the existing 4096–8192 band.
        for tokens in range(1, 60001):
            expected = (
                original[4096] if 1472 <= tokens <= 1664 else _nearest(original, tokens)
            )
            self.assertEqual(_nearest(tuned, tokens), expected, f"tokens={tokens}")

    def test_default_preserves_007_release(self) -> None:
        explicit = self.output.with_name("explicit")
        generate(self.base, self.output)
        generate(self.base, explicit, profile="007")
        raw = (self.output / "configs" / CONFIG).read_bytes()
        self.assertEqual((explicit / "configs" / CONFIG).read_bytes(), raw)
        # Published Linux digest in docs/operations/router_dev_20261216.md.
        self.assertEqual(
            hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
            "36cd4daf46a74f4aca4941fc1daba4b2a425acced2629496bd56fb4dd4302080",
        )

    def test_rejects_unknown_profile(self) -> None:
        with self.assertRaises(ValueError):
            generate(self.base, self.output, profile="unknown")
        self.assertFalse(self.output.exists())

    def test_rejects_changed_source_digest(self) -> None:
        self.source.write_bytes(self.raw + b"\n")
        with self.assertRaises(ValueError):
            generate(self.base, self.output, profile="event-1115")
        self.assertFalse(self.output.exists())

    def test_rejects_separate_down_projection(self) -> None:
        self.source.with_name(CONFIG.stem + "_down.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            generate(self.base, self.output, profile="event-1115")
        self.assertFalse(self.output.exists())

    def test_rejects_existing_or_nested_output(self) -> None:
        self.output.mkdir()
        nested = self.base / "nested"
        for path in (self.output, nested):
            with self.subTest(path=path), self.assertRaises(ValueError):
                generate(self.base, path, profile="event-1115")
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertFalse(nested.exists())
        self.assertEqual(self.source.read_bytes(), self.raw)
