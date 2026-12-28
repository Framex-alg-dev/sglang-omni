"""Create a private SGLANG_MOE_CONFIG_DIR for a PRO 5000 FP8 deployment."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

CONFIG = Path("triton_3_6_0") / (
    "E=128,N=768,device_name=NVIDIA_RTX_PRO_5000_72GB_Blackwell,"
    "dtype=fp8_w8a8,block_shape=[128, 128].json"
)
BASE_SHA = "2fa0231b702bca75e1998e2e50d703babe37941620ea575ef485e5eb7a671e48"
PROFILES = ("007", "event-1115")


def generate(base: Path, output: Path, *, profile: str = "007") -> None:
    if profile not in PROFILES:
        raise ValueError(f"Unknown MoE profile: {profile}")
    if output.exists() or base.resolve() in output.resolve().parents:
        raise ValueError("Choose a new output directory outside the source tree")
    raw = (base / CONFIG).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected device configuration. Revalidate before tuning.")
    if (base / CONFIG).with_name(CONFIG.stem + "_down.json").exists():
        raise ValueError("Separate down-projection configuration needs validation")
    original = {int(k): v for k, v in json.loads(raw).items()}
    # SGLang selects the nearest key. Pin both sides of each transition.
    small, large = original[32], original[4096]
    if profile == "event-1115":
        # Single-window Event prefills add 1499 or 1639 tokens. Restore the
        # original tile above this band, including for multi-window batches.
        overrides = {1471: small, 1472: large, 1664: large, 1665: small}
    else:
        overrides = {1535: small, 1536: large, 4095: large}
    tuned = dict(sorted({**original, **overrides}.items()))
    shutil.copytree(base, output / "configs")
    target = output / "configs" / CONFIG
    target.write_text(json.dumps(tuned, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Triton utils configs directory")
    parser.add_argument("output", type=Path, help="New private config root")
    parser.add_argument("--profile", choices=PROFILES, default="007")
    args = parser.parse_args()
    generate(args.base, args.output, profile=args.profile)
