"""Create a private SGLANG_MOE_CONFIG_DIR for the tested 007 FP8 deployment."""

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


def generate(base: Path, output: Path) -> None:
    if output.exists() or base.resolve() in output.resolve().parents:
        raise ValueError("Choose a new output directory outside the source tree")
    raw = (base / CONFIG).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected device configuration. Revalidate before tuning.")
    if (base / CONFIG).with_name(CONFIG.stem + "_down.json").exists():
        raise ValueError("Separate down-projection configuration needs validation")
    original = {int(k): v for k, v in json.loads(raw).items()}
    # The installed selector uses the nearest key. Adjacent keys pin both
    # sides of the lower boundary and leave decode and larger batches intact.
    tuned = dict(sorted({
        **original, 1535: original[32], 1536: original[4096], 4095: original[4096]
    }.items()))
    shutil.copytree(base, output / "configs")
    target = output / "configs" / CONFIG
    target.write_text(json.dumps(tuned, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Triton utils configs directory")
    parser.add_argument("output", type=Path, help="New private config root")
    args = parser.parse_args()
    generate(args.base, args.output)
