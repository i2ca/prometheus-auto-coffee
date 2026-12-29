"""Fetch only the four fixed-base G1 layers referenced by lw_cafe/robo_unitree.py."""

import hashlib
import subprocess
from pathlib import Path

REVISION = "7df6282bb9524d1bf2f846636e6e9d2f684bbbed"
BASE = "https://huggingface.co/datasets/unitreerobotics/unitree_sim_isaaclab_usds"
MODEL = "assets/robots/g1-29dof-dex3-base-fix-usd"
ROOT = Path(__file__).resolve().parents[1]
LAYER = "configuration/g1_29dof_with_hand_rev_1_0.urdf_"
HASHES = {
    "g1_29dof_with_dex3_base_fix.usd": "d23b9bbc8b59cf20fa1983f55874f855a76e038b9e22eae39542e62be5b4ba3d",
    LAYER + "base.usd": "983430fcf4b46909aeee02091203edff423298d08b6b5f56c85763e302eab098",
    LAYER + "physics.usd": "33266c81f60ad409deb8d61f76e04dce2ec10919536d7e6115a553120540244e",
    LAYER + "sensor.usd": "0e862c49b1c84d142e99c76a6b45a910faef6eea8903bae0317086356458344e",
}


def fetch():
    for name, digest in HASHES.items():
        target = ROOT / ".cache/isaac-assets" / MODEL / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "-o",
                    str(partial),
                    f"{BASE}/resolve/{REVISION}/{MODEL}/{name}",
                ],
                check=True,
            )
            if hashlib.sha256(partial.read_bytes()).hexdigest() != digest:
                raise SystemExit(f"Unexpected download for {name}")
            partial.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Asset differs from the pinned model. Preserving {target}")
        print(f"Verified {name}")


if __name__ == "__main__":
    fetch()
