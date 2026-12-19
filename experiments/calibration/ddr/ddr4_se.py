"""Reuse the inference O3 runner with the same 2 GiB physical geometry."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exp2_pipeline_modes"))
import se_exp2_pipeline_o3 as se


class DDR4Scaled(se.DDR4_2400_16x4):
    # 4 channels x 2 ranks x 16 x4 devices. Keep DDR4-2400 timing.
    device_size = "16MiB"


if __name__ == "__m5_main__":
    se.DDR4_2400_16x4 = DDR4Scaled
    se.main()
