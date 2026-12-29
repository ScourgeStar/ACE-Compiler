"""Work for ranking generated schedules, separate from measured DRAM traffic."""
from copy import deepcopy
from hashlib import sha256
import json


# Re-express the existing 2P2D rates in the new work units. The two entries
# are (v2 estimated traffic, executed work) of the *same* original M64 build,
# TP4/FFN8, N=256, single panel. No M16 durations enter these ratios.
ANCHOR = {"qkv": (72716288, 86085632), "ffn": (467509248, 711393280),
          "o_proj": (61472768, 61472768), "attn_kv": (2031616, 2031616)}


def loop_work(logical, movement):
    """Count each additional A source read + pack write, and each C store + reload."""
    return logical + 2*movement["a_extra_bytes"] + movement["partial_c_bytes"]


def time_work(stage):
    return stage.get("time_work", stage["dram_read_bytes"] + stage["dram_write_bytes"])


def movement_profile(profile, *, allow_corun=False):
    """Enable timing for the calibrated 7B TP4/FFN8 (and optional TP4/FFN4 co-run) family.

    Multi-panel stream interleaving is outside this calibration. Reject it
    instead of pretending it causes repeated off-chip reads of a weight.
    """
    dims = ("hidden_size", "intermediate_size", "num_q_heads", "num_kv_heads", "head_dim",
            "prefill_ch_mask", "pim_ch_mask", "l2_capacity_bytes")
    if (not profile["mlir_verified"] or profile.get("permuted_shift", 0)
            or tuple(profile[k] for k in dims) != (3584, 18944, 28, 4, 128, 15, 15, 524288)):
        raise ValueError("movement timing requires complete shared 7B MLIR and 512 KiB private L2")
    out = deepcopy(profile)
    out.pop("profile_sha256", None)
    out["version"] = 3
    out["time_model"] = "panel32-loop-work-v1"
    out["anchor_v2_to_work"] = {k: list(v) for k,v in ANCHOR.items()}
    allowed_grids = ((4, 8, 8), (4, 4, 4)) if allow_corun else ((4, 8, 8),)
    for bucket in out["buckets"]:
        grid_key = (bucket["tp_attn"], bucket["tp_ffn"], bucket["stages"]["ffn"]["workers"])
        if grid_key not in allowed_grids:
            raise ValueError("movement timing requires eight workers, TP4/FFN8")
        if grid_key == (4, 4, 4) and bucket["stages"]["qkv"]["workers"] != 4:
            raise ValueError("co-run TP4/FFN4 movement timing requires four active workers")
        for name, stage in bucket["stages"].items():
            movement = stage.get("movement")
            if not movement or movement["extra_stream_weight_bytes"]:
                raise ValueError("movement timing requires verified single-panel loop counts")
            v2, work = ANCHOR[name]
            amount = loop_work(stage["logical_read_bytes"] + stage["logical_write_bytes"], movement)
            stage["time_work"] = amount * v2 / work
    out["profile_sha256"] = sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out
