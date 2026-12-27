"""Single source of truth for the compiler-to-runtime target contract.

The target is deliberately small. It describes the ACE + DDR-PIM machine that
the existing addressed runtime can execute. Unsupported combinations are
rejected before MLIR is invoked instead of producing a bundle whose metadata
disagrees with its executable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CompileTarget:
    ddr_channels: int = 4
    pipeline_mode: int = 1
    prefill_channel_mask: int = 3
    pim_channel_mask: int = 12
    adaptive_channel_split: bool = False
    epoch_staged_kv: bool = True
    decode_batch: int = 1
    decode_seq_len: int = 4096
    num_layers: int = 1
    dram_kind: int = 0
    pim_bw_mult: int = 4
    host_extra_ns: int = 0
    l2_bytes: int = 512 * 1024
    full_layer: bool = True
    addressed_decode: bool = True
    host_engine: int = 0

    def validate(self) -> "CompileTarget":
        if self.ddr_channels not in (2, 4, 8, 16):
            raise ValueError("ddr_channels must be 2, 4, 8 or 16")
        if self.pipeline_mode not in (0, 1):
            raise ValueError("the addressed ACE runtime supports pipeline_mode 0 or 1")
        if self.decode_batch <= 0 or self.decode_seq_len <= 0 or self.num_layers <= 0:
            raise ValueError("decode_batch, decode_seq_len and num_layers must be positive")
        if self.dram_kind not in (0, 1):
            raise ValueError("the addressed ACE runtime supports DDR4 or DDR5")
        if self.pim_bw_mult <= 0 or self.host_extra_ns < 0:
            raise ValueError("invalid PIM bandwidth multiplier or host overhead")
        if (self.l2_bytes < 1024 or self.l2_bytes >= 2**32 or
                self.l2_bytes & (self.l2_bytes - 1)):
            raise ValueError("l2_bytes must be a power of two in [1024, 2**32)")
        if self.host_engine != 0:
            raise ValueError(
                "host_engine != 0 requires the unimplemented NPU runtime backend")
        if self.addressed_decode:
            if not self.full_layer:
                raise ValueError("addressed_decode requires full_layer")
            if (self.decode_batch != 1 or self.ddr_channels != 4 or self.dram_kind != 0 or
                    self.pipeline_mode != 1 or self.adaptive_channel_split or
                    not self.epoch_staged_kv):
                raise ValueError(
                    "addressed Decode requires batch=1, DDR5-4ch, mode=1, "
                    "fixed split and epoch-staged KV")
        if self.prefill_channel_mask <= 0 or self.pim_channel_mask <= 0:
            raise ValueError("channel masks must be non-zero")
        all_mask = (1 << self.ddr_channels) - 1
        if (self.prefill_channel_mask | self.pim_channel_mask) & ~all_mask:
            raise ValueError("channel masks exceed ddr_channels")
        return self

    def partition_options(self) -> str:
        """Return options accepted by ACEDDRPIMPartition for this target."""
        self.validate()
        fields = {
            "full-layer": "true" if self.full_layer else "false",
            "pipeline-mode": self.pipeline_mode,
            "adaptive-channel-split": "true" if self.adaptive_channel_split else "false",
            "epoch-staged-kv": "true" if self.epoch_staged_kv else "false",
            "decode-batch": self.decode_batch,
            "decode-seq-len": self.decode_seq_len,
            "num-layers": self.num_layers,
            "ddr-channels": self.ddr_channels,
            "pim-bw-mult": self.pim_bw_mult,
            "dram-kind": self.dram_kind,
            "host-extra-ns": self.host_extra_ns,
        }
        return " ".join(f"{key}={value}" for key, value in fields.items())

    def as_dict(self) -> dict:
        self.validate()
        return asdict(self)

    def validate_for_cfg(self, cfg: dict) -> "CompileTarget":
        self.validate()
        if self.num_layers != int(cfg["num_hidden_layers"]):
            raise ValueError("CompileTarget.num_layers must match the model config")
        max_context = int(cfg["max_position_embeddings"])
        if self.decode_seq_len > max_context:
            raise ValueError("CompileTarget.decode_seq_len exceeds the model context")
        return self


def target_for_build(cfg: dict, placement=None, deployment=None,
                     *, l2_bytes: int = 512 * 1024) -> CompileTarget:
    """Derive a target from a placement/deployment while preserving old defaults."""
    policy = placement.get("policy") if isinstance(placement, dict) else None
    if policy in ("shared", "cpu", "cpu_ace", "grouped", "staggered", "selective"):
        pre, pim = 15, 15
    else:
        pre, pim = 3, 12

    # The addressed compiler currently emits one vector command stream. The
    # runtime may still use a larger queue Decode batch, so keep that runtime
    # choice outside this compile-time target instead of silently changing the
    # generated command stream.
    batch = 1
    mode = 1
    if isinstance(deployment, dict):
        # Addressed Decode still requires mode 1 until the single-prompt
        # command stream is generalized. Keep the runtime slice choice in the
        # deployment metadata and keep this compiler target explicit.
        mode = 1

    return CompileTarget(
        ddr_channels=4,
        pipeline_mode=mode,
        prefill_channel_mask=pre,
        pim_channel_mask=pim,
        adaptive_channel_split=False,
        epoch_staged_kv=True,
        decode_batch=batch,
        decode_seq_len=int(cfg["max_position_embeddings"]),
        num_layers=int(cfg["num_hidden_layers"]),
        dram_kind=0,
        pim_bw_mult=4,
        host_extra_ns=0,
        l2_bytes=int(l2_bytes),
        full_layer=True,
        addressed_decode=True,
        host_engine=0,
    ).validate()
