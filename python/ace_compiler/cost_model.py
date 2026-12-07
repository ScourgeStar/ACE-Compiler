"""Analytical Roofline & Shared-DDR Contention Cost Model for ACE + DDR DIMM-PIM."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class ACEHostConfig:
    """Calibrated host CPU ACE matrix-engine parameters (BF16 default)."""
    clock_ghz: float = 2.0
    num_ace_units: int = 1
    top_issue_interval: float = 2.0   # cycles per TOP2BF16PS (512 BF16 MACs = 1024 FLOPs)
    flops_per_top: int = 1024         # 16x16x2 MACs * 2 FLOPs/MAC for BF16
    ddr_channels: int = 2
    ddr_bw_gb_s_per_channel: float = 19.2  # DDR4-2400 theoretical per channel
    effective_bw_ratio: float = 0.75
    kernel_overhead_ns: float = 200.0

    @property
    def peak_gflops(self) -> float:
        return (self.clock_ghz * self.num_ace_units * self.flops_per_top) / self.top_issue_interval

    @property
    def effective_ddr_bw_gb_s(self) -> float:
        return self.ddr_channels * self.ddr_bw_gb_s_per_channel * self.effective_bw_ratio


@dataclass(frozen=True)
class DDRDIMMPIMConfig:
    """DDR DIMM-level PIM parameters (rank / bank-group granularity)."""
    ddr_channels: int = 2
    ranks_per_channel: int = 2
    bank_groups_per_rank: int = 4
    internal_bw_multiplier: float = 4.0  # aggregate PIM internal BW / external DDR channel BW
    ext_bw_gb_s_per_channel: float = 19.2
    pim_gflops_per_rank: float = 128.0
    cmd_launch_ns: float = 150.0
    sync_reduce_ns: float = 250.0

    @property
    def total_ranks(self) -> int:
        return self.ddr_channels * self.ranks_per_channel

    @property
    def aggregate_internal_bw_gb_s(self) -> float:
        return self.ddr_channels * self.ext_bw_gb_s_per_channel * self.internal_bw_multiplier


def linear_arithmetic_intensity(
    m_eff: int, n_dim: int, k_dim: int, elem_bytes: int = 2
) -> float:
    """Ideal FLOP/Byte for Y[M,N] = X[M,K] * W[N,K]^T assuming cold DRAM weights."""
    flops = 2.0 * m_eff * k_dim * n_dim
    total_bytes = elem_bytes * (k_dim * n_dim + m_eff * k_dim + m_eff * n_dim)
    return flops / max(total_bytes, 1)


def kv_cache_bytes(
    num_layers: int, seq_len: int, num_kv_heads: int, head_dim: int, elem_bytes: int = 2
) -> int:
    """Logical uncompressed K+V cache size in bytes: Q_KV = 2 * L * S * H_KV * d_h * b."""
    return 2 * num_layers * seq_len * num_kv_heads * head_dim * elem_bytes


def estimate_ace_linear_ns(
    m_eff: int, n_dim: int, k_dim: int, host: ACEHostConfig, elem_bytes: int = 2
) -> float:
    """Roofline estimate (ns) for host ACE GEMM/GEMV with tile row utilization penalty."""
    flops = 2.0 * m_eff * k_dim * n_dim
    # ACE 16-row tile pads M to multiples of 16 -> effective compute rate scales with util
    padded_m = ((m_eff + 15) // 16) * 16
    row_util = m_eff / padded_m
    eff_gflops = max(host.peak_gflops * row_util, 1e-6)
    dram_bytes = elem_bytes * (k_dim * n_dim + m_eff * k_dim + m_eff * n_dim)
    t_compute_ns = flops / eff_gflops
    t_mem_ns = dram_bytes / max(host.effective_ddr_bw_gb_s, 1e-6)
    return host.kernel_overhead_ns + max(t_compute_ns, t_mem_ns)


def estimate_ddr_pim_gemv_ns(
    m_eff: int,
    n_dim: int,
    k_dim: int,
    pim: DDRDIMMPIMConfig,
    elem_bytes: int = 2,
    imbalance_factor: float = 1.0,
) -> float:
    """First-order estimate (ns) for output-partitioned DDR DIMM-PIM GEMV."""
    flops = 2.0 * m_eff * k_dim * n_dim
    matrix_bytes = elem_bytes * k_dim * n_dim
    ext_io_bytes = elem_bytes * (m_eff * k_dim + m_eff * n_dim)
    ext_bw = pim.ddr_channels * pim.ext_bw_gb_s_per_channel * 0.75
    t_internal_mem = (matrix_bytes * imbalance_factor) / max(pim.aggregate_internal_bw_gb_s, 1e-6)
    t_internal_comp = (flops * imbalance_factor) / max(pim.total_ranks * pim.pim_gflops_per_rank, 1e-6)
    t_ext_io = ext_io_bytes / max(ext_bw, 1e-6)
    return pim.cmd_launch_ns + max(t_internal_mem, t_internal_comp) + t_ext_io + pim.sync_reduce_ns


def evaluate_overlap_benefit(
    t_serial: float, t_ideal: float, t_shared: float
) -> dict[str, float | bool]:
    """Check shared-DDR overlap condition: (T_serial - T_ideal) > (T_shared - T_ideal)."""
    overlap_headroom = t_serial - t_ideal
    contention_cost = t_shared - t_ideal
    net_gain = t_serial - t_shared
    return {
        "overlap_headroom": overlap_headroom,
        "contention_cost": contention_cost,
        "net_gain": net_gain,
        "speedup": t_serial / max(t_shared, 1e-9),
        "beneficial": overlap_headroom > contention_cost,
    }
