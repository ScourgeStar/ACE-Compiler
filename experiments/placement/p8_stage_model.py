"""P8.1-P2 Stage-Level Event-Driven Joint Performance Model for Shared-DDR5 ACE + PIM.

Replaces the fixed overlap-efficiency extrapolation (which mispredicted 4P28D gating
savings by 12.770 ms MAE) with a physics-based, compiler-feature-driven event simulator
modeling:
  1. Per-stage Prefill DDR bandwidth intensity (Norm, QKV, L2/DRAM-aware Attn, O, Reduce, FFN);
  2. Per-stage Decode PIM active duty and Core-8 uncached ring_y/KV CPU intervals;
  3. Shared-DDR5 rank-blocking slowdown (Prefill loses beta_p_rank * I_P * I_D rate
     during PIM/host contention; Decode PIM bursts and CPU steps inflate via
     alpha_d_pim and alpha_d_cpu), calibrated STRICTLY on shallow 2P2D controls with
     zero fitting to 2P14D, 4P28D, Stage B, or Stage C;
  4. Exact phase-gating policies (serial, basic, legacy_static, dynamic_v1, dynamic_v2)
     plus a compiler decision helper recommend_p8_schedule().
"""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class ModelHardwareParams:
    """Shared-DDR5 contention parameters (calibrated strictly on frozen p8b 2P2D)."""
    # Fraction of a 100%-DDR-bound Prefill stage's progress rate blocked during active PIM bursts.
    beta_p_rank: float = 0.75
    # Decode PIM-active latency inflation per unit Prefill DDR intensity (row-buffer conflicts).
    alpha_d_pim: float = 0.16
    # Decode CPU-side latency inflation (Core-8 uncached ring_y / KV traffic) under Prefill DDR load.
    alpha_d_cpu: float = 0.40
    # Relative DDR contention strength of Core-8 non-PIM CPU steps vs all-channel PIM bursts.
    i_d_cpu: float = 0.15
    # Stage DDR intensities (compiler-observable compute/memory structure).
    i_p_qkv: float = 1.00
    i_p_o: float = 0.90
    i_p_ffn: float = 0.92
    i_p_attn_l2: float = 0.45
    i_p_attn_dram: float = 0.45
    i_p_aux: float = 0.35
    i_p_reduce_o: float = 0.45
    # Dimensionless O_proj / QKV standalone ratio for splitting fused attn_o_us without magic constants.
    o_proj_qkv_ratio: float = 0.55
    # Private L2 capacity per core (bytes) for KV working-set spillover check.
    private_l2_bytes: int = 512 * 1024


@dataclass(frozen=True)
class LayerStageProfile:
    """Per-layer standalone stage timings (us) and compiler/model shape descriptors."""
    norm_us: float
    qkv_us: float
    attn_o_us: float
    reduce_o_us: float
    ffn_us: float
    reduce_down_us: float
    decode_layer_us: float
    pim_active_frac: float
    kv_workset_bytes: int
    p_layers: int
    d_layers: int
    valid_rows: int
    pos_offset: int
    batch_size: int
    kv_sum: int
    gate_eligible: bool
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_q_heads: int = 28
    num_kv_heads: int = 4
    head_dim: int = 128
    p_groups: int = 2
    ffn_groups: int = 1

    @property
    def prefill_layer_us(self) -> float:
        return (self.norm_us + self.qkv_us + self.attn_o_us +
                self.reduce_o_us + self.ffn_us + self.reduce_down_us)


def profile_from_standalone(pre_row: dict, dec_row: dict, spec: dict, cfg: dict) -> LayerStageProfile:
    """Build a 1-layer stage profile directly from measured standalone prefill & decode arms."""
    pl = int(spec["p_layers"])
    dl = int(spec["d_layers"])
    d_1l = dec_row["decode_us"] / dl if dl > 0 else 0.0
    active_frac = min(1.0, max(0.0, (dec_row["active_us"] / dl) / d_1l)) if d_1l > 0 else 0.0

    # Per-core KV working set during Prefill Attention: 1 KV head * (pos + valid) * dh * 2 tensors * 2B
    avg_len = int(spec["pos"]) + int(spec["valid"])
    kv_ws = int(avg_len * int(cfg["head_dim"]) * 2 * 2)
    padded_m = int(spec["padded_m"])
    p_groups = max(1, min(2, padded_m // 16))
    ffn_groups = 1
    kv_sum = sum(int(n) + 1 for n in spec["input_kv"])

    return LayerStageProfile(
        norm_us=pre_row["norm_us"] / pl,
        qkv_us=pre_row["qkv_us"] / pl,
        attn_o_us=pre_row["attn_o_us"] / pl,
        reduce_o_us=pre_row["reduce_o_us"] / pl,
        ffn_us=pre_row["ffn_us"] / pl,
        reduce_down_us=pre_row["reduce_down_us"] / pl,
        decode_layer_us=d_1l,
        pim_active_frac=active_frac,
        kv_workset_bytes=kv_ws,
        p_layers=pl,
        d_layers=dl,
        valid_rows=int(spec["valid"]),
        pos_offset=int(spec["pos"]),
        batch_size=int(spec["batch"]),
        kv_sum=kv_sum,
        gate_eligible=bool(spec["gate"]),
        hidden_size=int(cfg["hidden_size"]),
        intermediate_size=int(cfg["intermediate_size"]),
        num_q_heads=int(cfg["num_attention_heads"]),
        num_kv_heads=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg["head_dim"]),
        p_groups=p_groups,
        ffn_groups=ffn_groups,
    )


def _prefill_stages(prof: LayerStageProfile, hw: ModelHardwareParams):
    """Return list of (name, standalone_us, ddr_intensity, gate_kind) for 1 Prefill layer.
    gate_kind: 'aux' (Norm/Reduce), 'hold' (QKV/O/FFN), 'open' (Attn).
    """
    o_1l = min(prof.qkv_us * hw.o_proj_qkv_ratio, prof.attn_o_us * 0.45) if prof.attn_o_us > 0 else 0.0
    attn_1l = max(0.0, prof.attn_o_us - o_1l)
    spill = max(0.0, min(1.0, (prof.kv_workset_bytes - hw.private_l2_bytes) / float(hw.private_l2_bytes)))
    i_attn = hw.i_p_attn_l2 + spill * (hw.i_p_attn_dram - hw.i_p_attn_l2)
    return [
        ("norm", prof.norm_us, hw.i_p_aux, "aux"),
        ("qkv", prof.qkv_us, hw.i_p_qkv, "hold"),
        ("attn", attn_1l, i_attn, "open"),
        ("o_proj", o_1l, hw.i_p_o, "hold"),
        ("reduce_o", prof.reduce_o_us, hw.i_p_reduce_o, "aux"),
        ("ffn", prof.ffn_us, hw.i_p_ffn, "hold"),
        ("reduce_down", prof.reduce_down_us, hw.i_p_aux, "aux"),
    ]


def _decode_substeps(prof: LayerStageProfile):
    """Split 1 Decode layer into 12 alternating CPU/PIM ring substeps matching
    ace_decode_progress.c (QKV, QK, Softmax+PV, O, Gate+Up, Down).
    """
    d = prof.decode_layer_us
    rho = prof.pim_active_frac
    cpu = 1.0 - rho
    return [
        ("d_qkv_cpu", d * cpu * 0.15, False),
        ("d_qkv_pim", d * rho * 0.12, True),
        ("d_qk_cpu",  d * cpu * 0.15, False),
        ("d_qk_pim",  d * rho * 0.06, True),
        ("d_sm_cpu",  d * cpu * 0.45, False),
        ("d_pv_pim",  d * rho * 0.06, True),
        ("d_o_cpu",   d * cpu * 0.05, False),
        ("d_o_pim",   d * rho * 0.10, True),
        ("d_gu_cpu",  d * cpu * 0.10, False),
        ("d_gu_pim",  d * rho * 0.44, True),
        ("d_dn_cpu",  d * cpu * 0.10, False),
        ("d_dn_pim",  d * rho * 0.22, True),
    ]


def _ctrl_v1_cold_start(prof: LayerStageProfile):
    h, inter = float(prof.hidden_size), float(prof.intermediate_size)
    hq, hkv, dh = float(prof.num_q_heads), float(prof.num_kv_heads), float(prof.head_dim)
    kv = hkv * dh
    w_attn = 2.0 * h * (2.0 * h + 2.0 * kv)
    w_ffn = 6.0 * h * inter
    dram_p = max(1, prof.p_groups) * w_attn + max(1, prof.ffn_groups) * w_ffn
    t_gemm = dram_p / 31500.0
    avg_kv = prof.pos_offset + 0.5 * prof.valid_rows
    t_attn = (prof.valid_rows * hq * avg_kv) * (0.0005 + 0.000006 * dh)
    p_est = t_gemm + t_attn + 38.0
    pim_bytes = 2.0 * (h * (2.0 * h + 2.0 * kv) + 3.0 * h * inter) + 4.0 * kv * prof.kv_sum
    cmds = 7.0 + 2.0 * hkv * prof.batch_size
    d_est = pim_bytes / 380000.0 + cmds * 1.15 + hq * prof.kv_sum * 0.004
    return p_est, d_est


def _ctrl_v1_budget(rem_p: float, rem_d: float, rem_p_layers: int):
    if rem_p <= rem_d or rem_p_layers <= 0 or rem_d >= 0.92 * rem_p:
        return 0.0, 1, 0.0
    slack = rem_p - rem_d
    if rem_d <= 0.55 * rem_p:
        tot = 0.75 * slack
        return tot, 0, tot
    frac = 0.55 if rem_d >= 0.82 * rem_p else 0.70
    tot = frac * slack
    return tot / rem_p_layers, 1, tot


def _stage_slack_v2(rem_p_clean: float, rem_attn: float, rem_d: float) -> float:
    """Exact match to ace_phase_stage_slack() in ace_phase_ctrl.h."""
    overlap_d = max(0.0, rem_d - rem_attn)
    rem_p_cont = rem_p_clean + 0.42 * overlap_d
    d_margin = 1.18 * rem_d
    return max(0.0, rem_p_cont - d_margin)


def _simulate_twotier_v2(prof: LayerStageProfile, p_stages_1l, d_steps_1l,
                         hw: ModelHardwareParams) -> dict:
    """1-to-1 event simulation of Two-Tier Contention-Aware Priority AW-PIM (Controller v2)."""
    p_queue = [(l, name, dur, ip, gkind)
               for l in range(prof.p_layers)
               for (name, dur, ip, gkind) in p_stages_1l if dur > 0]
    d_queue = [(dl, name, dur, is_pim)
               for dl in range(prof.d_layers)
               for (name, dur, is_pim) in d_steps_1l if dur > 0]
    gate_active = prof.gate_eligible and bool(p_queue) and bool(d_queue)
    go_free = not gate_active
    p_est, d_est = _ctrl_v1_cold_start(prof)

    h, inter = float(prof.hidden_size), float(prof.intermediate_size)
    kv = float(prof.num_kv_heads * prof.head_dim)
    dram_qkv_o = max(1, prof.p_groups) * 2.0 * h * (2.0 * h + 2.0 * kv)
    dram_ffn = max(1, prof.ffn_groups) * 6.0 * h * inter
    dram_p = max(1.0, dram_qkv_o + dram_ffn)
    qkv_o_frac = dram_qkv_o / dram_p
    qkv_o_est = p_est * min(0.30, qkv_o_frac * 0.85)
    ffn_est = p_est * min(0.75, (1.0 - qkv_o_frac) * 0.85)
    attn_est = max(10.0, p_est - qkv_o_est - ffn_est)
    p_clean_est = p_est
    d_act_est = d_est

    if not go_free and (dram_p <= float(hw.private_l2_bytes) or
                        prof.d_layers * d_est >= 1.15 * prof.p_layers * p_est):
        go_free = True

    open_aux = 1
    if not go_free:
        init_slack = _stage_slack_v2(prof.p_layers * p_clean_est, prof.p_layers * attn_est,
                                     prof.d_layers * d_act_est)
        open_aux = 0 if init_slack > prof.p_layers * qkv_o_est + ffn_est else 1

    stage_held = False
    stage_cap = float("inf")
    dec_cap = float("inf")
    ffn_held_cur = False
    clean_samples = 0

    def on_stage_enter(sname: str, p_done: int, d_done: int, total_wait: float):
        nonlocal go_free, open_aux, stage_held, stage_cap, ffn_held_cur
        if go_free:
            stage_held = False
            return
        if p_done >= prof.p_layers or d_done >= prof.d_layers:
            go_free = True
            stage_held = False
            return
        if sname == "attn":
            stage_held = False
            return
        if sname in ("norm", "reduce_o", "reduce_down"):
            stage_held = (open_aux == 0)
            return
        rem_pl = prof.p_layers - p_done
        future_pl = rem_pl - 1
        rem_d = (prof.d_layers - d_done) * d_act_est
        if sname in ("qkv", "o_proj"):
            is_o = (sname == "o_proj")
            cur_p = (ffn_est + 0.35 * qkv_o_est) if is_o else p_clean_est
            cur_attn = 0.0 if is_o else attn_est
            slack = _stage_slack_v2(cur_p + future_pl * p_clean_est,
                                    cur_attn + future_pl * attn_est, rem_d)
            if slack <= 0.0:
                go_free = True
                stage_held = False
                return
            open_aux = 0 if slack > rem_pl * qkv_o_est + ffn_est else 1
            stage_held = total_wait < dec_cap - 1e-9
            stage_cap = total_wait + slack
            return
        if sname == "ffn":
            slack = _stage_slack_v2(ffn_est + future_pl * p_clean_est,
                                    future_pl * attn_est, rem_d)
            if slack <= 0.0:
                ffn_held_cur = False
                go_free = True
                stage_held = False
                return
            excess = max(0.0, slack - future_pl * qkv_o_est)
            if excess >= 0.70 * ffn_est and excess > 0.0:
                ffn_held_cur = True
                open_aux = 0 if excess > ffn_est else 1
                stage_held = total_wait < dec_cap - 1e-9
                stage_cap = total_wait + excess
            else:
                ffn_held_cur = False
                open_aux = 1
                stage_held = False

    pi = di = 0
    p_rem = p_queue[0][2] if p_queue else 0.0
    d_rem = d_queue[0][2] if d_queue else 0.0
    t = t_p_done = t_d_done = gate_wait = overlap_pim = 0.0
    p_layer_t0 = d_layer_t0 = d_layer_wait0 = 0.0
    p_layers_done = d_layers_done = 0
    qkv_end_t = attn_end_t = 0.0
    stage_acc = {name: 0.0 for name, _, _, _ in p_stages_1l}

    if p_queue:
        on_stage_enter(p_queue[0][1], 0, 0, 0.0)

    while pi < len(p_queue) or di < len(d_queue):
        if pi < len(p_queue) and di >= len(d_queue):
            _, pname, _, _, _ = p_queue[pi]
            t += p_rem
            stage_acc[pname] += p_rem
            pi += 1
            if pi < len(p_queue):
                p_rem = p_queue[pi][2]
            else:
                t_p_done = t
            continue
        if di < len(d_queue) and pi >= len(p_queue):
            t += d_rem
            di += 1
            if di < len(d_queue):
                d_rem = d_queue[di][2]
            else:
                t_d_done = t
            continue

        pl, pname, _, ip, _ = p_queue[pi]
        dl, _, _, is_pim = d_queue[di]
        eff_cap = min(stage_cap, dec_cap)
        held = (not go_free) and stage_held and (gate_wait < eff_cap - 1e-9)

        if held and is_pim:
            dt = min(p_rem, max(0.0, eff_cap - gate_wait))
            if dt <= 1e-12:
                if gate_wait >= dec_cap - 1e-9:
                    go_free = True
                stage_held = False
                continue
            t += dt
            p_rem -= dt
            stage_acc[pname] += dt
            gate_wait += dt
            if gate_wait >= dec_cap - 1e-9:
                go_free = True
                stage_held = False
        else:
            i_d_eff = 1.0 if is_pim else hw.i_d_cpu
            r_p = max(0.05, 1.0 - hw.beta_p_rank * ip * i_d_eff)
            r_d = 1.0 / (1.0 + (hw.alpha_d_pim if is_pim else hw.alpha_d_cpu) * ip)
            dt = min(p_rem / r_p, d_rem / r_d)
            t += dt
            p_rem -= dt * r_p
            d_rem -= dt * r_d
            stage_acc[pname] += dt
            if is_pim:
                overlap_pim += dt

        if p_rem <= 1e-9:
            if pname == "qkv":
                qkv_end_t = t
            elif pname == "o_proj":
                attn_end_t = t
            pi += 1
            if pname == "attn" and pl == prof.p_layers - 1:
                go_free = True
                stage_held = False
            if pi == len(p_queue) or p_queue[pi][0] != pl:
                p_layers_done += 1
                p_wall = t - p_layer_t0
                if not go_free and qkv_end_t > p_layer_t0 and attn_end_t > qkv_end_t and t > attn_end_t:
                    qkv_d = qkv_end_t - p_layer_t0
                    atno_d = attn_end_t - qkv_end_t
                    ffn_d = t - attn_end_t
                    o_m = min(0.55 * qkv_d, 0.45 * atno_d)
                    qkv_o_m = qkv_d + o_m
                    attn_m = max(100.0, atno_d - o_m)
                    if p_layers_done == 1:
                        qkv_o_est, attn_est = qkv_o_m, attn_m
                    else:
                        qkv_o_est = 0.5 * (qkv_o_est + qkv_o_m)
                        attn_est = 0.5 * (attn_est + attn_m)
                    if ffn_held_cur:
                        if clean_samples == 0:
                            ffn_est, p_clean_est = ffn_d, p_wall
                        else:
                            ffn_est = 0.5 * (ffn_est + ffn_d)
                            p_clean_est = 0.5 * (p_clean_est + p_wall)
                        clean_samples += 1
                    elif ffn_d < ffn_est:
                        ffn_est = ffn_d
                p_layer_t0 = t
                ffn_held_cur = False
            if pi < len(p_queue):
                p_rem = p_queue[pi][2]
                on_stage_enter(p_queue[pi][1], p_layers_done, d_layers_done, gate_wait)
            else:
                t_p_done = t
                go_free = True

        if d_rem <= 1e-9:
            di += 1
            if di == len(d_queue) or d_queue[di][0] != dl:
                d_layers_done += 1
                d_wall = t - d_layer_t0
                d_w = gate_wait - d_layer_wait0
                d_act = max(0.0, d_wall - d_w)
                d_layer_t0 = t
                d_layer_wait0 = gate_wait
                if not go_free:
                    d_act_est = d_act if d_layers_done == 1 else 0.75 * d_act_est + 0.25 * d_act
                    if 1 <= p_layers_done < prof.p_layers and d_layers_done < prof.d_layers:
                        el_p = min(p_clean_est, max(0.0, t - p_layer_t0))
                        rem_pl = prof.p_layers - p_layers_done
                        rem_p = max(0.0, rem_pl * p_clean_est - el_p)
                        rem_attn = (rem_pl - 1) * attn_est
                        rem_d = (prof.d_layers - d_layers_done) * d_act_est
                        sl = _stage_slack_v2(rem_p, rem_attn, rem_d)
                        if sl <= 0.0:
                            dec_cap = gate_wait
                            go_free = True
                            stage_held = False
                        else:
                            dec_cap = min(dec_cap, gate_wait + sl)
            if di < len(d_queue):
                d_rem = d_queue[di][2]
            else:
                t_d_done = t

    return {
        "policy": "dynamic_v2",
        "roi_us": max(t_p_done, t_d_done),
        "prefill_us": t_p_done,
        "decode_us": t_d_done,
        "gate_wait_us": gate_wait,
        "tail_us": max(0.0, t_d_done - t_p_done),
        "overlap_us": overlap_pim,
        "stage_us": stage_acc,
    }


def simulate_epoch(prof: LayerStageProfile, policy: str,
                   hw: Optional[ModelHardwareParams] = None) -> dict:
    """Event-driven stage-level simulation of one paired Prefill + Decode epoch.

    Supported policies: 'serial', 'basic', 'legacy_static', 'dynamic_v1', 'dynamic_v2'.
    """
    if hw is None:
        hw = ModelHardwareParams()
    p_stages_1l = _prefill_stages(prof, hw)
    d_steps_1l = _decode_substeps(prof)
    p_tot_standalone = prof.p_layers * prof.prefill_layer_us
    d_tot_standalone = prof.d_layers * prof.decode_layer_us

    if policy == "serial":
        return {
            "policy": policy,
            "roi_us": p_tot_standalone + d_tot_standalone,
            "prefill_us": p_tot_standalone,
            "decode_us": d_tot_standalone,
            "gate_wait_us": 0.0,
            "tail_us": 0.0,
            "overlap_us": 0.0,
            "stage_us": {k: v * prof.p_layers for k, v, _, _ in p_stages_1l},
        }
    if policy == "dynamic_v2":
        return _simulate_twotier_v2(prof, p_stages_1l, d_steps_1l, hw)
    if policy not in ("basic", "legacy_static", "dynamic_v1"):
        raise ValueError(f"unsupported policy: {policy}")

    p_queue = [(l, name, dur, ip, gkind)
               for l in range(prof.p_layers)
               for (name, dur, ip, gkind) in p_stages_1l if dur > 0]
    d_queue = [(dl, name, dur, is_pim)
               for dl in range(prof.d_layers)
               for (name, dur, is_pim) in d_steps_1l if dur > 0]

    gate_active = (policy in ("legacy_static", "dynamic_v1", "dynamic_v2")) and prof.gate_eligible
    go_free = (not gate_active) or (not p_queue) or (not d_queue)
    open_aux = 1
    layer_bud = float("inf")
    total_bud = float("inf")
    dec_cap = float("inf")
    p_est, d_est = _ctrl_v1_cold_start(prof)
    if policy == "legacy_static" and not go_free:
        open_aux = 0
    elif policy in ("dynamic_v1", "dynamic_v2") and not go_free:
        est_tp = prof.p_layers * p_est
        est_td = prof.d_layers * d_est
        if est_td >= 1.15 * est_tp:
            go_free = True
            layer_bud = total_bud = 0.0
        elif est_tp > est_td:
            if policy == "dynamic_v1":
                layer_bud, open_aux, total_bud = _ctrl_v1_budget(est_tp, est_td, prof.p_layers)
            else:
                layer_bud, open_aux, total_bud = _ctrl_v2_budget(est_tp, est_td, prof.p_layers)
        else:
            layer_bud = total_bud = 0.0

    pi = di = 0
    p_rem = p_queue[0][2] if p_queue else 0.0
    d_rem = d_queue[0][2] if d_queue else 0.0
    t = t_p_done = t_d_done = gate_wait = overlap_pim = 0.0
    layer_wait_used = total_wait_used = 0.0
    p_layer_t0 = d_layer_t0 = d_layer_wait0 = 0.0
    p_layers_done = d_layers_done = 0
    stage_acc = {name: 0.0 for name, _, _, _ in p_stages_1l}

    while pi < len(p_queue) or di < len(d_queue):
        p_alive = pi < len(p_queue)
        d_alive = di < len(d_queue)

        if p_alive and not d_alive:
            _, pname, _, _, _ = p_queue[pi]
            t += p_rem
            stage_acc[pname] += p_rem
            pi += 1
            if pi < len(p_queue):
                p_rem = p_queue[pi][2]
            else:
                t_p_done = t
            continue

        if d_alive and not p_alive:
            t += d_rem
            di += 1
            if di < len(d_queue):
                d_rem = d_queue[di][2]
            else:
                t_d_done = t
            continue

        pl, pname, _, ip, gkind = p_queue[pi]
        dl, _, _, is_pim = d_queue[di]
        eff_tot = min(total_bud, dec_cap)
        if not go_free and gate_active:
            held = False if gkind == "open" else (open_aux == 0 if gkind == "aux" else True)
            if held and policy in ("dynamic_v1", "dynamic_v2"):
                if layer_bud <= 0.0 or layer_wait_used >= layer_bud - 1e-9 or total_wait_used >= eff_tot - 1e-9:
                    held = False
        else:
            held = False

        if held and is_pim:
            if policy in ("dynamic_v1", "dynamic_v2"):
                dt_bud = min(max(0.0, layer_bud - layer_wait_used), max(0.0, eff_tot - total_wait_used))
            else:
                dt_bud = float("inf")
            dt = min(p_rem, dt_bud)
            if dt <= 1e-12:
                if total_wait_used >= eff_tot - 1e-9:
                    go_free = True
                i_d_eff = 1.0
                r_p = max(0.05, 1.0 - hw.beta_p_rank * ip * i_d_eff)
                r_d = 1.0 / (1.0 + hw.alpha_d_pim * ip)
                dt = min(p_rem / r_p, d_rem / r_d)
                t += dt
                p_rem -= dt * r_p
                d_rem -= dt * r_d
                stage_acc[pname] += dt
                overlap_pim += dt
            else:
                t += dt
                p_rem -= dt
                stage_acc[pname] += dt
                gate_wait += dt
                layer_wait_used += dt
                total_wait_used += dt
                if dt_bud <= p_rem + dt and total_wait_used >= eff_tot - 1e-9:
                    go_free = True
        else:
            i_d_eff = 1.0 if is_pim else hw.i_d_cpu
            r_p = max(0.05, 1.0 - hw.beta_p_rank * ip * i_d_eff)
            r_d = 1.0 / (1.0 + (hw.alpha_d_pim if is_pim else hw.alpha_d_cpu) * ip)
            dt = min(p_rem / r_p, d_rem / r_d)
            t += dt
            p_rem -= dt * r_p
            d_rem -= dt * r_d
            stage_acc[pname] += dt
            if is_pim:
                overlap_pim += dt

        if p_rem <= 1e-9:
            pi += 1
            if pname == "attn" and pl == prof.p_layers - 1:
                go_free = True
            if pi == len(p_queue) or p_queue[pi][0] != pl:
                p_layers_done += 1
                p_wall = t - p_layer_t0
                p_layer_t0 = t
                if not go_free and policy in ("dynamic_v1", "dynamic_v2"):
                    p_est = p_wall if p_layers_done == 1 else 0.5 * (p_est + p_wall)
                    rem_pl = prof.p_layers - p_layers_done
                    if rem_pl <= 0 or d_layers_done >= prof.d_layers:
                        go_free = True
                    else:
                        rem_p = rem_pl * p_est
                        rem_d = (prof.d_layers - d_layers_done) * d_est
                        if policy == "dynamic_v1":
                            lb, aux, rt = _ctrl_v1_budget(rem_p, rem_d, rem_pl)
                        else:
                            lb, aux, rt = _ctrl_v2_budget(rem_p, rem_d, rem_pl)
                        layer_wait_used = 0.0
                        if rt <= 0.0:
                            go_free = True
                            layer_bud = 0.0
                            total_bud = total_wait_used
                            open_aux = 1
                        else:
                            open_aux = aux
                            layer_bud = lb
                            total_bud = total_wait_used + rt
            if pi < len(p_queue):
                p_rem = p_queue[pi][2]
            else:
                t_p_done = t
                go_free = True

        if d_rem <= 1e-9:
            di += 1
            if di == len(d_queue) or d_queue[di][0] != dl:
                d_layers_done += 1
                d_wall = t - d_layer_t0
                d_w = total_wait_used - d_layer_wait0
                d_act = max(0.0, d_wall - d_w)
                d_layer_t0 = t
                d_layer_wait0 = total_wait_used
                if not go_free and policy in ("dynamic_v1", "dynamic_v2"):
                    d_est = d_act if d_layers_done == 1 else 0.75 * d_est + 0.25 * d_act
                    if 1 <= p_layers_done < prof.p_layers and d_layers_done < prof.d_layers:
                        el_p = min(p_est, max(0.0, t - p_layer_t0))
                        rem_pl = prof.p_layers - p_layers_done
                        rem_p = rem_pl * p_est - el_p
                        rem_d = (prof.d_layers - d_layers_done) * d_est
                        if policy == "dynamic_v1":
                            _, _, rt = _ctrl_v1_budget(rem_p, rem_d, rem_pl)
                        else:
                            _, _, rt = _ctrl_v2_budget(rem_p, rem_d, rem_pl)
                        if rt <= 0.0:
                            dec_cap = total_wait_used
                            go_free = True
                        else:
                            dec_cap = min(dec_cap, total_wait_used + rt)
            if di < len(d_queue):
                d_rem = d_queue[di][2]
            else:
                t_d_done = t

    roi_us = max(t_p_done, t_d_done)
    return {
        "policy": policy,
        "roi_us": roi_us,
        "prefill_us": t_p_done,
        "decode_us": t_d_done,
        "gate_wait_us": gate_wait,
        "tail_us": max(0.0, t_d_done - t_p_done),
        "overlap_us": overlap_pim,
        "stage_us": stage_acc,
    }


def calibrate_2p2d(report_path: Path, aware_policy: str = "legacy_static",
                   cal_cases: Iterable[str] = ("moderate_2p2d", "long_2p2d")) -> tuple[ModelHardwareParams, float]:
    """Calibrate shared-DDR5 contention parameters STRICTLY on shallow 2P2D controls.

    Zero access to 2P14D, 4P28D, Stage B, or Stage C data.
    """
    data = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    specs = {s["case"]: s for s in data["specs"]}
    by_case = {}
    for row in data["rows"]:
        by_case.setdefault(row["case"], {})[row["arm"]] = row

    profs = {
        c: profile_from_standalone(by_case[c]["prefill"], by_case[c]["decode"], specs[c], cfg)
        for c in cal_cases
    }
    best_loss = float("inf")
    best_hw = ModelHardwareParams()
    for bp in (0.70, 0.75, 0.80, 0.85, 0.90):
        for adp in (0.16, 0.22, 0.28):
            for adc in (0.40, 0.55, 0.70):
                for ial2 in (0.25, 0.35, 0.45):
                    for iadr in (0.35, 0.45, 0.55):
                        if iadr < ial2:
                            continue
                        for idc in (0.15, 0.22, 0.30):
                            hw = ModelHardwareParams(
                                beta_p_rank=bp, alpha_d_pim=adp, alpha_d_cpu=adc,
                                i_d_cpu=idc, i_p_attn_l2=ial2, i_p_attn_dram=iadr,
                            )
                            loss = 0.0
                            for c, prof in profs.items():
                                pb = simulate_epoch(prof, "basic", hw)
                                pa = simulate_epoch(prof, aware_policy, hw)
                                mb, ma = by_case[c]["basic"], by_case[c]["aware"]
                                loss += abs(pb["prefill_us"] - mb["prefill_us"])
                                loss += abs(pb["decode_us"] - mb["decode_us"])
                                loss += abs(pa["prefill_us"] - ma["prefill_us"])
                                loss += abs(pa["decode_us"] - ma["decode_us"])
                            if loss < best_loss:
                                best_loss = loss
                                best_hw = hw
    return best_hw, best_loss


def recommend_p8_schedule(prof: LayerStageProfile,
                          hw: Optional[ModelHardwareParams] = None,
                          policies: tuple[str, ...] = ("serial", "basic", "dynamic_v2"),
                          min_gate_gain_frac: float = 0.005) -> dict:
    """Compiler scheduling decision helper powered by the stage-level event model.

    Simulates candidate policies and selects the lowest-ROI schedule, preferring
    un-gated 'basic' unless a gated policy beats 'basic' by at least min_gate_gain_frac.
    """
    sims = {p: simulate_epoch(prof, p, hw) for p in policies}
    best_pol = min(policies, key=lambda p: sims[p]["roi_us"])
    if best_pol not in ("serial", "basic") and "basic" in sims:
        gain_frac = (sims["basic"]["roi_us"] - sims[best_pol]["roi_us"]) / max(1.0, sims["basic"]["roi_us"])
        if gain_frac < min_gate_gain_frac:
            best_pol = "basic"
    return {
        "selected_policy": best_pol,
        "selected_roi_us": sims[best_pol]["roi_us"],
        "candidates": {p: {k: round(v, 3) if isinstance(v, float) else v
                           for k, v in r.items() if k != "stage_us"}
                       for p, r in sims.items()},
    }


def evaluate_archive(report_path: Path, aware_policy: str = "dynamic_v1",
                     hw: Optional[ModelHardwareParams] = None) -> dict:
    """Evaluate zero-shot predictions against a complete Stage A/B P8 JSON report."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    specs = {s["case"]: s for s in data["specs"]}
    by_case = {}
    for row in data["rows"]:
        by_case.setdefault(row["case"], {})[row["arm"]] = row

    out = {"report": str(report_path), "aware_policy": aware_policy, "cases": {}}
    errs_basic, errs_aware, errs_delta = [], [], []
    errs_4p28d_delta = []
    for cname, arms in by_case.items():
        if not {"prefill", "decode", "basic", "aware"} <= arms.keys():
            continue
        prof = profile_from_standalone(arms["prefill"], arms["decode"], specs[cname], cfg)
        pb = simulate_epoch(prof, "basic", hw)
        pa = simulate_epoch(prof, aware_policy, hw)
        mb = arms["basic"]["roi_us"]
        ma = arms["aware"]["roi_us"]
        pred_delta = pb["roi_us"] - pa["roi_us"]
        meas_delta = mb - ma
        eb = pb["roi_us"] - mb
        ea = pa["roi_us"] - ma
        ed = pred_delta - meas_delta
        errs_basic.append(abs(eb))
        errs_aware.append(abs(ea))
        errs_delta.append(abs(ed))
        if specs[cname]["p_layers"] == 4 and specs[cname]["d_layers"] == 28:
            errs_4p28d_delta.append(abs(ed))
        out["cases"][cname] = {
            "meas_basic_ms": round(mb / 1e3, 3),
            "pred_basic_ms": round(pb["roi_us"] / 1e3, 3),
            "err_basic_ms": round(eb / 1e3, 3),
            "meas_aware_ms": round(ma / 1e3, 3),
            "pred_aware_ms": round(pa["roi_us"] / 1e3, 3),
            "err_aware_ms": round(ea / 1e3, 3),
            "meas_delta_ms": round(meas_delta / 1e3, 3),
            "pred_delta_ms": round(pred_delta / 1e3, 3),
            "err_delta_ms": round(ed / 1e3, 3),
            "meas_gwait_ms": round(arms["aware"]["gate_wait_us"] / 1e3, 3),
            "pred_gwait_ms": round(pa["gate_wait_us"] / 1e3, 3),
            "pred_tail_ms": round(pa["tail_us"] / 1e3, 3),
        }
    n = len(errs_delta) or 1
    out["summary"] = {
        "cases": len(errs_delta),
        "basic_mae_ms": round(sum(errs_basic) / n / 1e3, 3),
        "aware_mae_ms": round(sum(errs_aware) / n / 1e3, 3),
        "delta_mae_ms": round(sum(errs_delta) / n / 1e3, 3),
        "delta_mae_4p28d_ms": (round(sum(errs_4p28d_delta) / len(errs_4p28d_delta) / 1e3, 3)
                               if errs_4p28d_delta else None),
    }
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 p8_stage_model.py <report.json> [legacy_static|dynamic_v1|dynamic_v2] [--cal2p2d <base.json>]")
        raise SystemExit(2)
    pol = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "dynamic_v1"
    hw = ModelHardwareParams()
    if "--cal2p2d" in sys.argv:
        cal_path = Path(sys.argv[sys.argv.index("--cal2p2d") + 1])
        hw, _ = calibrate_2p2d(cal_path, "legacy_static")
    res = evaluate_archive(Path(sys.argv[1]), pol, hw)
    print(json.dumps(res, indent=2))
