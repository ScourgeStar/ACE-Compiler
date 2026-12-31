"""Unified compile-target, bundle artifact, and gem5 configuration binding verifier (P95).

Binds and cross-checks four layers of the ACE–PIM co-optimization contract:
  1. Unified compiler plan (`compiler_plan.json`) canonical SHA-256 and target descriptors
     (`paired_gqa_tp8`, `l2_bytes`, `l2_ways`, `l2_streaming_policy`,
      `streaming_bypass_region`, `ddr_pim_arbitration`, `selected_m64_ffn`).
  2. Post-lowering receipt (`unified_compiler_receipt.json`) and binary manifest
     (`p94_manifest.json` + ELF SHA-256).
  3. Pre-launch simulator CLI flags (`se_ace_pim.py` launch arguments).
  4. Realized `gem5` hardware hierarchy (`config.ini`, `summary.json`) and guest runtime
     execution telemetry (`guest.bin` `ACE_TP_JSON`).

CLI usage:
  python -m ace_compiler.target_binding BUNDLE_DIR [GEM5_RUN_DIR]

Run verification uses the original calib_runs/ or eval_runs/ directory
and the corresponding *_cases.json. A bundle alone verifies its own files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Sequence


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_p95_bundle_contract(bundle_dir: Path) -> dict:
    """Verify internal digest, target policy, paired-TP8 grid, and binary bindings of a bundle."""
    bundle_dir = Path(bundle_dir)
    plan = _load_json(bundle_dir / "compiler_plan.json")
    rec = _load_json(bundle_dir / "unified_compiler_receipt.json")
    manifest = _load_json(bundle_dir / "p94_manifest.json")

    recorded_sha = plan.get("sha256")
    payload = {k: v for k, v in plan.items() if k != "sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_sha = hashlib.sha256(canonical).hexdigest()
    if (recorded_sha != actual_sha
            or recorded_sha != rec.get("compiler_plan_sha256")
            or recorded_sha != manifest.get("compiler_plan_sha256")):
        raise ValueError(
            f"Inconsistent compiler_plan.json digest: plan={recorded_sha}, "
            f"canonical={actual_sha}, receipt={rec.get('compiler_plan_sha256')}, "
            f"manifest={manifest.get('compiler_plan_sha256')}"
        )

    for bin_name, sha_key in (
        ("ace-p94-gem5", "gem5_sha256"),
        ("ace-p94-sde", "sde_sha256"),
        ("ace-p94-host", "host_sha256"),
    ):
        bin_path = bundle_dir / bin_name
        if sha_key == "gem5_sha256" or sha_key in manifest or bin_path.exists():
            if not bin_path.is_file() or _file_sha256(bin_path) != manifest.get(sha_key):
                raise ValueError(f"{bin_name} missing or SHA-256 does not match p94_manifest.json")

    target = plan["target"]
    variants = plan["prefill"]["tensor_variants"]
    policy = target.get("l2_streaming_policy", "lru")
    if policy not in ("streaming_bypass_brrip", "lru"):
        raise ValueError(f"Unsupported l2_streaming_policy: {policy!r}")

    expected_region = "pim_weight_window" if policy == "streaming_bypass_brrip" else "none"
    if target.get("streaming_bypass_region", "none") != expected_region:
        raise ValueError(
            f"streaming_bypass_region {target.get('streaming_bypass_region')!r} "
            f"disagrees with policy {policy!r}"
        )

    m64_sel = variants["fused_ffn_by_local_m"]["64"]["selected"]
    if rec.get("selected_m64_ffn_kernel") != m64_sel or manifest.get("selected_m64_ffn_kernel") != m64_sel:
        raise ValueError("M=64 FFN kernel selection disagrees across plan, receipt, and manifest")
    if rec.get("target_cache_policy") != policy or manifest.get("target_cache_policy") != policy:
        raise ValueError("Target L2 cache policy disagrees across plan, receipt, and manifest")

    if variants.get("paired_gqa_tp8") is True:
        if (variants.get("tp_attn"), variants.get("tp_ffn")) != (8, 8):
            raise ValueError("paired_gqa_tp8 bundle must bind tp_attn == 8 and tp_ffn == 8")
        if (manifest.get("tp"), manifest.get("ffn_tp")) != (8, 8):
            raise ValueError("p94_manifest.json TP degrees disagree with paired_gqa_tp8 plan")

    return {
        "plan_sha256": recorded_sha,
        "guest_sha256": manifest.get("gem5_sha256", ""),
        "paired_gqa_tp8": bool(variants.get("paired_gqa_tp8", False)),
        "l2_streaming_policy": policy,
        "streaming_bypass_region": target.get("streaming_bypass_region", "none"),
        "ddr_pim_arbitration": target.get("ddr_pim_arbitration", "default"),
        "selected_m64_ffn": m64_sel,
    }


def verify_p95_launch_args(bundle_dir: Path, se_args: Sequence[str]) -> dict:
    """Pre-launch check that `se_ace_pim.py` CLI flags satisfy the bundle's `CompileTarget`."""
    info = verify_p95_bundle_contract(bundle_dir)
    plan = _load_json(Path(bundle_dir) / "compiler_plan.json")
    target = plan["target"]
    args = list(se_args)

    def _has(flag: str) -> bool:
        return flag in args

    def _val(flag: str, default: str | None = None) -> str | None:
        if flag not in args:
            return default
        idx = args.index(flag)
        if idx + 1 >= len(args):
            raise ValueError(f"Missing argument value after {flag}")
        return args[idx + 1]

    errors: list[str] = []
    if bool(target["addressed_decode"]) != _has("--addressed-pim"):
        errors.append("addressed_decode mismatches --addressed-pim")
    if _val("--dram") != f"ddr5_{int(target['ddr_channels'])}ch":
        errors.append(f"--dram {_val('--dram')!r} != 'ddr5_{int(target['ddr_channels'])}ch'")
    if _val("--placement") != "shared_ddr":
        errors.append(f"--placement {_val('--placement')!r} != 'shared_ddr'")
    if not _has("--private-l2"):
        errors.append("missing --private-l2 for per-core private L2 target")
    if info["paired_gqa_tp8"] and int(_val("--num-cores", "0") or 0) < 9:
        errors.append("paired_gqa_tp8 + dedicated Decode worker requires --num-cores >= 9")

    policy = info["l2_streaming_policy"]
    if policy == "streaming_bypass_brrip":
        if not _has("--l2-hint-brrip"):
            errors.append("streaming_bypass_brrip target requires --l2-hint-brrip")
        if _has("--l2-weight-reuse"):
            errors.append("M<=64 streaming_bypass_brrip target requires hit_priority=false (no --l2-weight-reuse)")
        win_base = int(_val("--pim-window-base", "0") or 0)
        win_bytes = int(_val("--pim-window-bytes", "0") or 0)
        if win_base <= 0 or win_bytes <= 0:
            errors.append("pim_weight_window streaming region requires positive --pim-window-base and --pim-window-bytes")
    elif _has("--l2-hint-brrip"):
        errors.append("plain lru target must not pass --l2-hint-brrip")

    if info["ddr_pim_arbitration"] == "doorbell_dynamic_qos":
        if _has("--pim-rank-stagger"):
            errors.append("doorbell_dynamic_qos forbids static CLI --pim-rank-stagger")
        if int(_val("--pim-host-turn-ns", "0") or 0) != 0:
            errors.append("doorbell_dynamic_qos requires initial CLI --pim-host-turn-ns == 0")

    if errors:
        raise ValueError(f"Launch arguments disagree with CompileTarget ({len(errors)}): " + " | ".join(errors))
    return dict(info, launch_args_verified=True)


def verify_p95_gem5_run(bundle_dir: Path, run_dir: Path) -> dict:
    """Verify a completed gem5 O3 run directory (`summary.json`, `config.ini`, `guest.bin`) against its bundle."""
    bundle_dir = Path(bundle_dir)
    run_dir = Path(run_dir)
    info = verify_p95_bundle_contract(bundle_dir)
    plan = _load_json(bundle_dir / "compiler_plan.json")
    target = plan["target"]
    variants = plan["prefill"]["tensor_variants"]
    rec = _load_json(bundle_dir / "unified_compiler_receipt.json")
    manifest = _load_json(bundle_dir / "p94_manifest.json")

    # The same compiler plan can produce different guest executables. Match
    # against the pre-launch case, independently of the proposed bundle.
    stage = {"calib_runs": "calib", "eval_runs": "eval"}.get(run_dir.parent.name)
    if stage is None:
        raise ValueError("Expected original calib_runs/ or eval_runs/ path and case list")
    cases = _load_json(run_dir.parent.parent / f"{stage}_cases.json")
    matches = [c for c in cases if f"{c['index']:02d}_{c['name']}" == run_dir.name]
    if len(matches) != 1:
        raise ValueError(f"Expected one recorded case for {run_dir.name}")
    case = matches[0]
    if case["guest_sha256"] != manifest["gem5_sha256"]:
        raise ValueError(f"Case guest SHA-256 mismatch for {run_dir.name}")

    sm = _load_json(run_dir / "summary.json")
    ini: dict[str, dict[str, str]] = {}
    sec: dict[str, str] = {}
    for line in (run_dir / "config.ini").read_text(encoding="utf-8").splitlines():
        if line.startswith("[") and line.endswith("]"):
            sec = ini.setdefault(line.strip("[]"), {})
        elif "=" in line:
            k, v = line.split("=", 1)
            sec[k] = v

    guest_lines = (run_dir / "guest.bin").read_text(encoding="utf-8", errors="replace").splitlines()
    jline = next((ln[12:] for ln in guest_lines if ln.startswith("ACE_TP_JSON ")), None)
    if jline is None:
        raise ValueError(f"Missing ACE_TP_JSON line in {run_dir / 'guest.bin'}")
    guest = json.loads(jline)

    errors: list[str] = []

    def expect(name: str, actual, want) -> None:
        if actual != want:
            errors.append(f"{name}: {actual!r} != {want!r}")

    # Only compare recorded paths to each other. Moving the entire archive
    # is safe, since the supplied ELF is checked by content.
    expect("executable", {s["executable"] for s in ini.values() if "executable" in s},
           {case["guest"]})
    expect("command", {s["cmd"] for s in ini.values() if "cmd" in s},
           {" ".join([case["guest"], *case["guest_args"]])})
    expect("guest arguments", sm.get("guest_args"), case["guest_args"])
    expect("policy mode", guest.get("raw_mode"), case["guest_args"][0])
    expect("paired_gqa_tp8", variants.get("paired_gqa_tp8"), True)
    expect("TP", guest.get("tp"), variants["tp_attn"])
    expect("FFN TP", guest.get("ffn_tp"), variants["tp_ffn"])
    expect("single-read", guest.get("tp8_single_read"), 1)
    expect("addressed", sm.get("addressed_pim"), target["addressed_decode"])
    expect("cores", sm.get("num_cores"), 9)
    expect("private L2", sm.get("private_l2"), True)
    expect("shared DDR", sm.get("placement"), "shared_ddr")
    expect(
        "channels",
        sum(bool(re.fullmatch(r"board\.memory\.mem_ctrl\d+\.dram", s)) for s in ini),
        target["ddr_channels"],
    )

    m64 = variants["fused_ffn_by_local_m"]["64"]["selected"]
    expect("receipt FFN", rec.get("selected_m64_ffn_kernel"), m64)
    expect("guest FFN", guest.get("selected_m64_ffn"), m64)
    expect("receipt cache policy", rec.get("target_cache_policy"), target["l2_streaming_policy"])
    expect("guest cache policy", guest.get("target_cache_policy"), target["l2_streaming_policy"])
    expect("target arbitration", target.get("ddr_pim_arbitration"), "doorbell_dynamic_qos")
    expect("doorbell type", ini.get("board.cache_hierarchy.pim_doorbell", {}).get("type"), "AcePimDoorbell")

    for ch in range(int(target["ddr_channels"])):
        dram = ini.get(f"board.memory.mem_ctrl{ch}.dram", {})
        expect("rank count", int(dram.get("ranks_per_channel", "0")), 2)
        expect("initial stagger", dram.get("pim_rank_stagger"), "false")
        expect("initial turn", dram.get("pim_host_turn_window"), "0")

    policy = target["l2_streaming_policy"]
    for cid in range(int(sm["num_cores"])):
        key = f"board.cache_hierarchy.l2caches{cid}"
        l2 = ini.get(key, {})
        rp = ini.get(key + ".replacement_policy", {})
        expect(key + ".size", int(l2.get("size", "0")), int(target["l2_bytes"]))
        expect(key + ".ways", int(l2.get("assoc", "0")), int(target["l2_ways"]))
        expect(key + ".rp", rp.get("type"), "BRRIPRP" if policy == "streaming_bypass_brrip" else "LRURP")
        if policy == "streaming_bypass_brrip":
            expect("region", target.get("streaming_bypass_region"), "pim_weight_window")
            expect(key + ".base", int(rp.get("streaming_paddr_base", "-1")), sm.get("pim_window_pa"))
            expect(key + ".bytes", int(rp.get("streaming_paddr_size", "-1")), sm.get("pim_window_bytes"))
            expect(key + ".promotion", rp.get("hit_priority"), "false")

    if errors:
        raise ValueError(f"{len(errors)} differences. First five: " + " | ".join(errors[:5]))

    return {
        "plan_sha256": info["plan_sha256"],
        "guest_sha256": manifest["gem5_sha256"],
        "case": run_dir.name,
        "allocation": policy,
        "m64": m64,
        "base": sm["pim_window_pa"],
        "bytes": sm["pim_window_bytes"],
        "match": True,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (1, 2):
        raise SystemExit("Usage: python -m ace_compiler.target_binding BUNDLE_DIR [GEM5_RUN_DIR]")
    bundle = Path(args[0])
    if len(args) == 1:
        print(json.dumps(verify_p95_bundle_contract(bundle), indent=2))
    else:
        print(json.dumps(verify_p95_gem5_run(bundle, Path(args[1])), indent=2))


if __name__ == "__main__":
    main()
