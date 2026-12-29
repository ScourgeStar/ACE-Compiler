"""Layer windows dispatched to the dedicated Decode thread.

Use half-open [begin, end) ranges. The absent side is always [0, 0).
These are launch barriers, independent of the measured overlap in gem5.
"""
from itertools import groupby


def uses_pool_windows(plan, decode_thread):
    return bool(decode_thread and plan.get("layer_skew") and
                plan.get("placement", {}).get("policy") in ("grouped", "staggered", "selective"))


def weight_mask(plan, layer):
    """Union of channels read by all seven Prefill projections.

    In the colored map the CPU replicas reside in the low-address pool.
    Activations and other host traffic can still contend on that pool.
    """
    placement = plan.get("placement")
    if not placement:
        return plan["layer_channels"][layer] if "layer_channels" in plan else plan["prefill_channel_mask"]
    replicas = placement["masks"][layer]
    panel = plan["layer_channels"][layer]
    return (3 if replicas else 0) | (panel if replicas != 127 else 0)


def has_pool_partner(plan, begin, end):
    channels = set(plan["layer_channels"])
    return any(not (weight_mask(plan, p) & mask) for p in range(begin, end) for mask in channels)


def pool_windows(plan, begin, end, *, legacy=False):
    """Distribute each Prefill run over the remaining disjoint Decode runs.

    Only a sliced chunk may use several opposite-pool runs per Prefill run.
    Legacy P4 plans used panel color alone, even for partly replicated layers.
    """
    channels = plan["layer_channels"]
    layers = plan["layers"]
    if not 0 <= begin < end <= layers or len(channels) != layers:
        raise ValueError("invalid Prefill window or channel map")
    if not legacy and not has_pool_partner(plan, begin, end):
        yield 0, 0, 0, layers
        yield begin, end, 0, 0
        return

    def color(p):
        if legacy or "placement" not in plan:
            return channels[p]
        return weight_mask(plan, p)

    d = 0
    for mask, group in groupby(range(begin, end), color):
        p = next(group)
        stop = p + 1 + sum(1 for _ in group)
        candidates = []
        # Only the remaining Decode suffix is eligible. Each dispatched
        # interval ends at the next change of Decode pool.
        for dm, indices in groupby(range(d, layers), channels.__getitem__):
            if not mask & dm:
                first = next(indices)
                candidates.append((first, first + 1 + sum(1 for _ in indices)))
                if end - begin == layers or len(candidates) == stop - p:
                    break
        for i, (start, limit) in enumerate(candidates):
            if d < start:
                yield 0, 0, d, start
            count = len(candidates) - i
            step = (stop - p + count - 1) // count
            yield p, p + step, start, limit
            p += step
            d = limit
        if p < stop:
            if legacy and d < layers:
                yield 0, 0, d, layers
                d = layers
            yield p, stop, 0, 0
    if d < layers:
        yield 0, 0, d, layers


def worker_windows(plan, begin, end):
    """Reconstruct a dedicated cross epoch including its serial portions."""
    if uses_pool_windows(plan, True):
        yield from pool_windows(plan, begin, end, legacy=not plan.get("dispatch_version"))
        return
    layers = plan["layers"]
    skew = plan.get("layer_skew", 0)
    d = begin + skew if skew else 0
    if d:
        yield 0, 0, 0, d
    for p in range(begin, end, skew or layers):
        stop = min(p + (skew or layers), end)
        limit = min(layers, d + stop - p) if skew else layers
        yield p, stop, d if d < limit else 0, limit if d < limit else 0
        d = limit
    if d < layers:
        yield 0, 0, d, layers


def decode_mask(plan, layer):
    placement = plan.get("placement")
    if not placement:
        return plan["pim_channel_mask"]
    return 0 if placement["policy"] in ("cpu", "cpu_ace") else plan["layer_channels"][layer]


def _validate_phase(layout, plan, policy, enabled):
    if (type(enabled) is not bool or type(plan.get("pim_phase_version")) is not int
            or plan["pim_phase_version"] != 1 or plan.get("dispatch_version") != 1
            or plan.get("placement", {}).get("policy") != "shared" or "deployment" in plan
            or layout.get("decode_thread") is not True or layout.get("placement") != "shared"
            or layout.get("fast_runtime") is not True or layout.get("tensor_parallel") not in (2, 4)
            or (enabled and policy == "serial")):
        raise ValueError("PIM phase control needs a current shared fast tensor bundle, "
                         "a dedicated Decode worker and a non-serial policy for AW-PIM")


def set_phase_policy(layout, plan, policy, enabled):
    """Opt in explicitly. None retains argv compatibility with older guests."""
    if enabled is not None:
        _validate_phase(layout, plan, policy, enabled)
        layout["pim_phase_aware"] = enabled


def phase_args(layout, policy):
    if "pim_phase_aware" not in layout:
        return []
    # run --verify also executes a serial reference on the same bundle.
    return ["--pim-phase-aware" if layout["pim_phase_aware"] and policy != "serial"
            else "--pim-phase-basic"]


def phase_eligible(plan, pos, count):
    """Independent reconstruction using the actual ready snapshot, not its cap."""
    width = plan.get("decode_micro_batch") or count
    groups = (count + width - 1) // width if count else 0
    return groups > 0 and pos >= 128 and (groups <= 2 or pos >= 448)


class DispatchAudit:
    """Verify the actual launch sequence using a bounded rolling checksum."""

    def __init__(self, plan, layout):
        self.plan = plan
        self.version = plan.get("dispatch_version")
        if self.version is not None and (type(self.version) is not int or self.version != 1):
            raise ValueError("unsupported dispatch audit version")
        self.enabled = self.version and layout.get("decode_thread")
        self.count = self.checksum = 0
        self.phase = layout.get("pim_phase_aware")
        self.gates = 0
        if "pim_phase_aware" in layout:
            _validate_phase(layout, plan, "cross", self.phase)

    def _mix(self, word):
        self.checksum = ((self.checksum ^ word) * 1099511628211) & ((1 << 64) - 1)

    def paired_epoch(self, ordinal, begin, end, *, pos=0, count=0, k_ovlp=None):
        if not self.enabled:
            return
        plan = self.plan
        placement = plan.get("placement")
        paired = False
        if k_ovlp is not None:
            if (uses_pool_windows(plan, True) or plan.get("layer_skew", 0)
                    or not 1 <= k_ovlp < end - begin):
                raise ValueError("host-gated partial overlap requires an unskewed shared window")
            windows = ((begin, begin + k_ovlp, 0, plan["layers"]),
                       (begin + k_ovlp, end, 0, 0))
        else:
            windows = worker_windows(plan, begin, end)
        for p, pe, d, de in windows:
            self.count += 1
            for word in (ordinal, p, pe, d, de):
                self._mix(word)
            for layer in range(p, pe):
                replicas = placement["masks"][layer] if placement else 127
                self._mix((weight_mask(plan, layer) << 8) | replicas)
            for layer in range(d, de):
                self._mix(decode_mask(plan, layer))
            if self.phase and p < pe and d < de and phase_eligible(plan, pos, count):
                self.gates += 1
                self._mix(0x41575049)
            paired |= p < pe and d < de
        if not paired:
            raise ValueError("paired epoch has no concurrent dispatch window")

    def check(self, execution):
        if self.phase is not None or "pim_gate_windows" in execution or "pim_gate_wait_ticks" in execution:
            windows, ticks = execution.get("pim_gate_windows"), execution.get("pim_gate_wait_ticks")
            if type(windows) is not int or windows != self.gates:
                raise ValueError("PIM gate window count mismatch")
            if type(ticks) is not int or not 0 <= ticks < 2**64 or (not windows and ticks):
                raise ValueError("invalid PIM gate wait ticks")
        if self.version:
            for key, expected in (("dispatch_windows", self.count), ("dispatch_checksum", self.checksum)):
                if type(execution.get(key)) is not int or execution[key] != expected:
                    raise ValueError(f"dedicated dispatch mismatch: {key}")
