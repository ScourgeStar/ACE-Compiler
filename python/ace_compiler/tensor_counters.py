"""gem5 renamed its commit counters. Consume a single, complete ROI view."""
import re


def core_counts(roi, label, cores):
    results = []
    for path in ("commitStats0.committedInstType", "commit.committedInstType_0"):
        pattern = (r"^board\.processor\.cores(\d*)\.core\." + re.escape(path)
                   + "::" + re.escape(label) + r"\s+(\d+)(?:\s|$)")
        pairs = sorted((int(i or 0), int(v)) for i, v in re.findall(pattern, roi, re.M))
        if not pairs:
            continue
        if [i for i, _ in pairs] != list(range(cores)):
            raise ValueError(f"missing or duplicate per-core {label}")
        results.append([v for _, v in pairs])
    if not results or results[0] != results[-1]:
        raise ValueError(f"missing or inconsistent per-core {label}")
    return results[0]
