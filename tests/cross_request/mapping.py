"""Independent DDR work counts for driver.c. Run this file to check both masks."""

BASE = 1 << 30                 # Physical address of the uncached arena.
STRIPE = 64
RANK_SPAN = 4096 * 32          # Bytes per rank before the RoRaBaCoCh rank bit.
CAP, WIDTH, HEAD = 128, 64, 16
LENGTHS = (69, 69, 83)
PROJECTIONS = ((128, 128), (128, 64), (128, 64), (128, 128),
               (128, 384), (128, 384), (384, 128))


def _arena():
    """Replay ace_addressed_init and setup in allocation order, in bytes."""
    end = BASE

    def alloc(size):
        nonlocal end
        start = (end + 63) & ~63
        end = start + size
        return start

    alloc(384 * 2)  # x BF16
    alloc(384 * 4)  # y FP32
    weights = [[alloc(k * n * 2) for k, n in PROJECTIONS] for _ in range(2)]
    kv = [[(alloc(CAP * WIDTH * 2), alloc(CAP * WIDTH * 2)) for _ in range(2)]
          for _ in range(2)]  # [slot][layer][K,V]
    return weights, kv, end - BASE


def _linear(base, k, n):
    # Every row is a multiple of a stripe. A stripe covers 32 output columns.
    for row in range(k):
        for col in range(0, n, 32):
            yield base + 2 * (row * n + col), 32, range(col, col + 32)


def _attention(base, head, length, qk):
    # A 32-column panel holds two KV heads. Within a panel the first head
    # fills one 64B stripe per token pair, the second fills the next stripe.
    # QK outputs are tokens. PV outputs are the 16 head dimensions.
    panel, side = divmod(head, 2)
    start = base + panel * CAP * 32 * 2 + side * STRIPE
    for t in range(0, length, 2):
        valid = min(2, length - t)
        yield start + (t // 2) * 128, valid * HEAD, range(t, t + valid) if qk else range(HEAD)


def _jobs(channels, stripes):
    """Group one command's matrix operands by channel and rank."""
    jobs = {}
    for address, macs, columns in stripes:
        ch = channels[(address // STRIPE) % len(channels)]
        rank = ((address - BASE) // (RANK_SPAN * len(channels))) % 2
        job = jobs.setdefault((ch, rank), [0, set()])
        job[0] += macs
        job[1].update(columns)
    return jobs


def expected_work(mask):
    """Return four per-channel counter dictionaries, including inactive channels."""
    if mask not in (0xC, 0xF):
        raise ValueError("expected 2+2 (0xC) or shared (0xF) DDR5 mapping")
    channels = [i for i in range(4) if mask & (1 << i)]
    report = [dict(OpsSubmitted=0, ChunksCompleted=0, MacOps=0, MatrixBytes=0,
                   DqTransferBytes=0) for _ in range(4)]
    weights, kv, _ = _arena()

    def submit(k, stripes):
        for (ch, _rank), (macs, outputs) in _jobs(channels, stripes).items():
            counters = report[ch]
            counters["OpsSubmitted"] += 1
            counters["ChunksCompleted"] += 1
            counters["MacOps"] += macs
            counters["MatrixBytes"] += 2 * macs
            # Each participating rank receives the full input and returns
            # one FP32 value for each output it contributes to, even partials.
            counters["DqTransferBytes"] += 2 * k + 4 * len(outputs)

    for request, prompt in enumerate(LENGTHS):
        for length in (prompt + 1, prompt + 2):
            for layer, matrices in enumerate(weights):
                keys, values = kv[request % 2][layer]
                for base, (k, n) in zip(matrices, PROJECTIONS):
                    submit(k, _linear(base, k, n))
                # Each KV head serves two distinct query heads. Their QK/PV
                # submissions are independent and cannot share a rank job.
                for query in range(8):
                    submit(HEAD, _attention(keys, query // 2, length, True))
                    submit(length, _attention(values, query // 2, length, False))
    return report


if __name__ == "__main__":
    weights, kv, used = _arena()
    assert used == 919808 and weights[0][0] == BASE + 2304
    assert kv[0][0][0] == BASE + 788736
    # First KV head, three tokens. With four channels its first two tokens
    # hit channel 0, the unpaired third hits channel 2 on the same rank.
    assert _jobs([0, 1, 2, 3], _attention(BASE, 0, 3, True)) == {
        (0, 0): [32, {0, 1}], (2, 0): [16, {2}]}
    assert _jobs([2, 3], _attention(BASE, 1, 3, False)) == {
        (3, 0): [48, set(range(16))]}
    # A rank boundary cuts this two-row matrix in half. Both ranks on each
    # channel must send partial sums for the same set of output columns.
    split = _jobs([2, 3], _linear(BASE + 262144 - 128, 2, 64))
    assert len(split) == 4
    for rank in (0, 1):
        assert split[2, rank] == [32, set(range(32))]
        assert split[3, rank] == [32, set(range(32, 64))]
    # (rank jobs, output-inclusive DQ bytes) from a separate enumeration
    # of all BF16 operands and their distinct destination columns.
    checked = {
        0xC: [(0, 0)] * 2 + [(198, 103056)] * 2,
        0xF: [(186, 67536)] * 2 + [(186, 67312)] * 2,
    }
    for mask in checked:
        report = expected_work(mask)
        # 12 layer steps, 196608 projection MACs each, plus 16 head
        # products per step over 2*(70+71+70+71+84+85) token rows.
        assert sum(c["MacOps"] for c in report) == 2_590_208
        for i, c in enumerate(report):
            assert (c["OpsSubmitted"], c["DqTransferBytes"]) == checked[mask][i]
            assert c["OpsSubmitted"] == c["ChunksCompleted"]
            assert c["MatrixBytes"] == 2 * c["MacOps"]
        print(hex(mask), report)
