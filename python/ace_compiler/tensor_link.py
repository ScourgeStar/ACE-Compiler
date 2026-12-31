"""Check LLVM x86-64 tensor objects against the unstripped linked guest functions.

The current backend emits one .text and direct rel32 calls to the scheduler
callbacks. Resolve those calls at the linked addresses before comparing every
function byte. Reject unsupported object layouts instead of masking differences.
"""
from hashlib import sha256
import re
import struct

from .stage_profile import BUCKET_ROWS, mlir_projection_functions


def _elf(path, *, relocatable):
    data = path.read_bytes()
    section = struct.Struct("<IIQQQQIIQQ")
    symbol = struct.Struct("<IBBHQQ")
    rela = struct.Struct("<QQq")

    def check(ok):
        if not ok:
            raise ValueError(f"expected an unstripped x86-64 ELF with tensor functions in {path.name}")

    def string(table, offset):
        end = table.find(b"\0", offset)
        check(0 <= offset <= end)
        return table[offset:end].decode("ascii")

    check(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01")
    kind, machine = struct.unpack_from("<HH", data, 16)
    check(machine == 62 and kind in ((1,) if relocatable else (2, 3)))
    start, = struct.unpack_from("<Q", data, 40)
    stride, count, name_table = struct.unpack_from("<HHH", data, 58)
    check(stride == section.size and name_table < count and start + count * stride <= len(data))
    sections = [section.unpack_from(data, start + i * stride) for i in range(count)]

    def contents(index):
        check(index < count)
        offset, size = sections[index][4:6]
        check(offset + size <= len(data))
        return data[offset:offset + size]

    strings = contents(name_table)
    ids = {string(strings, s[0]): i for i, s in enumerate(sections)}
    check(".text" in ids and ".symtab" in ids)
    text_id, sym_id = ids[".text"], ids[".symtab"]
    base = sections[text_id][3]
    text = contents(text_id)
    strings = contents(sections[sym_id][6])
    symbols = contents(sym_id)
    check(sections[sym_id][9] == symbol.size and not len(symbols) % symbol.size)
    names, functions = [], {}
    for off, info, _, index, addr, size in symbol.iter_unpack(symbols):
        name = string(strings, off)
        names.append(name)
        if index == text_id and (info & 15) == 2 and name.startswith(("tensor_m", "ace_runtime_")):
            check(name not in functions and base <= addr <= addr + size <= base + len(text))
            functions[name] = (addr, text[addr-base:addr-base+size])
    fixups = []
    if relocatable:
        check(".rela.text" in ids)
        idx = ids[".rela.text"]
        check(sections[idx][6:8] == (sym_id, text_id) and sections[idx][9] == rela.size)
        relocs = contents(idx)
        check(not len(relocs) % rela.size)
        for offset, info, addend in rela.iter_unpack(relocs):
            check((info >> 32) < len(names) and (info & 0xffffffff) in (2, 4))
            check(0 < offset <= len(text) - 4 and text[offset-1] == 0xe8 and addend == -4)
            fixups.append((base + offset, names[info >> 32]))
    return functions, fixups, sha256(text).hexdigest()


def verify_linked_projections(bundle, binaries=None, *, fused=None, symbol_suffix="", paired_width=None):
    """Reconcile base projections, sibling kernels and any TP8 FFN variants."""
    if binaries is None:
        binaries = (bundle / "ace-sde", bundle / "ace-gem5")
    images = {path.name: _elf(path, relocatable=False)[0] for path in binaries}
    if not images or len(images) != len(binaries):
        raise ValueError("expected distinct tensor executables")
    hashes = {}
    verified = 0
    calls = 0
    for m in BUCKET_ROWS:
        obj = bundle / f"tensor_m{m}.o"
        source, fixups, hashes[obj.name] = _elf(obj, relocatable=True)
        projections = ("q", "k", "v", "gate", "up", "o", "down")
        siblings = ("qkv", "gate_up")
        present = [f"tensor_m{m}{symbol_suffix}_{n}_proj" in source for n in siblings]
        if fused is None:
            fused = any(present)
        if any(has != fused for has in present):
            raise ValueError(f"unexpected or missing sibling kernels in {obj.name}")
        names = projections + (siblings if fused else ())
        if paired_width is not None:
            # Half-K uses separate full-stripe and remainder epilogues. Count
            # distinct call sites in optimized IR, not dynamic invocations.
            body = (bundle / f"tensor_m{m}.opt.mlir").read_text(encoding="utf-8")
            epilogues = {}
            for fn, ir in mlir_projection_functions(body):
                if "_gate_up_swiglu" not in fn:
                    continue
                sites = [line for line in ir.splitlines() if '"ace.swiglu_microtile"' in line]
                cols = 64 if "_c64_" in fn else 2048 if "_c512_" in fn else paired_width
                stripe = re.search(r"\bace\.n_block = (\d+)\b", ir)
                block = min(int(stripe[1]), cols) if stripe else 0
                if block <= 0:
                    raise ValueError(f"invalid SwiGLU stripe in @{fn}")
                widths = [block] + ([cols % block] if cols % block else [])
                observed = [dict((k, int(v)) for k, v in re.findall(
                    r"\b(m_rows|n_cols|n_stride) = (\d+) : i32", line)) for line in sites]
                if observed != [dict(m_rows=m, n_cols=n, n_stride=paired_width) for n in widths]:
                    raise ValueError(f"invalid SwiGLU epilogue shape or stride in @{fn}")
                epilogues[fn] = len(sites)
            if not fused or paired_width < 64 or paired_width % 64:
                raise ValueError("invalid paired FFN layout")
            names += ("gate_up_swiglu", "gate_up_swiglu_c64", "down_c64")
            if paired_width >= 2048:
                names += ("gate_up_swiglu_c512",)
            if set(source) != {f"tensor_m{m}{symbol_suffix}_{n}_proj" for n in names}:
                raise ValueError(f"unexpected paired FFN functions in {obj.name}")
        for projection in names:
            name = f"tensor_m{m}{symbol_suffix}_{projection}_proj"
            if name not in source:
                raise ValueError(f"missing @{name} in {obj.name}")
            addr, code = source[name]
            sites = [(at - addr, target) for at, target in fixups if addr <= at < addr + len(code)]
            ways = {"qkv": 3, "gate_up": 2}.get(projection, 1)
            callbacks = ["ace_runtime_record_access_profile", "ace_runtime_apply_schedule_plan"] * ways
            if projection in ("v", "qkv"):
                callbacks.append("ace_runtime_kv_publish")
            if projection.startswith("gate_up_swiglu"):
                if epilogues.get(name) not in (1, 2):
                    raise ValueError(f"missing or extra SwiGLU epilogue in @{name}")
                callbacks += ["ace_runtime_swiglu_microtile_bf16"] * epilogues[name]
            if sorted(target for _, target in sites) != sorted(callbacks):
                raise ValueError(f"unexpected callback relocations in @{name}")
            for label, linked in images.items():
                if name not in linked or any(target not in linked for target in callbacks):
                    raise ValueError(f"missing projection or callback in {label} for @{name}")
                dest, actual = linked[name]
                expected = bytearray(code)
                for offset, target in sites:
                    displacement = linked[target][0] - (dest + offset + 4)
                    if offset + 4 > len(code) or not -(1 << 31) <= displacement < 1 << 31:
                        raise ValueError(f"invalid callback location in @{name}")
                    struct.pack_into("<i", expected, offset, displacement)
                if actual != expected:
                    raise ValueError(f"linked function mismatch in {label} for @{name}")
            verified += 1
            calls += len(sites)
    return dict(binaries=list(images), functions_per_binary=verified,
                callback_sites_per_binary=calls, text_sha256=hashes)
