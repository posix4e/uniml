#!/usr/bin/env python3
"""Turns what trial/nak-words.sh printed into Uniml/Gpu/Programs.lean.

    nak-lean.py nak-words.txt name2 name3 ... > Uniml/Gpu/Programs.lean

One Lean name for each program in the file, in order. The file's last line is the Mesa commit the
compiler was built from.
"""
import re, sys

def main():
    text = open(sys.argv[1]).read().splitlines()
    names = sys.argv[2:]
    commit = text[-1].strip() if re.fullmatch(r"[0-9a-f]{40}", text[-1].strip()) else "unknown"
    programs, cur = [], None
    for line in text:
        m = re.match(r"program (\S+)", line)
        if m:
            cur = {"id": m.group(1), "source": [], "words": [], "registers": None}
            programs.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\s+source: (.*)", line)
        if m:
            cur["source"].append(m.group(1))
        m = re.match(r"\s+Num GPRs: (\d+)", line)
        if m:
            cur["registers"] = int(m.group(1))
        m = re.match(r"\s+(SLM size|Shared size): (\d+)", line)
        if m and int(m.group(2)) != 0:
            sys.exit(f"{cur['id']}: wants memory of its own, which the launch does not give yet")
        m = re.match(r"\s+words:\s+(.*)", line)
        if m:
            cur["words"] += m.group(1).split()
    if len(programs) != len(names):
        sys.exit(f"{len(programs)} programs in the file, {len(names)} names given")
    out = []
    out.append("/-")
    out.append("Programs for the card's compute engine, as Mesa's compiler (NAK) encoded them.")
    out.append("")
    out.append("Written by `trial/nak-lean.py` from what `trial/nak-words.sh` printed. Not to be edited by hand.")
    out.append(f"The compiler: Mesa at {commit} with `trial/mesa-hopper.patch`, run with")
    out.append("`NAK_DEBUG=nougpr`. Each program is a Vulkan compute shader with 64 threads to a group, a")
    out.append("read-only array of floats `a` at binding 0 and a write-only one `b` at binding 1.")
    out.append("-/")
    out.append("import Uniml.Gpu.Program")
    out.append("")
    out.append("namespace Uniml.Gpu.Programs")
    for p, name in zip(programs, names):
        if p["registers"] is None or not p["words"] or len(p["words"]) % 4:
            sys.exit(f"{p['id']}: not all of it was printed")
        out.append("")
        out.append("/--")
        out.append("```")
        out += p["source"]
        out.append("```")
        out.append("-/")
        out.append(f"def {name} : Program where")
        out.append(f"  registers := {p['registers']}")
        out.append("  group := 64")
        out.append("  words := #[")
        w = p["words"]
        for i in range(0, len(w), 8):
            out.append("    " + ", ".join("0x" + x for x in w[i:i + 8]) + ("," if i + 8 < len(w) else ""))
        out.append("  ]")
    out.append("")
    out.append("end Uniml.Gpu.Programs")
    print("\n".join(out))

main()
