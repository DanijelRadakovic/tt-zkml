#!/usr/bin/env python3
"""Mutation testing of the larger requantization shifts and of the range of a bias (docs/audit.md section 24).

    python3 docs/mutation_r14.py [results file]        # from tt-zkml/; no device; about an hour; resumes a results file

Two things of 2026-12-15 are in the circuit: the bound `|acc| <= qmax * 2^s` of a LARGE shift as a sign and a magnitude (`RqBig` in
kind.rs: 22 with 7-bit activations, 19 and 20 with 10 bits), with the ReLU's range checks replaced by the sign bit there, and the
range check `|b_q| <= 2^23 - 1` of a bias (`BCols::top`). Each mutation removes or changes ONE thing. Then the Rust tests that need
no device: the library's unit tests, r9_bias, r9_skip, r9_wide, residual, and the row tests of the requantization and of the bias in
row_exhaustive. The sources are restored at the end (and at the start of the next run if this one is killed).
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # tt-zkml/
CRATE = os.path.join(ROOT, "lib", "tt-zkml")
FILES = {
    "spec.rs": os.path.join(CRATE, "src", "air", "spec.rs"),
    "kind.rs": os.path.join(CRATE, "src", "air", "kind.rs"),
}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r14.txt")
BACKUP = RESULTS + ".originals"
if os.path.isdir(BACKUP):
    for k, path in FILES.items():
        shutil.copy(os.path.join(BACKUP, k), path)
else:
    os.makedirs(BACKUP)
    for k, path in FILES.items():
        shutil.copy(path, os.path.join(BACKUP, k))
ORIG = {k: open(p).read() for k, p in FILES.items()}
env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"], TT_LOGGER_LEVEL="error")

muts = []  # (name, file, old, new)


def m(name, file, old, new):
    assert ORIG[file].count(old) == 1, (name, ORIG[file].count(old))
    muts.append((name, file, old, new))


def off(line):
    """`eval.add_constraint(X);` -> `eval.add_constraint((X) * c(0));`"""
    i = line.index("eval.add_constraint(") + len("eval.add_constraint(")
    j = line.rindex(");")
    return line[:i] + "(" + line[i:j] + ") * c(0)" + line[j:]


# ---- the bound of a large shift ----
for name, line in [
    ("the sign flag is a bit", "eval.add_constraint(sg.clone() * (sg.clone() - one.clone()));"),
    ("a top limb is 0, 1 or 2", "eval.add_constraint(t.clone() * (t.clone() - one.clone()) * (t - c(2)));"),
    ("M = (1 - 2 sg) acc", "eval.add_constraint(m.clone() - (one.clone() - sg * c(2)) * acc.clone());"),
    ("D = bound - M", "eval.add_constraint(big_sum(&b.d) - (bound - m));"),
]:
    m("large shift: not constrained: " + name, "kind.rs", line, off(line))
m("large shift: a top limb is 0, 1 or 3", "kind.rs", "eval.add_constraint(t.clone() * (t.clone() - one.clone()) * (t - c(2)));",
  "eval.add_constraint(t.clone() * (t.clone() - one.clone()) * (t - c(3)));")
m("large shift: M = acc, whatever the sign flag", "kind.rs", "eval.add_constraint(m.clone() - (one.clone() - sg * c(2)) * acc.clone());",
  "eval.add_constraint(m.clone() - acc.clone());")
m("large shift: D = bound + M", "kind.rs", "eval.add_constraint(big_sum(&b.d) - (bound - m));", "eval.add_constraint(big_sum(&b.d) - (bound + m));")
m("large shift: the bound is twice as large", "kind.rs", "eval.add_constraint(big_sum(&b.d) - (bound - m));", "eval.add_constraint(big_sum(&b.d) - (bound * c(2) - m));")
m("large shift: the limbs of M are not looked up", "kind.rs", "uses.extend(limbs(&b.m[..ACC_LIMBS]));", "")
m("large shift: the limbs of D are not looked up", "kind.rs", "uses.extend(limbs(&b.d[..ACC_LIMBS]));", "")
RELU = "Some(b) => eval.add_constraint(p + cols[b.sg].clone() - one.clone()),"
m("large shift, ReLU: p = 1 - sg is not constrained", "kind.rs", RELU, "Some(b) => eval.add_constraint((p + cols[b.sg].clone() - one.clone()) * c(0)),")
m("large shift, ReLU: p = sg", "kind.rs", RELU, "Some(b) => eval.add_constraint(p - cols[b.sg].clone()),")
m("the two-sided check in four limbs also where it does not fit (the large form from 2^30 on)", "kind.rs", "(qmax as u64) << (shift + 1) > (1 << 29) - 2",
  "(qmax as u64) << (shift + 1) > (1 << 30) - 2")
m("the weight of the top limb is 2^27", "kind.rs", "pub const BIG_TOP_WEIGHT: u32 = 1 << 28;", "pub const BIG_TOP_WEIGHT: u32 = 1 << 27;")
# ---- the limits ----
m("7 bits: a shift of 23 is accepted", "spec.rs", "pub const MAX_SHIFT: u32 = 22;", "pub const MAX_SHIFT: u32 = 23;")
m("10 bits: a shift of 21 is accepted", "spec.rs", "pub const MAX_SHIFT_WIDE: u32 = 20;", "pub const MAX_SHIFT_WIDE: u32 = 21;")
m("7 bits: the largest shift is 21 again", "spec.rs", "pub const MAX_SHIFT: u32 = 22;", "pub const MAX_SHIFT: u32 = 21;")
m("10 bits: the largest shift is 19", "spec.rs", "pub const MAX_SHIFT_WIDE: u32 = 20;", "pub const MAX_SHIFT_WIDE: u32 = 19;")
# ---- the range of a bias ----
TOP = "eval.add_constraint(limb_sum(&b.top) - (c(BIAS_QMAX as u64) - qa.clone()));"
m("bias: qa <= 2^23 - 1 is not constrained", "kind.rs", TOP, off(TOP))
m("bias: qa <= 2^23", "kind.rs", "pub const BIAS_QMAX: u32 = (1 << 23) - 1;", "pub const BIAS_QMAX: u32 = 1 << 23;")
m("bias: the limbs of 2^23 - 1 - qa are not looked up", "kind.rs", ".chain(&b.nowrap).chain(&b.top).map(|&i| range0(i))", ".chain(&b.nowrap).map(|&i| range0(i))")
m("bias: the quantization returns 2^23 again", "spec.rs", "if q >> BIAS_BITS != 0 {", "if false && q >> BIAS_BITS != 0 {")


def sh(cmd, cwd, timeout=2400):
    try:
        out = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return out.returncode, out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"


def pure(rows):
    tests = ["--lib"] + [a for t in ("residual", "r9_bias", "r9_skip", "r9_wide") for a in ("--test", t)]
    rc, t = sh(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast"] + tests, CRATE)
    if "could not compile" in t:
        return "BUILD ERROR"
    rc2, t2 = sh(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast", "--test", "row_exhaustive", "--"] + rows, CRATE)
    t += "\n" + t2
    failed = sorted({l.split()[1] for l in t.split("\n") if l.startswith("test ") and l.rstrip().endswith("FAILED")})
    return ", ".join(failed) if failed else ("TIMEOUT" if rc == -1 or rc2 == -1 else "NOT CAUGHT")


done = set()
if os.path.exists(RESULTS):
    done = {l.split("\t")[0] for l in open(RESULTS) if l.count("\t") >= 1}
print(f"{len(muts)} mutations, {len(done)} done already", flush=True)
try:
    for name, file, old, new in muts:
        if name in done:
            continue
        src = ORIG[file]
        open(FILES[file], "w").write(src.replace(old, new))
        # the row tests of what the mutation is in (all of them for a limit)
        rows = ["bias_rows"] if name.startswith("bias") else ["large_shift"] if name.startswith("large shift") else ["large_shift", "bias_rows", "requantization_rows"]
        line = f"{name}\t{pure(rows)}"
        open(FILES[file], "w").write(src)
        open(RESULTS, "a").write(line + "\n")
        print(line, flush=True)
finally:
    for k, path in FILES.items():
        open(path, "w").write(ORIG[k])
    shutil.rmtree(BACKUP, ignore_errors=True)
print("DONE", flush=True)
