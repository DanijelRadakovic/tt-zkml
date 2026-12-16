#!/usr/bin/env python3
"""Mutation testing of the output component: the output of a proof as floats (docs/audit.md section 27).

    python3 docs/mutation_r17.py [results file]        # from tt-zkml/; no device; resumes a results file

Since 2026-12-16 the public output of a proof is the floats `o * 2^-E` of the integers of the last layer, and the conversion is a
component of the proof (`Kind::Output`, constraints O1 to O8, a lookup that reads the last layer, one that yields the float to the
public side, range lookups of two limb pairs). Each mutation removes or changes ONE constraint, lookup or check, on the prover's or
on the verifier's side. Then the Rust tests that need no device run:
    rows     tests/row_exhaustive.rs, output_rows_exhaustive (every row near the honest one against the constraints)
    proofs   the library's unit tests, tests/r17_output.rs, tests/audit.rs, tests/forgery_fuzz.rs (whole proofs)
The sources are restored at the end (and at the start of the next run if this one is killed).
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
    "witness.rs": os.path.join(CRATE, "src", "witness.rs"),
    "proof.rs": os.path.join(CRATE, "src", "proof.rs"),
}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r17.txt")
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

muts = []  # (name, file, old, new, the text after which `old` is looked for)
OUT = "Kind::Output { spec, eout, .. } => {"  # the constraints
USES = "Kind::Output { spec, tag, .. } => {"  # the lookups


def m(name, file, old, new, after=""):
    src = ORIG[file]
    at = src.index(after)
    assert src.count(old, at) >= 1, (name, src.count(old, at))
    muts.append((name, file, old, new, after))


def off(line):
    """`eval.add_constraint(X);` -> `eval.add_constraint((X) * c(0));`"""
    i = line.index("eval.add_constraint(") + len("eval.add_constraint(")
    j = line.rindex(");")
    return line[:i] + "(" + line[i:j] + ") * c(0)" + line[j:]


for name, line in [
    ("O1 off: the sign is not a bit", "eval.add_constraint(sg.clone() * (sg.clone() - one.clone()));"),
    ("O2 off: the magnitude is not that of the integer", "eval.add_constraint(a.clone() - (one.clone() - sg.clone() * c(2)) * o);"),
    ("O3 off: a flag is not a bit", "eval.add_constraint(z.clone() * (z.clone() - one.clone()));"),
    ("O3 off: not exactly one flag", "eval.add_constraint(flags - one);"),
    ("O4 off: a zero may be -0.0", "eval.add_constraint(sg.clone() * z.clone());"),
    ("O5 off: no lower bound of the magnitude", "eval.add_constraint(pair(&oc.u1) - (a.clone() - lo));"),
    ("O6 off: no upper bound of the magnitude", "eval.add_constraint(pair(&oc.u2) - (hi - a.clone()));"),
    ("O7 off: the significand is free", "eval.add_constraint(m - a * scale);"),
    ("O8 off: the exponent is free", "eval.add_constraint(ep - e_of);"),
]:
    m(name, "kind.rs", line, off(line), OUT)
m("O7: the significand is normalized to 23 bits", "kind.rs", "scale = scale + z.clone() * c(1u64 << (24 - k));", "scale = scale + z.clone() * c(1u64 << (23 - k));", OUT)
m("O8: the exponent is one too large (twice the value)", "kind.rs", "e_of = e_of + z * signed(126 + k as i64 - *eout as i64);", "e_of = e_of + z * signed(127 + k as i64 - *eout as i64);", OUT)
m("O8: the exponent of the output is not used", "kind.rs", "e_of = e_of + z * signed(126 + k as i64 - *eout as i64);", "e_of = e_of + z * signed(126 + k as i64);", OUT)
m("O5: the lower bound is half of it (a magnitude may have fewer bits)", "kind.rs", "lo = lo + z.clone() * c(1u64 << (k - 1));", "lo = lo + z.clone() * c((1u64 << (k - 1)) / 2);", OUT)
m("O6: the upper bound is twice as large (a magnitude may have more bits)", "kind.rs", "hi = hi + z.clone() * c((1u64 << k) - 1);", "hi = hi + z.clone() * c((2u64 << k) - 1);", OUT)
# ---- the lookups ----
m("the limbs of the two bounds are not range checked", "kind.rs", "uses.extend(c.u1.iter().chain(&c.u2).map(|&i| Use::Range { value: Src::Col(i), offset: 0 }));", "", USES)
m("only the limbs of the lower bound are range checked", "kind.rs", "uses.extend(c.u1.iter().chain(&c.u2).map(", "uses.extend(c.u1.iter().map(", USES)
m("the component reads the magnitude from the last layer, not the integer", "kind.rs", "value: Src::Col(c.o), num: Num::Pre(2) },", "value: Src::Col(c.a), num: Num::Pre(2) },", USES)
m("the yielded float has no sign", "kind.rs", "s: Src::Col(c.sg), m: Src::Col(c.m), ep: Src::Col(c.ep), num: Num::NegPre(2) },", "s: Src::Col(c.z[0]), m: Src::Col(c.m), ep: Src::Col(c.ep), num: Num::NegPre(2) },", USES)
# ---- the public side and the checks ----
m("the public side consumes the float of |output|", "kind.rs", "sum += float(tag_fout(specs.len()), r / n, r % n, v);", "sum += float(tag_fout(specs.len()), r / n, r % n, v.abs());")
m("the public side consumes the floats in another order (transposed index)", "kind.rs", "sum += float(tag_fout(specs.len()), r / n, r % n, v);", "sum += float(tag_fout(specs.len()), r % n, r / n, v);")
m("the output is not mixed into the transcript", "proof.rs", "    words.extend(output.iter().map(|&v| v.to_bits()));\n", "")
m("the verifier does not check the exponent of the output", "proof.rs", "    spec::validate_output_exponent(&proof.specs).map_err(|e| ProveError::Verification(e.to_string()))?;\n", "")
m("the verifier does not check the size of the output", "proof.rs", "if proof.output.len() != last.m * last.n || proof.output.iter().any(|v| !v.is_finite()) {", "if proof.output.iter().any(|v| !v.is_finite()) {")
m("the verifier does not check that the output is finite", "proof.rs", "if proof.output.len() != last.m * last.n || proof.output.iter().any(|v| !v.is_finite()) {", "if proof.output.len() != last.m * last.n {")
m("the range of the exponent of the output is wider below (subnormal floats)", "spec.rs", "    bits as i64 - 128\n", "    bits as i64 - 140\n")
m("the range of the exponent of the output is wider above", "spec.rs", "pub const OUT_EXPONENT_MAX: i64 = 126;", "pub const OUT_EXPONENT_MAX: i64 = 127;")
m("the simulation does not check the exponent of the output", "witness.rs", "        spec::validate_output_exponent(&specs)?;\n        Ok(Self { specs,", "        Ok(Self { specs,")
m("the witness of a device run does not check the exponent of the output", "witness.rs", "        spec::validate_exponents(&specs)?;\n        spec::validate_output_exponent(&specs)?;\n", "        spec::validate_exponents(&specs)?;\n")
m("the check of a witness does not check the exponent of the output", "witness.rs", "        spec::validate_output_exponent(&self.specs)?;\n", "")


def sh(cmd, timeout=3600):
    try:
        out = subprocess.run(cmd, cwd=CRATE, env=env, capture_output=True, text=True, timeout=timeout)
        return out.returncode, out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"


def run(args):
    rc, t = sh(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast"] + args)
    if "could not compile" in t:
        return "BUILD ERROR"
    failed = sorted({l.split()[1] for l in t.split("\n") if l.startswith("test ") and l.rstrip().endswith("FAILED")})
    return ", ".join(failed) if failed else ("TIMEOUT" if rc == -1 else "NOT CAUGHT")


def rows():
    return run(["--test", "row_exhaustive", "output_rows_exhaustive"])


def proofs():
    return run(["--lib"] + [a for t in ("r17_output", "audit", "forgery_fuzz") for a in ("--test", t)])


done = set()
if os.path.exists(RESULTS):
    done = {l.split("\t")[0] for l in open(RESULTS) if l.count("\t") >= 2}
print(f"{len(muts)} mutations, {len(done)} done already", flush=True)
try:
    for name, file, old, new, after in muts:
        if name in done:
            continue
        src = ORIG[file]
        at = src.index(old, src.index(after))
        open(FILES[file], "w").write(src[:at] + new + src[at + len(old):])
        r = rows()
        line = f"{name}\t{r}\t{'-' if r == 'BUILD ERROR' else proofs()}"
        open(FILES[file], "w").write(src)
        open(RESULTS, "a").write(line + "\n")
        print(line, flush=True)
finally:
    for k, path in FILES.items():
        open(path, "w").write(ORIG[k])
    shutil.rmtree(BACKUP, ignore_errors=True)
print("DONE", flush=True)
