#!/usr/bin/env python3
"""Mutation testing of the bias, the skip connections and the 10-bit activations (audit round 9, docs/audit.md section 17).

    python3 docs/mutation_r9.py [results file]        # from tt-zkml/; about an hour and a half; resumes a results file that is there

Each mutation switches off or weakens ONE constraint, lookup or check of the three additions, in src/air/kind.rs, src/air/spec.rs or
src/proof.rs. Then the tests run, and a mutation is CAUGHT if a test fails:
    proof   the whole-proof tests (residual, wide, r9_bias, r9_skip, r9_wide): prove and verify with honest and forged witnesses
    rows    the row-level tests of the component in row_exhaustive (the real constraint code on candidate rows; for the 10-bit
            components all the tests named `wide_*`)
A polynomial constraint is switched off by multiplying it by zero (so that its variables stay used); a lookup by removing its `Use`.
(The patterns of the skip connections were brought up to the code of round 13, where a negative shift became a rounding:
docs/mutation_r13.py has the mutations of that rounding. The results file of this script is the run of round 9.)
The sources are restored at the end, and at the start of the next run if this one is killed (the originals are kept next to the results).
"""
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE = os.path.join(ROOT, "lib", "tt-zkml")
FILES = {k: os.path.join(CRATE, "src", *k.split("/")) for k in ("air/kind.rs", "air/spec.rs", "proof.rs")}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r9.txt")
BACKUP = RESULTS + ".originals"
PROOF_TESTS = ["residual", "wide", "r9_bias", "r9_skip", "r9_wide"]

if os.path.isdir(BACKUP):  # a run that was killed: put the sources back first
    for k, path in FILES.items():
        shutil.copy(os.path.join(BACKUP, k.replace("/", "_")), path)
else:
    os.makedirs(BACKUP)
    for k, path in FILES.items():
        shutil.copy(path, os.path.join(BACKUP, k.replace("/", "_")))
ORIG = {k: open(p).read() for k, p in FILES.items()}
K = ORIG["air/kind.rs"]


def block(start, end):
    i0 = K.index(start)
    return i0, K.index(end, i0)


def off(line):
    """`eval.add_constraint(X);` -> `eval.add_constraint((X) * c(0));`"""
    i = line.index("eval.add_constraint(") + len("eval.add_constraint(")
    j = line.rindex(");")
    return line[:i] + "(" + line[i:j] + ") * c(0)" + line[j:]


muts = []  # (group, name, file, position of the old text, old, new, row test filter)


def kind_constraint(group, name, blk, needle, rows):
    i0, i1 = blk
    hits = [m.start() for m in re.finditer(re.escape(needle), K[i0:i1])]
    assert len(hits) == 1, (name, len(hits))
    a = K.rfind("\n", 0, i0 + hits[0]) + 1
    b = K.index("\n", a)
    muts.append((group, name, "air/kind.rs", a, K[a:b], off(K[a:b]), rows))


def text(group, name, file, old, new, rows=None):
    src = ORIG[file]
    assert src.count(old) == 1, (name, src.count(old))
    muts.append((group, name, file, src.index(old), old, new, rows))


# ---- the bias ----
BIAS = block("            Kind::Bias { kexp, .. } => {", "            Kind::Table | Kind::Pow2Table | Kind::ActTable { .. } => {}")
i0, i1 = BIAS
pos = i0
n = 0
while True:
    a = K.find("eval.add_constraint(", pos, i1)
    if a < 0:
        break
    a0 = K.rfind("\n", 0, a) + 1
    b = K.index("\n", a)
    line = K[a0:b]
    muts.append(("bias", f"bias row, constraint {n}: {line.strip()[20:92]}", "air/kind.rs", a0, line, off(line), "bias_rows"))
    n += 1
    pos = b
U = "air/kind.rs"
text("bias", "bias row: no lookup of (sh, p2)", U, "                    Use::Pow2 { sh: Src::Col(b.sh), p2: Src::Col(b.p2) },\n", "", "bias_rows")
text("bias", "bias row: no lookup of (sh2, n2)", U, "                    Use::Pow2 { sh: Src::Col(b.sh2), p2: Src::Col(b.n2) },\n", "", "bias_rows")
text("bias", "bias row: no range check of diff", U, "                    range0(b.diff),\n", "", "bias_rows")
CH = "b.ml.iter().chain(&b.qal).chain(&b.half).chain(&b.v1).chain(&b.v2).chain(&b.nowrap)"
for drop, rest in [("m", "b.qal.iter().chain(&b.half).chain(&b.v1).chain(&b.v2).chain(&b.nowrap)"), ("qa", "b.ml.iter().chain(&b.half).chain(&b.v1).chain(&b.v2).chain(&b.nowrap)"),
                   ("half", "b.ml.iter().chain(&b.qal).chain(&b.v1).chain(&b.v2).chain(&b.nowrap)"), ("v1", "b.ml.iter().chain(&b.qal).chain(&b.half).chain(&b.v2).chain(&b.nowrap)"),
                   ("v2", "b.ml.iter().chain(&b.qal).chain(&b.half).chain(&b.v1).chain(&b.nowrap)"), ("nowrap", "b.ml.iter().chain(&b.qal).chain(&b.half).chain(&b.v1).chain(&b.v2)")]:
    text("bias", f"bias row: no range check of the {drop} limbs", U, CH, rest, "bias_rows")
text("bias", "matmul: the bias is not added", U, "                    sum = sum + cols[2 * k + 1].clone();\n", "", "matmul_rows")
BREAD = "uses.push(Use::Tensor { tag: tag_b(*layer), i: Src::Const(0), j: Src::Pre(1), value: Src::Col(2 * k + 1), num: Num::Pre(2) });"
text("bias", "matmul: the bias is not read (no lookup)", U, BREAD, "", "matmul_rows")
text("bias", "matmul: reads the bias of column 0", U, BREAD, BREAD.replace("j: Src::Pre(1)", "j: Src::Const(0)"), "matmul_rows")
text("bias", "matmul: reads the bias of the next layer's tag", U, BREAD, BREAD.replace("tag_b(*layer)", "tag_b(*layer + 1)"), "matmul_rows")
text("bias", "statement: the accumulator exponent of a bias is not checked", "air/spec.rs", "if s.bias && !(-122..=127).contains(&acc_exponent(specs, l)) {", "if false && s.bias {")
text("bias", "verifier: the bias flag is not compared with the model", "proof.rs", "l.bias != s.bias || l.skip_from != s.skip_from", "l.skip_from != s.skip_from")
text("bias", "model id: without the bias flag", "proof.rs", "                hasher.update(&(l.bias as u32).to_le_bytes());\n", "")

# ---- skip connections ----
SKIPTERM = "                    sum = sum + cols[2 * k + 1 + spec.bias as usize].clone() * c(1u64 << (*d).clamp(0, MAX_SKIP_SHIFT as i32));\n"
text("skip", "matmul: the activation is not added", U, SKIPTERM, "                    let _ = d;\n", "matmul_rows")
text("skip", "matmul: the activation is shifted by d / 2", U, "c(1u64 << (*d).clamp(0, MAX_SKIP_SHIFT as i32))", "c(1u64 << ((*d).clamp(0, MAX_SKIP_SHIFT as i32) / 2))", "matmul_rows")
SREAD = "uses.push(Use::Tensor { tag: tag_x((*src + 1) as usize), i: Src::Pre(0), j: Src::Pre(1), value: Src::Col(read), num: Num::Pre(2) });"
text("skip", "matmul: the activation is not read (no lookup)", U, SREAD, "let _ = (src, read);", "matmul_rows")
text("skip", "matmul: reads column 0 of the source", U, SREAD, SREAD.replace("j: Src::Pre(1)", "j: Src::Const(0)"), "matmul_rows")
text("skip", "matmul: reads batch row 0 of the source", U, SREAD, SREAD.replace("i: Src::Pre(0)", "i: Src::Const(0)"), "matmul_rows")
text("skip", "matmul: reads the layer's own input instead of the source", U, SREAD, SREAD.replace("tag_x((*src + 1) as usize)", "tag_x(*layer)"), "matmul_rows")
text("skip", "layout: the readers of a layer's output are not counted", U, " + skips_of(l as i32);", ";", "matmul_rows")
text("skip", "layout: the readers of the input are not counted", U, "skips: skips_of(-1) }", "skips: 0 }", "matmul_rows")
text("skip", "statement: the shift is not checked to be at most 20", "air/spec.rs", "if d > MAX_SKIP_SHIFT {", "if false && d > MAX_SKIP_SHIFT {")
text("skip", "verifier: validate_exponents is not called", "proof.rs", "    spec::validate_exponents(&proof.specs).map_err(|e| ProveError::Verification(e.to_string()))?;\n", "")
text("skip", "statement: a source may be the layer itself or later", "air/spec.rs", "if src < -1 || src >= l as i32 {", "if src < -1 {")
text("skip", "statement: the width of the source is not checked", "air/spec.rs", "            if width != s.n {", "            if false && width != s.n {")
text("skip", "verifier: the source is not compared with the model", "proof.rs", "l.bias != s.bias || l.skip_from != s.skip_from", "l.bias != s.bias")
text("skip", "model id: without the source", "proof.rs", "                hasher.update(&l.skip_from.map_or(i32::MIN, |s| s).to_le_bytes());\n", "")

# ---- 10-bit activations ----
TEN = block("            Kind::Tensor { kexp, .. } => {\n                // One element", "            Kind::Requant { spec, .. } => {\n                let rc") if False else None
T0 = K.index("                if let Some(w) = &n.wide {")
TEN = (T0, K.index("            Kind::Requant { spec, .. } => {", T0))
for name, needle in [("qa is its limb pair", "qa.clone() - pair(&w.qa)"), ("g is its limb pair", "cols[n.g].clone() - pair(&w.g)"), ("half is its limb pair", "cols[n.half].clone() - pair(&w.half)"),
                     ("sh2 = 26 - sh", "cols[w.sh2].clone() - (c(26) - sh.clone())"), ("32 n2 - 1 - qa by its limbs (no wrap)", "limb_sum(&w.nowrap) - "),
                     ("g = qmax - qa", "g.clone() - (c(qmax) - qa)"), ("the hit: 2m > qmax 2^sh", "limb_sum(&n.hv) - (m * c(2) - p2 * c(qmax) - one)")]:
    kind_constraint("10-bit input", "input: " + name, TEN, needle, "wide_")
text("10-bit input", "input: qmax is 2047", U, "let qmax = if n.wide.is_some() { (1u64 << super::spec::BITS_WIDE) - 1 } else { 127 };",
     "let qmax = if n.wide.is_some() { (2u64 << super::spec::BITS_WIDE) - 1 } else { 127 };", "wide_")
WCH = "w.qa.iter().chain(&w.g).chain(&w.half).chain(&w.nowrap)"
for drop, rest in [("qa", "w.g.iter().chain(&w.half).chain(&w.nowrap)"), ("g", "w.qa.iter().chain(&w.half).chain(&w.nowrap)"), ("half", "w.qa.iter().chain(&w.g).chain(&w.nowrap)"),
                   ("nowrap", "w.qa.iter().chain(&w.g).chain(&w.half)")]:
    text("10-bit input", f"input: no range check of the {drop} limbs", U, WCH, rest, "wide_")
text("10-bit input", "input: no lookup of (sh2, n2)", U, "                        uses.push(Use::Pow2 { sh: Src::Col(w.sh2), p2: Src::Col(w.n2) });\n", "", "wide_")
R0 = K.index("            Kind::Requant { spec, .. } => {\n                let rc") if "            Kind::Requant { spec, .. } => {\n                let rc" in K else K.rindex("            Kind::Requant { spec, .. } => {")
REQ = (R0, K.index("hp.clone() * (hp.clone() - one.clone())", R0))
for name, needle in [("v + qmax is its low limb pair (out, and acc and the scaled acc of a left shift)", "v.clone() + c(qmax) - pair(&s.lo)"),
                     ("qmax - v is its high limb pair", "c(qmax) - v - pair(&s.hi)"), ("half + 511 is its limb pair", "cols[r.half].clone() + c(qmax / 2) - pair(h)")]:
    kind_constraint("10-bit requantization", "requantization: " + name, REQ, needle, "wide_")
text("10-bit requantization", "requantization: no range check of the limbs of out", U, "Some(w) => uses.extend(signed(&w.out)),", "Some(w) => { let _ = w; }", "wide_")
text("10-bit requantization", "requantization: no range check of the limbs of half", U, "Some(h) => uses.extend(limbs(&h)),", "Some(h) => { let _ = h; }", "wide_")
text("10-bit requantization", "requantization, left shift: no range check of the limbs of acc", U, "                            uses.extend(signed(a));\n", "                            let _ = a;\n", "wide_")
text("10-bit requantization", "requantization, left shift: no range check of the limbs of the scaled acc", U, "                            uses.extend(signed(s));\n", "                            let _ = s;\n", "wide_")
text("10-bit requantization", "statement: K of a wide layer up to 8192", "air/spec.rs", "if self.k > if self.wide() { MAX_K_WIDE } else { MAX_K } {", "if self.k > MAX_K {")
text("10-bit requantization", "statement: the right shift of a wide layer up to 20", "air/spec.rs", "Mode::Right(s) if s > if self.wide() { MAX_SHIFT_WIDE } else { MAX_SHIFT }", "Mode::Right(s) if s > MAX_SHIFT")
text("10-bit requantization", "statement: left shifts of 3 more bits", "air/spec.rs", "Mode::Left(k) if k >= self.bits", "Mode::Left(k) if k >= self.bits + 3")
SM = block("            Kind::Softmax { spec, .. } => {\n                // ", "            Kind::Tensor { kexp, .. } => {") if "            Kind::Softmax { spec, .. } => {\n                // " in K else None
if SM is None:
    s0 = K.rindex("            Kind::Softmax { spec, .. } => {")
    SM = (s0, K.index("            Kind::Tensor { kexp, .. } => {", s0))
for name, needle in [("S is its limbs", "s.clone() - limb_sum(&sl)"), ("t = q S_top by its limb pair (keeps the division in the integers)", "pair(&w.t) - q.clone() * top.clone()"),
                     ("out is its limb pair", "out.clone() - pair(&w.out)"), ("g is its limb pair", "cols[f.g].clone() - pair(&w.g)")]:
    kind_constraint("10-bit softmax", "softmax: " + name, SM, needle, "wide_")
text("10-bit softmax", "softmax: no range check of the limbs of S", U, "uses.extend(sl.iter().map(|&i| Use::Range { value: Src::Col(i), offset: 0 }));", "let _ = sl;", "wide_")
SCH = "w.out.iter().chain(&w.g).chain(&w.t)"
for drop, rest in [("out", "w.g.iter().chain(&w.t)"), ("g", "w.out.iter().chain(&w.t)"), ("t", "w.out.iter().chain(&w.g)")]:
    text("10-bit softmax", f"softmax: no range check of the {drop} limbs", U, SCH, rest, "wide_")
text("10-bit statement", "statement: any width of the activations", "air/spec.rs", "if self.bits != BITS_NARROW && self.bits != BITS_WIDE {", "if false && self.bits != BITS_NARROW {")
text("10-bit statement", "statement: layers of different widths", "air/spec.rs", "        if s.bits != specs[0].bits {", "        if false && s.bits != specs[0].bits {")
text("10-bit statement", "verifier: the width is not compared with the model", "proof.rs", "        || first.bits != model.activation_bits\n", "")
text("10-bit statement", "model id: without the width", "proof.rs", "            hasher.update(&self.activation_bits.to_le_bytes());\n", "")

env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"])


def run(args):
    """The failed tests, by test binary; or a build error."""
    try:
        out = subprocess.run(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast"] + args, cwd=CRATE, env=env, capture_output=True, text=True, timeout=1500)
    except subprocess.TimeoutExpired:
        return {"(timeout)": ["the tests did not end in 25 minutes"]}
    t = out.stdout + out.stderr
    if "could not compile" in t:
        return {"(build)": [next((l for l in t.split("\n") if l.startswith("error")), "error")[:120]]}
    # (the names of the tests are enough: cargo prints the test binaries on stderr, apart from their results)
    failed = sorted(l.split()[1] for l in t.split("\n") if l.startswith("test ") and l.rstrip().endswith("FAILED"))
    return {"": failed} if failed else {}


done = set()
if os.path.exists(RESULTS):
    done = {l.split("\t")[1] for l in open(RESULTS) if l.count("\t") >= 3}
print(f"{len(muts)} mutations, {len(done)} done already", flush=True)
try:
    for group, name, file, at, old, new, rows in muts:
        if name in done:
            continue
        src = ORIG[file]
        assert src[at:at + len(old)] == old
        open(FILES[file], "w").write(src[:at] + new + src[at + len(old):])
        proof = run([a for t in PROOF_TESTS for a in ("--test", t)])
        row = run(["--test", "row_exhaustive", rows]) if rows and "(build)" not in proof else {}
        open(FILES[file], "w").write(src)
        fmt = lambda f: "; ".join((b + ": " if b else "") + ", ".join(v) for b, v in f.items()) or "NOT CAUGHT"
        line = f"{group}\t{name}\t{fmt(proof)}\t{fmt(row) if rows else '-'}"
        open(RESULTS, "a").write(line + "\n")
        print(line, flush=True)
finally:
    for k, path in FILES.items():
        open(path, "w").write(ORIG[k])
    shutil.rmtree(BACKUP, ignore_errors=True)
print("DONE", flush=True)
