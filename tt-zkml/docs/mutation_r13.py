#!/usr/bin/env python3
"""Mutation testing of the rounding of a skip connection whose source is finer than the accumulator (docs/audit.md section 20).

    python3 docs/mutation_r13.py [results file]        # from tt-zkml/; needs the device; about an hour; resumes a results file

The rounding `RNE(a / 2^s)` is in the circuit (the matmul row: kind.rs, with spec.rs, witness.rs and trace.rs behind it), in the
device's vector code (layer_sfpu.hpp), in what the pack RISC-V sends (act_lut.hpp), in the host's check (model.cpp) and in the
function the C++ sides share (network_layout.hpp). Each mutation removes or changes ONE thing. Then:
    pure     the Rust tests that need no device (the library's unit tests, residual, r9_skip, r10_zero, forgery_fuzz, and the row
             tests of the matmul in row_exhaustive)
    device   the end-to-end test on the card (tests/proof.rs: device run, witness from the trace, proof, verification)
    kernel   the device against the C++ reference (test_execute_network, the tests of the skip connections)
A Rust mutation runs `pure` and `device`; a C++ mutation rebuilds the core and the C ABI library and runs `kernel` and `device`.
The sources are restored at the end (and at the start of the next run if this one is killed), and the C++ side is built again.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # tt-zkml/
REPO = os.path.dirname(ROOT)
CRATE = os.path.join(ROOT, "lib", "tt-zkml")
CORE = os.path.join(REPO, "tt-zkml-core")
FILES = {
    "spec.rs": os.path.join(CRATE, "src", "air", "spec.rs"),
    "kind.rs": os.path.join(CRATE, "src", "air", "kind.rs"),
    "witness.rs": os.path.join(CRATE, "src", "witness.rs"),
    "act_lut.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "act_lut.hpp"),
    "layer_sfpu.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "layer_sfpu.hpp"),
    "network_layout.hpp": os.path.join(CORE, "src", "device", "operations", "network_execution", "device", "network_layout.hpp"),
    "model.cpp": os.path.join(CORE, "src", "api", "model.cpp"),
}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r13.txt")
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

muts = []  # (side, name, file, old, new, the text after which `old` is looked for)


def m(side, name, file, old, new, after=""):
    src = ORIG[file]
    at = src.index(after)
    assert src.count(old, at) >= 1, (name, src.count(old, at))
    muts.append((side, name, file, old, new, after))


def off(line):
    """`eval.add_constraint(X);` -> `eval.add_constraint((X) * c(0));`"""
    i = line.index("eval.add_constraint(") + len("eval.add_constraint(")
    j = line.rindex(");")
    return line[:i] + "(" + line[i:j] + ") * c(0)" + line[j:]


# ---- the circuit: the constraints and the lookups of the rounding in a matmul row ----
BLOCK = "// ar = RNE(a / 2^s), see `SrCols`."
for name, line in [
    ("ar + Q is its limb pair", "eval.add_constraint(pair(&sc.lo) - (ar.clone() + q.clone()));"),
    ("Q - ar is its limb pair", "eval.add_constraint(pair(&sc.hi) - (q.clone() - ar.clone()));"),
    ("the tie flag is a bit", "eval.add_constraint(e.clone() * (e.clone() - one.clone()));"),
    ("a tie has rem = +-2^(s-1)", "eval.add_constraint(e.clone() * (rem.clone() - h.clone()) * (rem.clone() + h.clone()));"),
    ("a tie has an even ar", "eval.add_constraint(e.clone() * (ar - hf.clone() * c(2)));"),
    ("hf + Q is its limb pair", "eval.add_constraint(pair(&sc.hp) - (hf + q));"),
    ("no tie: 2^(s-1) - 1 + rem is its limb pair", "eval.add_constraint(not_e.clone() * (pair(&sc.v1) - (h.clone() - one.clone() + rem.clone())));"),
    ("no tie: 2^(s-1) - 1 - rem is its limb pair", "eval.add_constraint(not_e * (pair(&sc.v2) - (h - one - rem)));"),
]:
    m("rust", "circuit: not constrained: " + name, "kind.rs", line, off(line), BLOCK)
m("rust", "circuit: rem with half the unit (a - ar * 2^(s-1))", "kind.rs", "let rem = a - ar.clone() * c(1u64 << s);", "let rem = a - ar.clone() * c(1u64 << (s - 1));", BLOCK)
m("rust", "circuit: the largest remainder one more (2^(s-1) instead of 2^(s-1) - 1)", "kind.rs", "let (h, q) = (c(1u64 << (s - 1)), c(spec.qmax() as u64));",
  "let (h, q) = (c((1u64 << (s - 1)) + 1), c(spec.qmax() as u64));", BLOCK)
CH = "sc.v1.iter().chain(&sc.v2).chain(&sc.lo).chain(&sc.hi).chain(&sc.hp)"
for drop, rest in [("v1", "sc.v2.iter().chain(&sc.lo).chain(&sc.hi).chain(&sc.hp)"), ("v2", "sc.v1.iter().chain(&sc.lo).chain(&sc.hi).chain(&sc.hp)"),
                   ("lo", "sc.v1.iter().chain(&sc.v2).chain(&sc.hi).chain(&sc.hp)"), ("hi", "sc.v1.iter().chain(&sc.v2).chain(&sc.lo).chain(&sc.hp)"),
                   ("hp", "sc.v1.iter().chain(&sc.v2).chain(&sc.lo).chain(&sc.hi)")]:
    m("rust", f"circuit: no range check of the {drop} limbs", "kind.rs", CH, rest)
m("rust", "circuit: the source is compared with the ROUNDED value (the activation column is free)", "kind.rs", "let read = if *d < 0 { sc.a } else { col };", "let read = col;")
m("rust", "circuit: the rounded value is added shifted by one bit", "kind.rs", "c(1u64 << (*d).clamp(0, MAX_SKIP_SHIFT as i32))", "c(1u64 << (*d).clamp(0, MAX_SKIP_SHIFT as i32) << (*d < 0) as u32)")
# ---- the prover's arithmetic ----
INC = "let q = (q + (rem > half || (rem == half && q & 1 == 1)) as u64) as i32;"
m("rust", "prover: the floor instead of the rounding", "spec.rs", INC, "let q = q as i32; let _ = (rem, half);")
m("rust", "prover: ties away from zero", "spec.rs", INC, "let q = (q + (rem >= half) as u64) as i32;")
m("rust", "prover: ties toward zero", "spec.rs", INC, "let q = (q + (rem > half) as u64) as i32;")
m("rust", "prover: a shift above 20 is not refused", "spec.rs", "if d > MAX_SKIP_SHIFT {", "if false && d > MAX_SKIP_SHIFT {")
m("rust", "prover: a negative shift adds the activation unrounded", "witness.rs", "if d < 0 { spec::skip_round(*v, (-d) as u32) } else { v.wrapping_shl(d as u32) }", "v.wrapping_shl(d.max(0) as u32)")
# ---- the device ----
BODY = "inline void acc_init_round_body(std::uint32_t s) {"
m("cpp", "device: ties round down (the lsb of the floor is not added)", "layer_sfpu.hpp",
  "        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);\n        TT_SFPSHFT(down, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);",
  "        TT_SFPSHFT(down, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);", BODY)
m("cpp", "device: the floor (half is not added)", "layer_sfpu.hpp",
  "        TT_SFPIADD(half_less_one, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);\n", "", BODY)
m("cpp", "device: the sign also on a rounded zero (minus zero)", "layer_sfpu.hpp",
  "        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);\n        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);\n        TTI_SFPENCC(0, 0, 0, 0);\n        if constexpr (BIAS) {",
  "        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);\n        if constexpr (BIAS) {", BODY)
m("cpp", "device: the sign of the rounded value is dropped", "layer_sfpu.hpp",
  "        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);\n        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);\n        TTI_SFPENCC(0, 0, 0, 0);\n        if constexpr (BIAS) {",
  "        if constexpr (BIAS) {", BODY)
m("cpp", "device: 10 bits: the magnitude is not taken out of the mantissa field", "layer_sfpu.hpp",
  "            TTI_SFPSHFT((0u - 13) & 0xfff, p_sfpu::LREG0, p_sfpu::LREG0, SHIFT_IMM);\n", "", BODY)
m("cpp", "device: a negative shift is sent as 0 (the old clamp: no rounding)", "act_lut.hpp", "d < -net::max_skip_round ? -net::max_skip_round :", "d < 0 ? 0 :")
m("cpp", "device: the rounding is not capped at 11 bits", "act_lut.hpp", "d < -net::max_skip_round ? -net::max_skip_round :", "d < -31 ? -31 :")
m("cpp", "device and host: the shared function floors", "network_layout.hpp", "const uint32_t q = floor_q + ((rem > half || (rem == half && (floor_q & 1) != 0)) ? 1 : 0);", "const uint32_t q = floor_q + 0 * (rem + half);")
m("cpp", "host: a negative shift is refused again", "model.cpp", "if (!zero_out.at(layers_[l].skip_from + 1) && d > zkml::network::max_skip_shift) {",
  "if (!zero_out.at(layers_[l].skip_from + 1) && (d < 0 || d > zkml::network::max_skip_shift)) {")
m("cpp", "host: a shift above 20 is not refused", "model.cpp", "if (!zero_out.at(layers_[l].skip_from + 1) && d > zkml::network::max_skip_shift) {", "if (false && d > zkml::network::max_skip_shift) {")


def sh(cmd, cwd, timeout=2400):
    try:
        out = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return out.returncode, out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"


def pure():
    tests = ["--lib"] + [a for t in ("residual", "r9_skip", "r10_zero", "forgery_fuzz") for a in ("--test", t)]
    rc, t = sh(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast"] + tests, CRATE)
    if "could not compile" in t:
        return "BUILD ERROR"
    rc2, t2 = sh(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast", "--test", "row_exhaustive", "--", "skip_round", "matmul_rows"], CRATE)
    t += "\n" + t2
    failed = sorted({l.split()[1] for l in t.split("\n") if l.startswith("test ") and l.rstrip().endswith("FAILED")})
    return ", ".join(failed) if failed else ("TIMEOUT" if rc == -1 else "NOT CAUGHT")


def device():
    rc, t = sh(["cargo", "test", "--release", "--features", "forgery", "--test", "proof"], CRATE)
    if "could not compile" in t:
        return "BUILD ERROR"
    if rc == 0 and "all tests passed" in t:
        return "NOT CAUGHT"
    why = next((l.strip() for l in t.split("\n") if "panicked" in l or "called `Result::unwrap()`" in l), "failed")
    more = next((l.strip() for l in t.split("\n") if l.startswith("called `Result") or "is too large" in l or "not supported" in l or "does not" in l), "")
    return ("fails: " + (more or why))[:170].replace("\t", " ")


def kernel():
    rc, t = sh([os.path.join(CORE, ".build", "default", "test_execute_network"), "--gtest_filter=*FinerThan*:*SkipConnections*:*BiasAndSkip*:*ZeroTensors*"], os.path.join(CORE, ".build", "default"), 900)
    failed = sorted({l.split()[-1] for l in t.split("\n") if l.startswith("[  FAILED  ] ExecuteNetwork.") and "(" not in l})
    return ", ".join(f.replace("ExecuteNetwork.", "") for f in failed) if failed else ("TIMEOUT" if rc == -1 else "NOT CAUGHT" if "PASSED" in t else "did not run")


def build_cpp():
    rc, t = sh(["ninja"], os.path.join(CORE, ".build", "default"))
    if rc != 0:
        return False
    rc, t = sh(["cmake", "--build", ".build/default"], os.path.join(REPO, "abi"))
    return rc == 0


done = set()
if os.path.exists(RESULTS):
    done = {l.split("\t")[1] for l in open(RESULTS) if l.count("\t") >= 3}
print(f"{len(muts)} mutations, {len(done)} done already", flush=True)
touched_cpp = False
try:
    for side, name, file, old, new, after in muts:
        if name in done:
            continue
        src = ORIG[file]
        at = src.index(old, src.index(after))
        open(FILES[file], "w").write(src[:at] + new + src[at + len(old):])
        if side == "rust":
            line = f"{side}\t{name}\t{pure()}\t-\t{device()}"
        else:
            touched_cpp = True
            line = f"{side}\t{name}\t-\t{kernel()}\t{device()}" if build_cpp() else f"{side}\t{name}\t-\tBUILD ERROR\t-"
        open(FILES[file], "w").write(src)
        open(RESULTS, "a").write(line + "\n")
        print(line, flush=True)
finally:
    for k, path in FILES.items():
        open(path, "w").write(ORIG[k])
    shutil.rmtree(BACKUP, ignore_errors=True)
    if touched_cpp:
        print("rebuilding the C++ side from the restored sources:", "ok" if build_cpp() else "FAILED", flush=True)
print("DONE", flush=True)
