#!/usr/bin/env python3
"""Mutation testing of the exponent of an all-zero tensor of activations (docs/audit.md section 26).

    python3 docs/mutation_r16.py [results file]        # from tt-zkml/; needs the device; about two hours; resumes a results file

Since 2026-12-16 an all-zero tensor of activations counts, for the layer that reads it, as the largest exponent up to the bits of
the activations at which the layer's bias fits (`zero_input_exponent`). The value is the model's: the commitment carries it, the
verifier compares the statement with it, the host computes it and hands it to the device next to the bias. Each mutation breaks ONE
of these places (the rule itself, where it is used, where it is carried, where it is checked). Then:
    pure     the Rust tests that need no device (the library's unit tests, r10_zero, r9_bias, r9_skip)
    device   the end-to-end test on the card (tests/proof.rs: device run, witness from the trace, proof, verification)
    kernel   the device against the C++ reference (test_execute_network, the tests of the zero tensors, the bias and the skips)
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
    "proof.rs": os.path.join(CRATE, "src", "proof.rs"),
    "act_lut.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "act_lut.hpp"),
    "layer_sfpu.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "layer_sfpu.hpp"),
    "network_layout.hpp": os.path.join(CORE, "src", "device", "operations", "network_execution", "device", "network_layout.hpp"),
    "model.cpp": os.path.join(CORE, "src", "api", "model.cpp"),
}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r16.txt")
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


# ---- the proofs: the rule ----
LOOP = "while z > z_min && quantize_float_bits(largest, z as i64 + chain_exponent(kw)).is_none() {"
m("rust", "rule: the bits of the activations, whatever the bias (the rule of the day before)", "spec.rs", LOOP, "while false && quantize_float_bits(largest, z as i64 + chain_exponent(kw)).is_none() {")
m("rust", "rule: one exponent lower than the largest that fits", "spec.rs", LOOP, "while z > z_min && quantize_float_bits(largest, z as i64 + 1 + chain_exponent(kw)).is_none() {")
m("rust", "rule: the exponent of the weights is not counted", "spec.rs", LOOP, "while z > z_min && quantize_float_bits(largest, z as i64).is_none() {")
m("rust", "rule: the smallest bias decides, not the largest", "spec.rs", "let Some(largest) = bias.iter().map(|b| b.to_bits() & 0x7fff_ffff).max() else { return z };",
  "let Some(largest) = bias.iter().map(|b| b.to_bits() & 0x7fff_ffff).min() else { return z };")
# ---- the proofs: where it is used ----
m("rust", "chain: an all-zero input counts as the bits", "spec.rs", "if first.kx >= 127 { first.zin as i64 } else { first.kx as i64 }", "if first.kx >= 127 { first.bits as i64 } else { first.kx as i64 }")
m("rust", "chain: an all-zero layer counts as the bits", "spec.rs", "specs.get(l + 1).map_or(s.bits as i64, |n| n.zin as i64)", "s.bits as i64")
m("rust", "chain: an all-zero layer counts as its OWN exponent of a zero input, not the next layer's", "spec.rs", "specs.get(l + 1).map_or(s.bits as i64, |n| n.zin as i64)", "s.zin as i64")
m("rust", "chain: zero accumulators under a sigmoid or a softmax count as an all-zero tensor too", "spec.rs",
  "let zero = s.ko >= 127 && !matches!(s.act, Activation::Sigmoid | Activation::Softmax);\n            e_in = if zero", "let zero = s.ko >= 127;\n            e_in = if zero")
m("rust", "witness: the simulation does not use the exponent for an all-zero tensor", "witness.rs", "if zero {\n                e_in = zin as i64;", "if false {\n                e_in = zin as i64;")
# ---- the proofs: where it is carried and checked ----
m("rust", "statement: any exponent of a zero tensor is a valid one", "spec.rs", "if self.zin as i64 > top || (self.zin as i64) < top - ZERO_EXPONENT_SPAN as i64 || (!self.bias && self.zin as i64 != top) {",
  "if false && (self.zin as i64 > top || (!self.bias && self.zin as i64 != top)) {")
m("rust", "verifier: the exponents of the statement are not compared with the model's", "proof.rs", "|| proof.specs.iter().enumerate().any(|(l, s)| s.zin != model.zero_exponent(l))", "")
m("rust", "commitment: the id does not cover the exponents", "proof.rs", "if !self.zero_exponents.is_empty() {\n            hasher.update(b\"zero exponents\");",
  "if false {\n            hasher.update(b\"zero exponents\");")
m("rust", "commitment: the exponents are never written (the bits for every layer)", "proof.rs", "let zero_exponents = if zs.iter().all(|&z| z == activation_bits as i32) { Vec::new() } else { zs };",
  "let zero_exponents: Vec<i32> = if zs.is_empty() { zs } else { Vec::new() };")
# ---- the C++ sides ----
CL = "while (z > z_min && quantize_float_bits(max_bias_bits & 0x7fffffffu, z + kw_chain) >= (int32_t{1} << bias_magnitude_bits)) {"
m("cpp", "shared rule: the bits of the activations, whatever the bias (host and reference)", "network_layout.hpp", CL, "while (false && z > z_min) {")
m("cpp", "shared rule: one exponent lower than the largest that fits (host and reference)", "network_layout.hpp", CL,
  "while (z > z_min && quantize_float_bits(max_bias_bits & 0x7fffffffu, z + 1 + kw_chain) >= (int32_t{1} << bias_magnitude_bits)) {")
m("cpp", "kernel: the pack RISC-V does not read the exponent the host wrote", "act_lut.hpp", "    if (state.in_zero) {\n        // The layer reads an all-zero tensor", "    if (false) {\n        // The layer reads an all-zero tensor")
m("cpp", "kernel: an all-zero input is not marked as one", "act_lut.hpp", "    state.in_zero = state.last_zero;\n    state.e = state.last_zero ?", "    state.in_zero = false;\n    state.e = state.last_zero ?")
m("cpp", "kernel: zero accumulators under a sigmoid or a softmax are marked as an all-zero tensor", "act_lut.hpp", "state.in_zero = state.last_zero && keeps_zero;", "state.in_zero = state.last_zero;")
m("cpp", "kernel: the results of an all-zero layer are not marked", "act_lut.hpp", "state.in_zero = state.last_zero && keeps_zero;", "state.in_zero = false;")
m("cpp", "host: writes 2^bits next to the bias, whatever the exponent is", "model.cpp", "const float mark = std::ldexp(1.0f, zero_in[l]);", "const float mark = std::ldexp(1.0f, static_cast<int>(activation_bits_));")
m("cpp", "host: the check of a run does not use the exponent", "model.cpp", "        if (zero) {\n            e = zero_in_.at(l);", "        if (false) {\n            e = zero_in_.at(l);")
m("cpp", "host: the exponent of the weights from the floats as given, not as the device has them (bf16)", "model.cpp", "max_weight = std::max(max_weight, device_bits(w) & 0x7FFFFFFFu);",
  "{ uint32_t raw; std::memcpy(&raw, &w, 4); max_weight = std::max(max_weight, raw & 0x7FFFFFFFu); }")


def sh(cmd, cwd, timeout=2400):
    try:
        out = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return out.returncode, out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"


def pure():
    tests = ["--lib"] + [a for t in ("r9_bias", "r9_skip", "r10_zero") for a in ("--test", t)]
    rc, t = sh(["cargo", "test", "--release", "--features", "forgery", "--no-fail-fast"] + tests, CRATE)
    if "could not compile" in t:
        return "BUILD ERROR"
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
    rc, t = sh([os.path.join(CORE, ".build", "default", "test_execute_network"), "--gtest_filter=*ZeroTensors*:*BiasAndSkip*:*SkipConnections*:*Wide*"], os.path.join(CORE, ".build", "default"), 900)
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
