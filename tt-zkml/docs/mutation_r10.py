#!/usr/bin/env python3
"""Mutation testing of the rule for an all-zero tensor in the chain of exponents (docs/audit.md section 17.6): `chain_exponent`.

    python3 docs/mutation_r10.py [results file]        # from tt-zkml/; needs the device; about 40 minutes; resumes a results file

The rule lives in four places that must agree: the prover (spec.rs, witness.rs), the device's pack RISC-V (act_lut.hpp), the host
(model.cpp) and the constant both C++ sides share (network_layout.hpp). Each mutation removes or changes the rule in ONE spot. Then:
    pure     the Rust tests that need no device (the unit tests of the library, r9_bias, r9_skip, residual, r10_zero if it is there)
    device   the end-to-end test on the card (tests/proof.rs: device run, witness from the trace, proof, verification)
    kernel   the device against the C++ reference (test_execute_network, the tests of zero tensors)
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
    "witness.rs": os.path.join(CRATE, "src", "witness.rs"),
    "act_lut.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "act_lut.hpp"),
    "network_layout.hpp": os.path.join(CORE, "src", "device", "operations", "network_execution", "device", "network_layout.hpp"),
    "model.cpp": os.path.join(CORE, "src", "api", "model.cpp"),
}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r10.txt")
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

muts = []  # (side, name, file, old, new, occurrence)


def m(side, name, file, old, new, nth=0):
    src = ORIG[file]
    assert src.count(old) > nth, (name, src.count(old))
    muts.append((side, name, file, old, new, nth))


# ---- the prover ----
RULE = "if k >= 127 { 0 } else { k as i64 }"
m("rust", "prover: no rule (the mark counts as 127)", "spec.rs", RULE, "k as i64")
m("rust", "prover: the rule from 126 on (a real exponent counts as 0)", "spec.rs", RULE, "if k >= 126 { 0 } else { k as i64 }")
m("rust", "prover: the mark counts as 1, not 0", "spec.rs", RULE, "if k >= 127 { 1 } else { k as i64 }")
m("rust", "prover: acc_exponent, the input's exponent as it is", "spec.rs", "let e_in = if l == 0 { chain_exponent(specs[0].kx) }", "let e_in = if l == 0 { specs[0].kx as i64 }")
m("rust", "prover: acc_exponent, the weights' exponent as it is", "spec.rs", "e_in + chain_exponent(specs[l].kw)", "e_in + specs[l].kw as i64")
m("rust", "prover: skip_shift, the input's exponent as it is", "spec.rs", "let e_src = if s < 0 { chain_exponent(specs[0].kx) }", "let e_src = if s < 0 { specs[0].kx as i64 }")
m("rust", "prover: exponents, the input's exponent as it is", "spec.rs", "map_or(0, |s| chain_exponent(s.kx))", "map_or(0, |s| s.kx as i64)")
m("rust", "prover: exponents, the weights' exponent as it is", "spec.rs", "let e = e_in + chain_exponent(s.kw) + chain_exponent(s.ko);", "let e = e_in + s.kw as i64 + chain_exponent(s.ko);")
m("rust", "prover: exponents, the requantization's exponent as it is", "spec.rs", "let e = e_in + chain_exponent(s.kw) + chain_exponent(s.ko);", "let e = e_in + chain_exponent(s.kw) + s.ko as i64;")
m("rust", "simulation: the input's exponent as it is", "witness.rs", "let mut e_in = spec::chain_exponent(kx);", "let mut e_in = kx as i64;")
m("rust", "simulation: the bias at the weights' exponent as it is", "witness.rs", "quantize_bias(&bf, e_in + spec::chain_exponent(kw), l)?", "quantize_bias(&bf, e_in + kw as i64, l)?")
m("rust", "simulation: the layer's exponent with kw as it is", "witness.rs", "let e = e_in + spec::chain_exponent(spec.kw) + spec::chain_exponent(spec.ko);", "let e = e_in + spec.kw as i64 + spec::chain_exponent(spec.ko);")
m("rust", "simulation: the layer's exponent with ko as it is", "witness.rs", "let e = e_in + spec::chain_exponent(spec.kw) + spec::chain_exponent(spec.ko);", "let e = e_in + spec::chain_exponent(spec.kw) + spec.ko as i64;")
# ---- the device and its host ----
NOTE = "state.last = zkml::network::chain_exponent(static_cast<int32_t>((bits >> 23) & 0xff) - 127);"
RAW = "state.last = static_cast<int32_t>((bits >> 23) & 0xff) - 127;"
m("cpp", "device, one core: no rule in note_scaler", "act_lut.hpp", NOTE, RAW, 0)
m("cpp", "device, grid: no rule in note_global_scaler", "act_lut.hpp", NOTE, RAW, 1)
m("cpp", "device and host: no rule in the shared constant", "network_layout.hpp", "return k >= zero_tensor_exponent ? 0 : k;", "return k;")
m("cpp", "device and host: the mark counts as 1, not 0", "network_layout.hpp", "return k >= zero_tensor_exponent ? 0 : k;", "return k >= zero_tensor_exponent ? 1 : k;")
m("cpp", "host: the input's exponent as it is", "model.cpp", "int64_t e = chain(dest.scaler_x);", "int64_t e = std::ilogb(dest.scaler_x);")
m("cpp", "host: the accumulator's exponent with kw as it is", "model.cpp", "const int64_t e_acc = e + chain(dest.scaler_w[l]);", "const int64_t e_acc = e + std::ilogb(dest.scaler_w[l]);")
m("cpp", "host: the layer's exponent with kw as it is", "model.cpp", ": e + chain(dest.scaler_w[l]) + chain(dest.scaler_out[l]);", ": e + std::ilogb(dest.scaler_w[l]) + chain(dest.scaler_out[l]);")
m("cpp", "host: the layer's exponent with ko as it is", "model.cpp", ": e + chain(dest.scaler_w[l]) + chain(dest.scaler_out[l]);", ": e + chain(dest.scaler_w[l]) + std::ilogb(dest.scaler_out[l]);")


def sh(cmd, cwd, timeout=2400):
    try:
        out = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return out.returncode, out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"


def pure():
    tests = ["--lib"] + [a for t in ("r9_bias", "r9_skip", "residual", "r10_zero") if os.path.exists(os.path.join(CRATE, "tests", t + ".rs")) for a in ("--test", t)]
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
    rc, t = sh([os.path.join(CORE, ".build", "default", "test_execute_network"), "--gtest_filter=*ZeroTensors*:*TableActivationsOnZeros*"], os.path.join(CORE, ".build", "default"), 900)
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
    for side, name, file, old, new, nth in muts:
        if name in done:
            continue
        src = ORIG[file]
        at = -1
        for _ in range(nth + 1):
            at = src.index(old, at + 1)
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
