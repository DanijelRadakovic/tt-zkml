#!/usr/bin/env python3
"""Mutation testing of the nominal exponent of an all-zero tensor of activations (docs/audit.md section 25).

    python3 docs/mutation_r15.py [results file]        # from tt-zkml/; needs the device; about an hour; resumes a results file

Since 2026-12-15 an all-zero input of a network, and the all-zero results of a layer, count in the chain of exponents as the bits of
the activations (7, or 10), not as 0. The rule is in four places that must agree: spec.rs and witness.rs (the proofs), the pack
RISC-V of the device (act_lut.hpp), the host's checks (model.cpp), and the functions the C++ sides share (network_layout.hpp, which
the reference of the C++ tests uses). Each mutation puts ONE of them back to the old rule or to a wrong width. Then:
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
    "act_lut.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "act_lut.hpp"),
    "layer_sfpu.hpp": os.path.join(CORE, "src", "device", "kernels", "compute", "layer_sfpu.hpp"),
    "network_layout.hpp": os.path.join(CORE, "src", "device", "operations", "network_execution", "device", "network_layout.hpp"),
    "model.cpp": os.path.join(CORE, "src", "api", "model.cpp"),
}
RESULTS = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "mutation_r15.txt")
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


# ---- the proofs ----
IN = "if kx >= 127 { bits as i64 } else { kx as i64 }"
m("rust", "spec: an all-zero input counts as 0 (the old rule)", "spec.rs", IN, "if kx >= 127 { 0 } else { kx as i64 }")
m("rust", "spec: an all-zero input counts as 7, also with 10-bit activations", "spec.rs", IN, "if kx >= 127 { 7 } else { kx as i64 }")
LY = "if ko >= 127 { bits as i64 } else { e_in + chain_exponent(kw) + ko as i64 }"
m("rust", "spec: an all-zero layer counts as e_in + kw (the old rule)", "spec.rs", LY, "if ko >= 127 { e_in + chain_exponent(kw) } else { e_in + chain_exponent(kw) + ko as i64 }")
m("rust", "spec: an all-zero layer counts as 7, also with 10-bit activations", "spec.rs", LY, "if ko >= 127 { 7 } else { e_in + chain_exponent(kw) + ko as i64 }")
m("rust", "witness: the simulation has the old rule for the input", "witness.rs", "let mut e_in = spec::input_exponent(kx, bits);", "let mut e_in = spec::chain_exponent(kx);")
m("rust", "witness: the simulation has the old rule for a layer", "witness.rs", "let e = spec::layer_exponent(e_in, spec.kw, spec.ko, spec.bits);",
  "let e = e_in + spec::chain_exponent(spec.kw) + spec::chain_exponent(spec.ko);")
# ---- the C++ sides ----
m("cpp", "shared: an all-zero input counts as 0 (host and reference; not the kernel)", "network_layout.hpp", "return kx >= zero_tensor_exponent ? static_cast<int32_t>(activation_bits) : kx;",
  "return kx >= zero_tensor_exponent ? 0 : kx;")
m("cpp", "shared: an all-zero layer counts as e_acc (host and reference; not the kernel)", "network_layout.hpp",
  "return ko >= zero_tensor_exponent ? static_cast<int64_t>(activation_bits) : e_acc + ko;", "return ko >= zero_tensor_exponent ? e_acc : e_acc + ko;")
NI = "state.e = state.last_zero ? static_cast<int32_t>(wide_act ? zkml::network::act_bits_wide : zkml::network::act_bits_narrow) : state.last;"
m("cpp", "kernel: an all-zero input counts as 0", "act_lut.hpp", NI, "state.e = state.last;")
m("cpp", "kernel: an all-zero input counts as 7, also with 10-bit activations", "act_lut.hpp", NI, "state.e = state.last_zero ? static_cast<int32_t>(zkml::network::act_bits_narrow) : state.last;")
SE = "const int32_t e = state.last_zero ? static_cast<int32_t>(wide_act ? zkml::network::act_bits_wide : zkml::network::act_bits_narrow) : state.e + state.kw + state.last;"
m("cpp", "kernel: an all-zero layer counts as e_in + kw", "act_lut.hpp", SE, "const int32_t e = state.e + state.kw + state.last;")
m("cpp", "kernel: an all-zero layer counts as 7, also with 10-bit activations", "act_lut.hpp", SE,
  "const int32_t e = state.last_zero ? static_cast<int32_t>(zkml::network::act_bits_narrow) : state.e + state.kw + state.last;")
m("cpp", "host: the check has the old rule for the input", "model.cpp", "int64_t e = zkml::network::input_exponent(std::ilogb(dest.scaler_x), activation_bits_);", "int64_t e = chain(dest.scaler_x);")
m("cpp", "host: the check has the old rule for a layer", "model.cpp", "zkml::network::layer_exponent(e + chain(dest.scaler_w[l]), std::ilogb(dest.scaler_out[l]), activation_bits_);",
  "e + chain(dest.scaler_w[l]) + chain(dest.scaler_out[l]);")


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
