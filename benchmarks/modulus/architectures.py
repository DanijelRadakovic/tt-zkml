#!/usr/bin/env python3
"""The two suites of MLPs of Modulus Labs' "The Cost of Intelligence" (https://eprint.iacr.org/2026/1063, appendix A.4) -> architectures.txt

    python3 architectures.py      # fetches the benchmark code of the paper at the revision below into upstream/ and reads the widths

The paper lists the networks by name, number of parameters and largest layer; the widths of every layer are in its benchmark code
(plonky2_machinelearning/examples/benchmarking.rs: one list of (inputs, outputs, relu) per network). Every layer has a bias; all layers
but the last have ReLU. The trained or generated weights of the paper are not published, so the benchmark here uses its own generated ones.

architectures.txt (in git: it is what run.sh reads): `<suite> <name> <parameters> <widths, comma separated>`, the suites in the order of
the paper's tables.
"""
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = "https://github.com/Modulus-Labs/benchmarking_master.git"
REVISION = "21c443a800be7d1e6e7f20aae40cc0b8b64f7a45"
# appendix A.4 of the paper: the number of parameters of every network (checked against the widths)
PARAMS = {
    "FC_48564_params": 49473, "FC_87771_params": 88988, "FC_177522_params": 179249, "FC_517529_params": 520892,
    "FC_676836_params": 680646, "FC_1195804_params": 1200801, "FC_2236477_params": 2243260, "FC_4107399_params": 4116558,
    "FC_7770136_params": 7782715, "FC_11216646_params": 11231754, "FC_14773663_params": 14790999, "FC_18252933_params": 18272201,
    "FC_3_layers": 43600, "FC_5_layers": 83900, "FC_10_layers": 174600, "FC_15_layers": 285400, "FC_20_layers": 376100,
    "FC_30_layers": 577600, "FC_40_layers": 779100, "FC_50_layers": 1146700, "FC_75_layers": 1750500, "FC_100_layers": 2154200,
    "FC_150_layers": 3161700, "FC_200_layers": 4169200, "FC_350_layers": 7191700, "FC_500_layers": 10214200,
}


def main():
    up = os.path.join(HERE, "upstream")
    if not os.path.isdir(os.path.join(up, ".git")):
        os.makedirs(up, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=up, check=True)
        subprocess.run(["git", "remote", "add", "origin", UPSTREAM], cwd=up, check=True)
    head = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD"], cwd=up, capture_output=True, text=True).stdout.strip()
    if head != REVISION:
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", REVISION], cwd=up, check=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=up, check=True)
    src = open(os.path.join(up, "plonky2_machinelearning", "examples", "benchmarking.rs")).read()
    found = {}
    # const NETWORKn: NetworkArch = &[(in, out, relu), ...];  bench_nn("<name>", ..., NETWORKn)
    for arch, name in re.findall(r"const NETWORK\d+: NetworkArch = &\[(.*?)\];\s*bench_nn\(\"(\w+)\"", src, re.S):
        layers = [(int(a), int(b), r == "true") for a, b, r in re.findall(r"\((\d+),\s*(\d+),\s*(true|false)\)", arch)]
        dims = [layers[0][0]] + [b for _, b, _ in layers]
        assert all(layers[i][1] == layers[i + 1][0] for i in range(len(layers) - 1)), name
        assert all(r for _, _, r in layers[:-1]) and not layers[-1][2], name
        found[name] = dims
    lines, wrong = [], []
    for name, params in PARAMS.items():
        dims = found[name]
        got = sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
        if got != params:
            wrong.append(f"{name}: the paper says {params} parameters, the widths of the code give {got}")
        suite = "params" if name.endswith("_params") else "depth"
        lines.append(f"{suite} {name} {got} {','.join(map(str, dims))}")
    open(os.path.join(HERE, "architectures.txt"), "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} networks")
    for w in wrong:
        print(w)


if __name__ == "__main__":
    main()
