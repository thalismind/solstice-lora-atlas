"""Check that lora.js (browser side) and build.py (offline) agree on one published adapter.

    python tests/test_parity.py <adapter.safetensors> <its id in data.json> [--bf16 <the .bf16 file>] [--model d62-1211]

Compares the seeded projections bit for bit, and the norms, spectra, effective ranks and int8 sketches within rounding.
Reads data/<model>/data.json and tensors.bin (default: the default model in versions.json). Needs node on the PATH."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import build  # noqa: E402


def data_dir():
    if "--model" in sys.argv:
        return ROOT / "data" / sys.argv[sys.argv.index("--model") + 1]
    return ROOT / "data" / json.loads((ROOT / "versions.json").read_text())["default"]


def run_js(path):
    out = subprocess.run(["node", str(ROOT / "tests" / "parity.cjs"), str(path), str(data_dir() / "data.json")],
                         check=True, capture_output=True, text=True, timeout=300).stdout
    return json.loads(out)


def main():
    path, lora_id = sys.argv[1], sys.argv[2]
    print(f"data: {data_dir().relative_to(ROOT)}")
    data = json.loads((data_dir() / "data.json").read_text())
    blob = (data_dir() / "tensors.bin").read_bytes()

    def tensor(name):
        t = data["tensors"][name]
        return np.frombuffer(blob, t["dtype"], int(np.prod(t["shape"])), t["offset"]).reshape(t["shape"])

    i = [l["id"] for l in data["loras"]].index(lora_id)
    js = run_js(path)
    want = [hashlib.sha256(build.projection(s, r, c).tobytes()).hexdigest()
            for s, r, c in (("a|b|out", 16, 384), ("bottleneck.3.mlp.w12|mlp.in|out", 16, 2048), ("x", 3, 5))]
    assert js["projections"] == want, "seeded projections differ between JavaScript and Python"
    print("projections: identical float32 bytes for 3 seeds")
    have = np.array([x is not None for x in js["fro"]])
    fro = tensor("fro")[i]
    assert (have == ~np.isnan(fro)).all()
    jf = np.array([x for x in js["fro"] if x is not None])
    err = np.abs(jf / fro[have] - 1).max()
    assert err < 1e-4, err
    print(f"norms: {have.sum()} layers, largest relative difference {err:.1e}")
    spec = tensor("spec")[i][have][:, :data["loras"][i]["rank"]]   # published spectra are padded to the largest rank
    js_spec = np.array([x for x in js["spec"] if x is not None])
    err = np.abs(js_spec - spec).max() / spec.max()
    assert err < 1e-4, err
    er = np.abs(np.array([x for x in js["erank"] if x is not None]) - tensor("erank")[i][have]).max()
    assert er < 1e-3, er
    assert ([x for x in js["r90"] if x is not None] == tensor("r90")[i][have]).all()
    print(f"spectra: largest difference {err:.1e} of the top singular value; effective rank within {er:.1e}")
    sk = tensor("sketch")[i][have].reshape(int(have.sum()), -1).astype(int)
    js_sk = np.array([x for x in js["sketch8"] if x is not None])
    d = np.abs(js_sk - sk)
    assert d.max() <= 1, d.max()
    print(f"sketches: {sk.size} int8 values, {(d == 0).mean():.2%} identical, the rest differ by one level")
    print(f"node time for parse + analysis: {js['ms']:.0f} ms")
    if "--bf16" in sys.argv:
        jb = run_js(sys.argv[sys.argv.index("--bf16") + 1])
        fb = np.array([x for x in jb["fro"] if x is not None])
        a = np.array([x for x in jb["sketch8"] if x is not None], float)
        c = (a * sk).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(sk, axis=1)
        print(f"bf16 file: norms within {np.abs(fb / fro[have] - 1).max():.1e}, sketch cosine with fp32 at least {c.min():.5f}")
    print("OK")


if __name__ == "__main__":
    main()
