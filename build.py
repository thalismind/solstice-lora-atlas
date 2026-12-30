#!/usr/bin/env python3
"""Build the data for the Solstice LoRA Atlas, one Solstice 62M release at a time.

    python build.py --cache <big cache dir> [--release d62-1224] [--clones <dir of local repo clones>]
                    [--teacher teacher.safetensors] [--prism <repo id or folder>] [--no-text] [--out DIR]

Reads every public ThalisAI/solstice-*-lora and solstice-*-slider repo and takes each fp32 adapter made for the chosen
release: a file at the repo root or in a folder named after the release, whose safetensors metadata names that release
as its base. Its weight change is compared with the release's teacher. Writes data/<release>/data.json and
data/<release>/tensors.bin, then rewrites versions.json, the list the page's model picker reads (the same layout as
the Solstice Prompt Library's), from every data/*/data.json present. Needs torch, numpy, scipy, safetensors and huggingface_hub (and transformers for the text
part). All downloads are public; no token is read.

The weight change of one adapted linear is dW = (alpha / rank) * B @ A, with A [rank, in] and B [out, rank]. It is
never built at full size: QR of B and of A^T gives dW = Qb (s Rb Ra^T) Qa^T, and the SVD of the small rank x rank
middle gives the singular values and both sets of singular vectors.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

ORG = "ThalisAI"
BASE_REPO = "ThalisAI/solstice-62m-pixel-art"
PRISM_REPO = "ThalisAI/solstice-prism-60m-t5gemma2b"
# Releases of Solstice 62M, newest first; the first is the page's default. prism_revision pins the Prism 60M weights for
# the text part (None: the repo's main branch on the day of the build).
RELEASES = {
    "d62-1224": {"label": "d62-1224", "title": "Solstice 62M 1.0", "teacher": "pytorch/d62-1224/teacher.safetensors",
                 "prism_revision": "6a290b0490f7b3dfd824d860019b177c57fa646a"},   # Prism version 3
    "d62-1211": {"label": "d62-1211 (beta)", "title": "Solstice 62M beta", "teacher": "pytorch/d62-1211/teacher.safetensors",
                 "prism_revision": None},
}
TEMPLATE = "pixel art, 32px, {caption}"
TOP_K = 4   # singular subspace size for the overlap measures
SKETCH = 16  # each layer's change is stored as a SKETCH x SKETCH random projection, for in-browser comparison

# Groups follow the Solstice collection. A repo that is not listed falls back to its card tags.
GROUPS = {
    "tools": ["doodle", "portrait", "tileset", "silhouette"],
    "holiday": ["snow-globe", "ugly-sweater", "gift-wrapped", "festive-lights", "witch-hat", "easter-egg",
                "carved-pumpkin", "summer-beach", "sugar-skull", "birthday-party", "lunar-new-year", "snowy-landscape", "candy-cane"],
    "styles": ["console-era", "rarity", "gold", "ice", "alien-vines", "black-and-white", "cyberpunk", "film",
               "flat-shade", "gradients", "outline", "spectral", "square-frame", "stained-glass",
               "neon-sign", "van-gogh", "watercolour", "white-outline"],
    "posters": ["crime-poster", "art-nouveau", "tarot", "postage-stamp", "constructivist-poster", "art-deco-poster", "retro-space-poster", "national-park-poster", "woodblock-print", "psychedelic-poster"],
    "scenes": ["desert-landscape", "coral-reef", "night-sky", "autumn-forest", "outer-space", "jungle", "city", "scenes-unified"],
    "subjects": ["celestial-body", "scifi-vehicles", "military-vehicles", "mech",
                 "eldritch-monsters", "floppy-disk"],
    "characters": ["2b", "ada-wong", "aerith-gainsborough", "ahri", "albedo", "batman", "bayonetta", "chun-li",
                   "cloud-strife", "eve", "frozen", "harley-quinn", "jinx", "joker", "lara-croft", "lola", "lucy",
                   "makima", "nami", "nico-robin", "poison-ivy", "pokemon", "pooh", "popeye", "samus-aran",
                   "sarah-kerrigan", "scooby-doo", "shadowheart", "tifa", "yae-miko", "yor-forger", "android-18", "raiden-shogun", "yelan",
                   "bloodrayne", "jill-valentine", "lady-dimitrescu", "lola-bunny", "lollipop-chainsaw", "morrigan-aensland", "witcher",
                   "pyramid-head", "pinhead", "queen-marika", "rapunzel", "gwen-stacy", "ellie-williams", "helen-parr",
                   "grace-ashcroft", "ciri", "mavis-dracula",
                   "max-caulfield", "chloe-price", "judy-alvarez", "panam-palmer", "gemma",
                   "april-oneil", "elizabeth", "judy-hopps", "minthara", "princess-zelda"],
}
GROUP_ORDER = ["styles", "posters", "scenes", "subjects", "holiday", "characters", "sliders", "tools"]

# Stacks in forward order, with the text projection each one's cross-attention reads (model.py).
STAGES = [
    ("outer_encoder", "enc", "16x16 encoder", "text_proj_outer"),
    ("bottleneck", "core", "8x8 core (runs 3 times)", "text_proj_inner"),
    ("outer_decoder", "dec", "16x16 decoder (runs twice)", "text_proj_outer"),
    ("pix_blocks", "pix", "32x32 pixel blocks", "text_proj_pix"),
]
# module suffix -> [(type id, row slice as thirds or None)]
TYPES = {
    "self_attn.qkv": [("sa.q", 0), ("sa.k", 1), ("sa.v", 2)],
    "self_attn.proj": [("sa.o", None)],
    "cross_attn.q": [("ca.q", None)],
    "cross_attn.k": [("ca.k", None)],
    "cross_attn.v": [("ca.v", None)],
    "cross_attn.proj": [("ca.o", None)],
    "mlp.w12": [("mlp.in", None)],
    "mlp.w3": [("mlp.out", None)],
}
TYPE_ORDER = ["sa.q", "sa.k", "sa.v", "sa.o", "ca.q", "ca.k", "ca.v", "ca.o", "mlp.in", "mlp.out"]
TYPE_LABEL = {
    "sa.q": "self-attn query", "sa.k": "self-attn key", "sa.v": "self-attn value", "sa.o": "self-attn out",
    "ca.q": "cross-attn query", "ca.k": "cross-attn key (reads text)", "ca.v": "cross-attn value (reads text)",
    "ca.o": "cross-attn out", "mlp.in": "MLP in", "mlp.out": "MLP out",
}
CONTROLS = [
    "knight", "wizard", "woman", "man", "robot", "skeleton", "dragon", "cat", "dog", "bird", "fish", "slime", "ghost",
    "sword", "shield", "potion", "apple", "mushroom", "flower", "tree", "house", "castle", "car", "treasure chest",
    "gold coin", "red", "blue", "green", "yellow", "purple", "black", "white", "small", "large", "cute", "scary",
    "facing left", "facing right", "front view", "side view", "night", "snow", "fire", "water", "wooden", "metal",
    "glowing", "old", "happy", "angry",
]
META_KEEP = ["trigger", "rank", "alpha", "trained_rank", "blocks", "layers", "train_steps", "train_sprites", "val_loss",
             "prior_preservation", "slider", "slider_plus", "slider_minus", "slider_range", "ss_learning_rate",
             "modelspec.title", "modelspec.description", "modelspec.date", "modelspec.usage_hint", "caption"]
DRIFT_RE = re.compile(r"drift on other prompts\.\*\*.{0,160}?loss(?: on 256 held-out ordinary sprites)? by \**([\d.]+)\s*%",
                      re.S)


# ---- the sketch: a seeded random projection, written the same way in lora.js -----------------------------
def fnv1a32(text):
    h = 0x811C9DC5
    for byte in text.encode():
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h


def mulberry32(seed, count):
    """The first `count` outputs of mulberry32(seed) as uint32. Its state is a counter, so this is vectorised."""
    M = np.uint64(0xFFFFFFFF)
    a = (np.uint64(seed) + np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x6D2B79F5)) & M
    t = ((a ^ (a >> np.uint64(15))) * (a | np.uint64(1))) & M
    t = t ^ ((t + (((t ^ (t >> np.uint64(7))) * (t | np.uint64(61))) & M)) & M)
    return t ^ (t >> np.uint64(14))


def projection(seed_text, rows, cols):
    """[rows, cols] float32 with unit-variance entries: (sum of four uniforms - 2) * sqrt(3), row-major. Every step
    is exact in float64 except the last product, so Python and JavaScript give the same float32 values."""
    u = mulberry32(fnv1a32(seed_text), rows * cols * 4).astype(np.float64).reshape(-1, 4).sum(1)
    return ((u / 4294967296.0 - 2.0) * np.sqrt(3.0)).astype(np.float32).reshape(rows, cols)


def layer_projections(layer):
    key = f"{layer['module']}|{layer['type']}"
    return (torch.from_numpy(projection(key + "|out", SKETCH, layer["out"])),
            torch.from_numpy(projection(key + "|in", SKETCH, layer["in"])))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_lfs_pointer(path):
    return path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs")


def release_of(meta):
    """The Solstice 62M release a LoRA file says it was made for, from its safetensors metadata (None if it does not)."""
    m = re.fullmatch(r"solstice-(.+)", meta.get("ss_base_model_version", "")) or re.match(r"(\S+) teacher$", meta.get("base", ""))
    return m.group(1) if m else None


def find_adapters(api, cache, clones, release):
    """[(repo name, file name, local path, card text, train-config dict or None)] for every public adapter made for
    `release`, weights checked by sha256. Candidates are the fp32 files at the repo root and in a folder named after the
    release; only the safetensors header is read to tell which release each one is for."""
    repos = sorted(m.id.split("/")[1] for m in api.list_models(author=ORG, limit=1000)
                   if re.fullmatch(r"solstice-.+-(lora|slider)", m.id.split("/")[1]))
    found, other = [], []
    for repo in repos:
        info = api.model_info(f"{ORG}/{repo}", files_metadata=True)
        names = {s.rfilename for s in info.siblings}
        cands = [s for s in info.siblings if s.rfilename.endswith(".safetensors") and ".bf16." not in s.rfilename
                 and str(Path(s.rfilename).parent) in (".", release)]
        if not cands or "README.md" not in names:   # an empty or half-made repo (no adapter or card yet): skip it
            print(f"skip {repo}: no adapter or README yet", flush=True)
            continue
        files = []
        for s in cands:
            rel = release_of(api.parse_safetensors_file_metadata(f"{ORG}/{repo}", s.rfilename, token=False).metadata or {})
            if rel == release:
                files.append(s)
            else:
                other.append(f"{repo}/{s.rfilename} ({rel or 'no release in its metadata'})")
        if not files:
            continue
        card = Path(hf_hub_download(f"{ORG}/{repo}", "README.md", cache_dir=cache, token=False)).read_text()
        configs = {}
        for d in sorted({str(Path(s.rfilename).parent) for s in files}):
            name = "train-config.json" if d == "." else f"{d}/train-config.json"
            configs[d] = (json.loads(Path(hf_hub_download(f"{ORG}/{repo}", name, cache_dir=cache, token=False)).read_text())
                          if name in names else None)
        for s in sorted(files, key=lambda s: s.rfilename):
            want = (s.lfs or {}).get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None)
            local = clones / repo / s.rfilename if clones else None
            if local and local.is_file() and not is_lfs_pointer(local) and want and sha256(local) == want:
                path, src = local, "clone"
            else:
                path, src = Path(hf_hub_download(f"{ORG}/{repo}", s.rfilename, cache_dir=cache, token=False)), "hub"
            print(f"  {repo}/{s.rfilename}: {src}", flush=True)
            found.append((repo, s.rfilename, path, card, configs[str(Path(s.rfilename).parent)]))
    if other:
        print(f"{len(other)} files at the repo roots are for another release and are left out of {release}:", flush=True)
        for o in other:
            print("  " + o, flush=True)
    return found


def group_of(repo, card):
    short = re.sub(r"^solstice-|-(lora|slider)$", "", repo)
    if repo.endswith("-slider"):
        return "sliders"
    for g, names in GROUPS.items():
        if short in names:
            return g
    head = card.split("---")[1] if card.startswith("---") else ""
    tags = set(re.findall(r"^\s*-\s*(.+?)\s*$", head, re.M))
    for tag, g in (("character", "characters"), ("holiday", "holiday"), ("slider", "sliders"), ("tool", "tools")):
        if tag in tags:
            return g
    return "styles"


def factor(a, b, scale):
    """Thin SVD of scale * b @ a from the factors: U [out, r], S [r], V [in, r]."""
    qb, rb = torch.linalg.qr(b)
    qa, ra = torch.linalg.qr(a.T)
    u, s, vh = torch.linalg.svd(scale * rb @ ra.T)
    return qb @ u, s, qa @ vh.T


def spectrum_stats(s):
    e = s.double() ** 2
    tot = float(e.sum())
    if tot <= 0:
        return 0.0, 0, 0.0
    p = (e / tot).clamp(min=1e-30)
    erank = float(torch.exp(-(p * p.log()).sum()))
    r90 = int((torch.cumsum(e, 0) / tot < 0.9).sum()) + 1
    return erank, r90, float(e[0] / tot)


def r4(x):
    return float(f"{float(x):.4g}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="folder for downloads (several hundred MB)")
    p.add_argument("--release", default=next(iter(RELEASES)), choices=list(RELEASES),
                   help="Solstice 62M release to build (default: the newest)")
    p.add_argument("--clones", help="folder holding local clones named like the repos; used when the sha256 matches")
    p.add_argument("--teacher", help="local teacher.safetensors of the release (default: download)")
    p.add_argument("--prism", default=PRISM_REPO, help="Prism encoder repo id or folder for the text part")
    p.add_argument("--no-text", action="store_true")
    p.add_argument("--out", help="output folder (default: data/<release> next to index.html)")
    a = p.parse_args()
    R = RELEASES[a.release]
    site = Path(__file__).resolve().parent
    cache, out = Path(a.cache), Path(a.out) if a.out else site / "data" / a.release
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    api = HfApi(token=False)
    t0 = time.time()

    print("adapters:", flush=True)
    adapters = find_adapters(api, cache, Path(a.clones) if a.clones else None, a.release)
    teacher = a.teacher or hf_hub_download(BASE_REPO, R["teacher"], cache_dir=cache, token=False)
    base = {k: v.float() for k, v in load_file(str(teacher)).items()}

    # ---- adapters: metadata and factors --------------------------------------------------------------
    loras, raw = [], []
    for repo, fname, path, card, config in adapters:
        with safe_open(str(path), "pt") as f:
            meta = f.metadata() or {}
            tensors = {k: f.get_tensor(k).float() for k in f.keys()}
        modules = sorted({k.rsplit(".", 1)[0] for k in tensors})
        ranks = sorted({tensors[m + ".A"].shape[0] for m in modules})
        # the file's own rank and alpha (the scale is alpha / rank); with no metadata, the tensors' rank and alpha = rank,
        # as lora.js reads it
        rank_meta = float(meta.get("rank", ranks[0]))
        alpha = float(meta.get("alpha", rank_meta))
        stem = Path(fname).name[:-len(".safetensors")]
        multi = sum(r == repo for r, *_ in adapters) > 1
        short = re.sub(r"^solstice-|-(lora|slider)$", "", repo)
        # drift: the train-config next to the file; a card describes only the file at its repo root
        per_file = ((config or {}).get("files") or {}) if isinstance((config or {}).get("files"), dict) else {}
        file_cfg = per_file.get(Path(fname).name) or {}
        loss_change = (config or {}).get("untriggered_loss_change_pct")
        if isinstance(loss_change, dict):  # one value per file in the repo
            loss_change = loss_change.get(Path(fname).name)
        if loss_change is not None:
            drift = float(loss_change)
        elif file_cfg.get("untriggered_loss_change_pct") is not None:
            drift = float(file_cfg["untriggered_loss_change_pct"])
        else:
            m = DRIFT_RE.search(card) if "/" not in fname else None
            drift = float(m.group(1)) if m else None
        steps = meta.get("train_steps")
        trained_rank = meta.get("reduced_from_rank") or (config or {}).get("trained_rank")
        lo = {
            "id": f"{short}/{stem}" if multi else short,
            "name": re.sub(r"^Solstice 62M | \(d62-\d+\)$", "", meta.get("modelspec.title", stem)),
            "repo": f"{ORG}/{repo}", "file": fname, "group": group_of(repo, card),
            "trigger": meta.get("trigger", ""), "rank": ranks[0] if len(ranks) == 1 else ranks,
            "alpha": alpha, "scale": alpha / rank_meta, "blocks": meta.get("blocks", ""),
            "steps": int(steps) if steps else None,
            "lr": float(meta["ss_learning_rate"]) if meta.get("ss_learning_rate") else None,
            "sprites": int(meta["train_sprites"]) if meta.get("train_sprites") else None,
            "val_loss": float(meta["val_loss"]) if meta.get("val_loss") else None,
            "prior": meta.get("prior_preservation") == "true",
            "date": meta.get("modelspec.date"), "desc": meta.get("modelspec.description", ""),
            "drift": drift,
            "modules": len(modules),
        }
        if trained_rank and int(float(trained_rank)) != lo["rank"]:
            lo["trained_rank"] = int(float(trained_rank))   # trained at this rank, then cut to `rank` by SVD
        if meta.get("slider") == "true":
            lo["slider"] = [meta.get("slider_minus", ""), meta.get("slider_plus", "")]
        loras.append(lo)
        raw.append((tensors, alpha / rank_meta, set(modules)))
    order = sorted(range(len(loras)), key=lambda i: (GROUP_ORDER.index(loras[i]["group"]), loras[i]["id"]))
    loras, raw = [loras[i] for i in order], [raw[i] for i in order]
    group_order = [g for g in GROUP_ORDER if any(lo["group"] == g for lo in loras)]   # groups with a LoRA in this release
    n = len(loras)
    rmax = max(t[k].shape[0] for t, _, _ in raw for k in t if k.endswith(".A"))
    print(f"{n} adapters, max rank {rmax}", flush=True)

    # ---- layers ----------------------------------------------------------------------------------
    all_modules = set().union(*(m for _, _, m in raw))
    layers = []
    for stack, sid, _, _ in STAGES:
        blocks = sorted({int(m.split(".")[1]) for m in all_modules if m.split(".")[0] == stack})
        for b in blocks:
            for suffix, parts in TYPES.items():
                mod = f"{stack}.{b}.{suffix}"
                if mod not in all_modules:
                    continue
                w = base[mod + ".weight"]
                for tid, third in parts:
                    rows = slice(None) if third is None else slice(third * w.shape[0] // 3, (third + 1) * w.shape[0] // 3)
                    wb = w[rows]
                    layers.append({"module": mod, "stage": sid, "block": b, "type": tid, "rows": rows,
                                   "out": wb.shape[0], "in": wb.shape[1], "base_fro": float(wb.norm()),
                                   "base_s1": float(torch.linalg.matrix_norm(wb, 2))})
    unknown = [m for m in all_modules if not any(l["module"] == m for l in layers)]
    if unknown:
        print(f"WARNING: {len(unknown)} adapted modules are not attention or MLP linears and are left out: {unknown[:5]}")
    nl = len(layers)
    print(f"{nl} layers", flush=True)

    # ---- per-layer analysis ----------------------------------------------------------------------
    fro = np.full((n, nl), np.nan, np.float32)
    s1 = np.full((n, nl), np.nan, np.float32)
    erank = np.full((n, nl), np.nan, np.float32)
    r90 = np.zeros((n, nl), np.uint8)
    top1 = np.full((n, nl), np.nan, np.float32)
    spec = np.zeros((n, nl, rmax), np.float32)
    init_share = np.full((n, nl), np.nan, np.float32)
    a_cos = np.full((n, nl), np.nan, np.float32)
    cos = np.zeros((nl, n, n), np.float32)
    ov_out = np.full((nl, n, n), np.nan, np.float32)
    ov_in = np.full((nl, n, n), np.nan, np.float32)
    sketch = np.zeros((n, nl, SKETCH, SKETCH), np.float32)
    vcache = {}   # (lora, layer) -> scale-weighted right factors for the text part
    for li, L in enumerate(layers):
        have = [i for i in range(n) if L["module"] in raw[i][2]]
        d_out, d_in = L["out"], L["in"]
        r_out, r_in = layer_projections(L)
        U = torch.zeros(n, d_out, rmax)
        V = torch.zeros(n, d_in, rmax)
        S = torch.zeros(n, rmax)
        for i in have:
            t, scale, _ = raw[i]
            A, B = t[L["module"] + ".A"], t[L["module"] + ".B"][L["rows"]]
            u, s, v = factor(A, B, scale)
            r = s.shape[0]
            U[i, :, :r], S[i, :r], V[i, :, :r] = u, s, v
            fro[i, li], s1[i, li] = float(s.norm()), float(s[0])
            erank[i, li], r90[i, li], top1[i, li] = spectrum_stats(s)
            spec[i, li, :r] = s.numpy()
            sketch[i, li] = (scale * (r_out @ B) @ (A @ r_in.T)).numpy()
        # the starting A, estimated as the element-wise median over the adapters of the commonest rank
        rk = [raw[i][0][L["module"] + ".A"].shape[0] for i in have]
        common = max(set(rk), key=rk.count)
        same = [i for i, r in zip(have, rk) if r == common]
        A0 = torch.stack([raw[i][0][L["module"] + ".A"] for i in same]).median(0).values
        Q0 = torch.linalg.qr(A0.T)[0]
        for i in have:
            Ai = raw[i][0][L["module"] + ".A"]
            init_share[i, li] = float((V[i, :, :TOP_K].T @ Q0).pow(2).sum() / TOP_K)
            if Ai.shape == A0.shape:
                a_cos[i, li] = float((Ai * A0).sum() / (Ai.norm() * A0.norm()))
        US = U * S[:, None, :]
        UtU = torch.einsum("iar,jas->ijrs", US, US)
        VtV = torch.einsum("iar,jas->ijrs", V, V)
        inner = (UtU * VtV).sum((2, 3))
        nrm = S.norm(dim=1)
        c = inner / (nrm[:, None] * nrm[None, :]).clamp(min=1e-30)
        Uk, Vk = U[:, :, :TOP_K], V[:, :, :TOP_K]
        oo = torch.einsum("iar,jas->ijrs", Uk, Uk).pow(2).sum((2, 3)) / TOP_K
        oi = VtV[:, :, :TOP_K, :TOP_K].pow(2).sum((2, 3)) / TOP_K
        mask = torch.zeros(n, dtype=torch.bool)
        mask[have] = True
        pair = mask[:, None] & mask[None, :]
        cos[li] = torch.where(pair, c, torch.zeros(())).numpy()
        ov_out[li] = torch.where(pair, oo, torch.full((), float("nan"))).numpy()
        ov_in[li] = torch.where(pair, oi, torch.full((), float("nan"))).numpy()
        if L["type"] in ("ca.k", "ca.v"):
            for i in have:
                vcache[(i, li)] = (V[i] * S[i][None, :]).clone()   # ||dW x|| = ||S V^T x||
    print(f"layer analysis done at {time.time() - t0:.0f}s", flush=True)

    # ---- whole-adapter similarity, map and group statistics ----------------------------------------------
    f2 = np.nan_to_num(fro).astype(np.float64)
    inner_all = np.einsum("lij,il,jl->ij", cos.astype(np.float64), f2, f2)
    tot = np.sqrt(np.diag(inner_all))
    cos_all = inner_all / np.outer(tot, tot)
    np.fill_diagonal(cos_all, 1.0)

    def pca(gram, k=6):
        g = gram - gram.mean(0, keepdims=True) - gram.mean(1, keepdims=True) + gram.mean()
        w, v = np.linalg.eigh(g)
        idx = np.argsort(w)[::-1][:k]
        lam = np.clip(w[idx], 1e-12, None)
        return v[:, idx] * np.sqrt(lam), lam / np.clip(w, 0, None).sum(), lam

    # "which way" map: PCA of the unit-length whole-adapter changes, done exactly from their cosine matrix
    pc_dir, var_dir, lam_dir = pca(cos_all)
    # "where" map: PCA of each adapter's layer profile (log relative norm, minus its own mean; 0 where not adapted)
    base_fro = np.array([l["base_fro"] for l in layers])
    prof = np.log(np.where(np.isnan(fro), np.nan, fro / base_fro[None, :]))
    prof = np.nan_to_num(prof - np.nanmean(prof, 1, keepdims=True))
    prof_mean = prof.mean(0)
    prof = prof - prof_mean
    pc_prof, var_prof, lam_prof = pca(prof @ prof.T)
    prof_load = (prof.T @ pc_prof) / lam_prof[None, :]         # a new profile p maps to (p - prof_mean) @ prof_load
    assert np.allclose(prof @ prof_load, pc_prof, atol=1e-6)
    dist = 1 - cos_all
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    leaf = leaves_list(linkage(squareform(dist, checks=False), "average")).tolist()

    groups = np.array([group_order.index(l["group"]) for l in loras])
    off = ~np.eye(n, dtype=bool)

    def sep(labels):
        same = (labels[:, None] == labels[None, :]) & off
        return cos_all[same].mean() - cos_all[~same & off].mean()

    rng = np.random.default_rng(0)
    observed = sep(groups)
    perms = np.array([sep(rng.permutation(groups)) for _ in range(5000)])
    nn3 = np.argsort(-(cos_all - 2 * np.eye(n)), 1)[:, :3]
    group_stats = {"within_minus_between": r4(observed), "perm_p": r4((perms >= observed).mean()),
                   "perm_n": 5000, "nn3_same_group": r4((groups[nn3] == groups[:, None]).mean()),
                   "nn3_chance": r4(sum((groups == g).sum() * ((groups == g).sum() - 1) for g in set(groups)) / (n * (n - 1))),
                   "mean": [[None] * len(group_order) for _ in group_order]}
    for gi in range(len(group_order)):
        for gj in range(len(group_order)):
            m = (groups[:, None] == gi) & (groups[None, :] == gj) & off
            if m.any():
                group_stats["mean"][gi][gj] = r4(cos_all[m].mean())

    # ---- text: how strongly each cross-attention change responds to phrases --------------------------------
    text = None
    if not a.no_text:
        from transformers import AutoModel, AutoTokenizer
        rev = R["prism_revision"] if a.prism == PRISM_REPO else None
        tok = AutoTokenizer.from_pretrained(a.prism, cache_dir=cache, revision=rev, trust_remote_code=False)
        enc = AutoModel.from_pretrained(a.prism, cache_dir=cache, revision=rev, trust_remote_code=True).float().eval()
        phrases, owner = [], {}
        for i, lo in enumerate(loras):
            own = [t.strip() for t in lo["trigger"].split(",") if t.strip()] or [w for w in lo.get("slider", []) if w]
            for ph in own:
                if ph not in phrases:
                    phrases.append(ph)
                owner.setdefault(i, []).append(phrases.index(ph))
        n_trig = len(phrases)
        phrases += [c for c in CONTROLS if c not in phrases]
        is_ctrl = np.array([j >= n_trig for j in range(len(phrases))])
        prefix = len(TEMPLATE.format(caption=""))
        states = []
        for j in range(0, len(phrases), 32):
            chunk = phrases[j:j + 32]
            o = enc.encode(chunk, tok).tokens.float()
            offs = tok([TEMPLATE.format(caption=c) for c in chunk], padding="max_length", max_length=o.shape[1],
                       truncation=True, return_offsets_mapping=True)["offset_mapping"]
            for row, om in zip(o, offs):
                keep = [k for k, (s, e) in enumerate(om) if e > s and s >= prefix - 1]
                states.append(row[keep])
        norm_w = base["text_norm.weight"]

        def ctx(x, proj):   # RMSNorm then the stack's text projection, as model.py
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
            return y @ base[proj + ".weight"].T + base[proj + ".bias"]

        proj_of = {sid: proj for _, sid, _, proj in STAGES}
        tl = [li for li, L in enumerate(layers) if L["type"] in ("ca.k", "ca.v")]
        gain = np.full((n, len(tl), len(phrases)), np.nan, np.float32)
        for q, li in enumerate(tl):
            L = layers[li]
            W = base[L["module"] + ".weight"]
            xs = [ctx(s, proj_of[L["stage"]]) for s in states]
            den = torch.stack([(x @ W.T).pow(2).sum() for x in xs]).sqrt()
            for i in range(n):
                if (i, li) in vcache:
                    num = torch.stack([(x @ vcache[(i, li)]).pow(2).sum() for x in xs]).sqrt()
                    gain[i, q] = (num / den).numpy()
        # per adapter: root-mean-square over its layers, then compared with the control phrases
        g_all = np.sqrt(np.nanmean(gain.astype(np.float64) ** 2, 1))
        mu, sd = g_all[:, is_ctrl].mean(1), g_all[:, is_ctrl].std(1)
        z = (g_all - mu[:, None]) / sd[:, None]
        for i, lo in enumerate(loras):
            if i in owner:
                own = owner[i]
                rank_among = [int((g_all[i] > g_all[i, j]).sum()) + 1 for j in own]
                lo["text"] = {"own": own, "z": r4(z[i, own].mean()), "best_rank": min(rank_among),
                              "ratio": r4(g_all[i, own].mean() / mu[i])}
        text = {"encoder": PRISM_REPO if a.prism == PRISM_REPO else "Prism 60M (local folder)", "revision": rev,
                "phrases": phrases, "n_trigger": n_trig, "layers": tl}
        print(f"text part done at {time.time() - t0:.0f}s", flush=True)

    # ---- sketches: int8 per layer, and how well their cosines track the exact ones ------------------------
    peak = np.abs(sketch).reshape(n, nl, -1).max(2)
    sk8 = np.round(sketch / np.where(peak > 0, peak, 1)[:, :, None, None] * 127).astype(np.int8)
    flat = sk8.reshape(n, nl, -1).astype(np.float64)
    flat /= np.clip(np.linalg.norm(flat, axis=2, keepdims=True), 1e-30, None)
    cos_sk = np.einsum("ilk,jlk->lij", flat, flat)
    both = ~np.isnan(ov_out) & off[None]
    sk_all = np.einsum("lij,il,jl->ij", cos_sk, f2, f2) / np.outer(tot, tot)
    ex_nn = np.argsort(-(cos_all - 2 * np.eye(n)), 1)
    sk_nn = np.argsort(-(sk_all - 2 * np.eye(n)), 1)
    sketch_stats = {
        "size": SKETCH,
        "layer_r": r4(np.corrcoef(cos[both], cos_sk[both])[0, 1]),
        "layer_mae": r4(np.abs(cos[both] - cos_sk[both]).mean()),
        "overall_r": r4(np.corrcoef(cos_all[off], sk_all[off])[0, 1]),
        "overall_mae": r4(np.abs(cos_all[off] - sk_all[off]).mean()),
        "overall_max_err": r4(np.abs(cos_all[off] - sk_all[off]).max()),
        "nn1_agree": r4((ex_nn[:, 0] == sk_nn[:, 0]).mean()),
        "top5_overlap": r4(np.mean([len(set(ex_nn[i, :5]) & set(sk_nn[i, :5])) / 5 for i in range(n)])),
    }
    print("sketch check:", sketch_stats, flush=True)

    # ---- write -----------------------------------------------------------------------------------
    blobs, index, pos = [], {}, 0

    def put(name, arr):
        nonlocal pos
        raw_bytes = np.ascontiguousarray(arr).tobytes()
        index[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "offset": pos}
        pad = (-len(raw_bytes)) % 8
        blobs.append(raw_bytes + b"\0" * pad)
        pos += len(raw_bytes) + pad

    def q8(x):   # 0..1 -> 0..254, 255 = missing
        return np.where(np.isnan(x), 255, np.clip(np.round(np.nan_to_num(x) * 254), 0, 254)).astype(np.uint8)

    put("fro", fro)
    put("s1", s1)
    put("erank", erank)
    put("r90", r90)
    put("top1", top1)
    put("spec", spec)
    put("init_share", q8(init_share))
    put("a_cos", a_cos)
    put("cos", np.round(cos * 32767).astype(np.int16))
    put("ov_out", q8(ov_out))
    put("ov_in", q8(ov_in))
    put("pc_dir", pc_dir.astype(np.float32))
    put("pc_prof", pc_prof.astype(np.float32))
    put("prof_load", prof_load.astype(np.float32))
    put("prof_mean", prof_mean.astype(np.float32))
    put("gram_row_mean", cos_all.mean(1).astype(np.float32))
    put("sketch", sk8)
    if text:
        put("gain", gain)
    (out / "tensors.bin").write_bytes(b"".join(blobs))
    for L in layers:
        del L["rows"]
        L["base_fro"], L["base_s1"] = r4(L["base_fro"]), r4(L["base_s1"])
    reduced = sum("trained_rank" in lo for lo in loras)
    data = {
        "built": time.strftime("%Y-%m-%d"),
        "base": {"repo": BASE_REPO, "file": R["teacher"], "release": a.release, "label": R["label"], "title": R["title"]},
        # a LoRA cut to a lower rank by SVD no longer holds the random A it started from, so the shared-start measures
        # (input side inside the starting A) only mean something when no LoRA in the set was cut
        "shared_start": reduced == 0, "reduced": reduced,
        "top_k": TOP_K, "rmax": rmax, "group_order": group_order,
        "stages": [{"id": sid, "label": label} for _, sid, label, _ in STAGES if any(l["stage"] == sid for l in layers)],
        "types": [{"id": t, "label": TYPE_LABEL[t]} for t in TYPE_ORDER], "layers": layers, "loras": loras,
        "leaf_order": leaf, "var_dir": [r4(v) for v in var_dir], "var_prof": [r4(v) for v in var_prof],
        "lam_dir": [float(v) for v in lam_dir], "gram_mean": float(cos_all.mean()), "sketch": sketch_stats,
        "group_stats": group_stats, "text": text, "tensors": index,
    }
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote {out}/data.json ({(out / 'data.json').stat().st_size / 1e6:.2f} MB) and tensors.bin ({pos / 1e6:.2f} MB) "
          f"in {time.time() - t0:.0f}s")
    if out.parent == site / "data":
        write_versions(site / "data", site / "versions.json")


def write_versions(data_dir, path):
    """versions.json: one entry per built release, newest first, for the page's model picker."""
    order = list(RELEASES)
    found = []
    for f in sorted(data_dir.glob("*/data.json")):
        d = json.loads(f.read_text())
        rel = f.parent.name
        info = RELEASES.get(rel, {"label": rel, "title": f"Solstice 62M {rel}"})
        found.append({"id": rel, "label": info["label"], "title": info["title"], "built": d.get("built"),
                      "loras": len(d["loras"]), "bytes": f.stat().st_size + (f.parent / "tensors.bin").stat().st_size})
    found.sort(key=lambda v: order.index(v["id"]) if v["id"] in order else len(order))
    path.write_text(json.dumps({"default": found[0]["id"], "models": found}, indent=1) + "\n")
    print("versions.json: " + ", ".join(f"{v['id']} ({v['label']}, {v['loras']} LoRAs, {v['bytes'] / 1e6:.1f} MB)" for v in found))


if __name__ == "__main__":
    main()
