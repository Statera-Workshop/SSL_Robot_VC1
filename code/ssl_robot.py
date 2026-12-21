"""ssl_robot.py - robot visual representations with public weights, first-pass check (S-infer + linear probe).

    python p3/ssl_robot.py --model r3m     # r3m | vc1
R3M (Nair et al. 2022): ResNet-18 pre-trained on Ego4D (time-contrastive + video-language alignment); official
package facebookresearch/r3m (weights fetched by the package). VC-1 (Majumdar et al. 2023): ViT-B/16 MAE
pre-trained on egocentric video + ImageNet (CortexBench); official package facebookresearch/eai-vc vc_models.
Packages are installed with --no-deps into the Phase 3 env on first use; if install or weight download fails the
job is blocked.
Checks (registry 14.2 S-infer, adapted to an encoder): (1) loads and returns one embedding per image of the stated
size, (2) the same 32 inputs twice give identical embeddings, (3) linear probe on Crop36 (36 classes; 10000 train
crops, all test crops, 224 px RGB) above the same architecture with random weights.
Learning paradigm of the original training: self_supervised (R3M also uses language annotations: weakly_supervised
stage); weights_origin = public. No training here (not a TrainingRun).
"""
import argparse
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import common, finish, make_run, seed  # noqa: E402
from sslkit import linear_probe  # noqa: E402

PKG = {"r3m": ("r3m", ["git+https://github.com/facebookresearch/r3m.git"], ["gdown", "omegaconf", "hydra-core"]),
       "vc1": ("vc_models", ["git+https://github.com/facebookresearch/eai-vc.git#subdirectory=vc_models"],
               ["omegaconf", "hydra-core", "timm", "six"])}


def ensure(m):
    mod, pkgs, deps = PKG[m]
    try:
        __import__(mod)
        return None
    except ImportError:
        pass
    for p in deps:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", p], check=False)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps"] + pkgs, capture_output=True,
                       text=True)
    try:
        __import__(mod)
        return None
    except ImportError as e:
        return f"install: {e} {r.stderr[-200:]}"


def load(m, dev):
    if m == "r3m":
        from r3m import load_r3m
        net = load_r3m("resnet18").to(dev).eval()

        def emb(model, x01):                                    # R3M takes [0, 255] RGB, normalises inside
            return model(x01 * 255.0)
        return net, emb, 512
    from vc_models.models.vit import model_utils
    net, dim, tf, _ = model_utils.load_model(model_utils.VC1_BASE_NAME)
    net = net.to(dev).eval()

    def emb(model, x01):
        return model(tf(x01))
    return net, emb, dim


def reinit(model):
    r = copy.deepcopy(model)
    for mod in r.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    return r.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(PKG))
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    s = seed()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = make_run(f"ssl_{a.model}", "SSL_A", "S-infer", a.max_min)
    err = ensure(a.model)
    if err:
        return finish(run, "blocked", err[:200])
    try:
        net, emb, dim = load(a.model, dev)
    except Exception as e:                                                 # weight download / config failure
        return finish(run, "blocked", f"load: {type(e).__name__}: {str(e)[:150]}")
    ref = reinit(net)
    data, _ = common.load_crops(dev)
    g = np.random.default_rng(s)
    itr = torch.from_numpy(g.choice(len(data["train"][0]), min(a.n_train, len(data["train"][0])), replace=False))
    xtr, ytr = data["train"][0][itr.to(dev)], data["train"][1][itr.to(dev)]
    xte, yte = data["test"]

    @torch.no_grad()
    def feats(model, x, bs=128):
        out = []
        for i in range(0, len(x), bs):
            b = F.interpolate((x[i:i + bs] + 1) / 2, size=224, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            out.append(emb(model, b).float().reshape(len(b), -1))
        return torch.cat(out)

    e1, e2 = feats(net, xte[:32]), feats(net, xte[:32])
    shape_ok = e1.shape == (32, dim)
    stable = torch.allclose(e1, e2, atol=1e-5)
    acc = linear_probe(feats(net, xtr), ytr, feats(net, xte), yte, 36)
    acc_ref = linear_probe(feats(ref, xtr), ytr, feats(ref, xte), yte, 36)
    ok = shape_ok and stable and acc > acc_ref
    reason = "loads, stable output, probe above random-init" if ok else \
        ("output shape" if not shape_ok else "repeated output differs" if not stable else "probe not above random-init")
    finish(run, "pass" if ok else "fail", reason, "linear-probe top-1 (36 classes)", acc, acc_ref,
           f"public weights, inference only; embedding {dim}-d; repeated-input identical {stable}; probe "
           f"{len(xtr)} train / {len(xte)} test crops at 224 px")


if __name__ == "__main__":
    main()
