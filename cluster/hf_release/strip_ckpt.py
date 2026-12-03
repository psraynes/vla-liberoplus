"""Build the public release checkpoint of the LIBERO-Plus fine-tuned TurboVLA, then verify it.

Keeps only what inference needs: the EMA weights (the ones every reported number used), stored under both
`ema_model_state_dict` (required by TurboVLA's official LIBERO evaluator) and `model_state_dict` (read by loaders
that only know that key), plus `model_config` and `global_step`. Drops the raw training weights, optimizer,
scheduler and anything else from training. torch.save stores the shared tensors once, so the file is not doubled.

    lp-exec.sh python -u strip_ckpt.py <source.pth> <release.pth>
"""

import hashlib
import os
import sys

import torch

src, out = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
print("source:", src, f"({os.path.getsize(src) / 1e9:.2f} GB)")
print("source keys:", sorted(ck))

ema, raw = ck["ema_model_state_dict"], ck["model_state_dict"]
assert set(ema) == set(raw), "EMA and raw weights have different keys"
for k, v in ema.items():
    assert torch.is_tensor(v) and v.shape == raw[k].shape, f"bad tensor {k}"
bad = [k for k, v in ema.items() if v.is_floating_point() and not torch.isfinite(v).all()]
assert not bad, f"non-finite EMA tensors: {bad[:5]}"
n_params = sum(v.numel() for v in ema.values())
dtypes = sorted({str(v.dtype) for v in ema.values()})
print(f"EMA weights: {len(ema)} tensors, {n_params / 1e6:.1f}M values, dtypes {dtypes}")
print("global_step:", ck.get("global_step"), " ema_decay:", ck.get("ema_decay"))

# Report any account-specific paths in the config, so they can be removed before publishing.
def walk(x, where="model_config"):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from walk(v, f"{where}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from walk(v, f"{where}[{i}]")
    elif isinstance(x, str) and ("/home/" in x or "/scratch/" in x or "/archive/" in x or os.environ.get("USER", "@@") in x):
        yield where, x

cfg = ck["model_config"]
cfg_view = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", {"value": repr(cfg)})
print("model_config type:", type(cfg).__name__, "keys:", sorted(cfg_view)[:40])
paths = list(walk(cfg_view))
print("account-specific strings in source model_config:", paths if paths else "none")

# Replace the local backbone paths with the released checkpoint's values (or public Hugging Face ids if those are
# local paths too). The evaluator passes the BERT and DINOv3 paths explicitly, so these fields are informational.
HF_IDS = {"text": "google-bert/bert-base-uncased", "vision": "facebook/dinov3-vitb16-pretrain-lvd1689m"}
ref = sys.argv[3] if len(sys.argv) > 3 else None
ref_cfg = torch.load(ref, map_location="cpu", weights_only=False).get("model_config", {}) if ref else {}
for part, hf_id in HF_IDS.items():
    old = cfg[part]["model_name_or_path"]
    ref_val = ref_cfg.get(part, {}).get("model_name_or_path") if isinstance(ref_cfg, dict) else None
    print(f"released checkpoint {part}.model_name_or_path: {ref_val!r}")
    new = ref_val if ref_val and not ref_val.startswith("/") else hf_id
    cfg[part]["model_name_or_path"] = new
    print(f"{part}.model_name_or_path: {old!r} -> {new!r}")
paths = list(walk(cfg_view))
assert not paths, f"account-specific strings remain in model_config: {paths}"
print("account-specific strings in release model_config: none")

ema = {k: v.detach().clone().contiguous() for k, v in ema.items()}
release = {
    "model_state_dict": ema,
    "ema_model_state_dict": ema,
    "model_config": cfg,
    "global_step": ck["global_step"],
    "ema_decay": ck.get("ema_decay"),
}
del ck, raw
torch.save(release, out)

# Verify: reload and compare every tensor bit for bit with the source EMA weights.
re = torch.load(out, map_location="cpu", weights_only=False)
assert sorted(re) == sorted(release), f"unexpected keys {sorted(re)}"
for key in ("model_state_dict", "ema_model_state_dict"):
    assert set(re[key]) == set(ema), f"{key}: key mismatch"
    for k, v in ema.items():
        assert torch.equal(re[key][k], v) and re[key][k].dtype == v.dtype, f"{key}.{k} differs"
h = hashlib.sha256()
with open(out, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
print("release:", out, f"({os.path.getsize(out) / 1e9:.2f} GB)")
print("release keys:", sorted(re))
print("sha256:", h.hexdigest())
print("VERIFIED: release weights equal the source EMA weights bit for bit")
