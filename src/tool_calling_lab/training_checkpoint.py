"""One atomic optimizer-boundary checkpoint per training attempt."""

import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile


IDENTITY_KEYS = (
    "kind",
    "strategy",
    "seed",
    "selection_seed",
    "config_sha256",
    "manifest_sha256",
    "dependency_lock_sha256",
    "execution_source_sha256",
    "protocol",
    "prompt_profile",
    "adapter_sha256",
    "campaign",
    "gpu_uuid",
)


def training_identity(record, examples):
    digest = hashlib.sha256()
    for example in examples:
        digest.update(json.dumps([example["input_ids"], example["labels"]], separators=(",", ":")).encode())
        digest.update(b"\n")
    return {
        "source": {key: record.get(key) for key in IDENTITY_KEYS},
        "example_order_sha256": digest.hexdigest(),
    }


def _trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def save(path, model, optimizer, identity, progress, device):
    import numpy as np
    import torch

    name, keys, position, has_gauss, cached = np.random.get_state()
    state = dict(
        version=1,
        identity=identity,
        progress=progress,
        optimizer=optimizer.state_dict(),
        parameters={n: p.detach().cpu() for n, p in _trainable(model).items()},
        python_rng=random.getstate(),
        numpy_rng=(name, keys.tolist(), position, has_gauss, cached),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with temporary.open("wb") as stream:
            torch.save(state, stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def restore(path, model, optimizer, identity, device):
    import numpy as np
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1 or state["identity"] != identity:
        raise ValueError("Checkpoint source or shuffled examples differ")
    params = _trainable(model)
    if params.keys() != state["parameters"].keys():
        raise ValueError("Checkpoint trainable parameters differ")
    with torch.no_grad():
        for name, param in params.items():
            saved = state["parameters"][name]
            if param.shape != saved.shape or param.dtype != saved.dtype:
                raise ValueError("Checkpoint adapter shape or dtype differs")
            param.copy_(saved)
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    name, keys, position, has_gauss, cached = state["numpy_rng"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["progress"]
