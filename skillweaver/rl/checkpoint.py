"""Atomic round commits. Partial rounds remain audit records, never model commits."""
from pathlib import Path
import os
import random
from uuid import uuid4
from .runtime import atomic_json


def save_checkpoint(out, completed_round, model, optimizer, scaler, compatibility, metrics=None):
    import torch
    import numpy as np
    root = Path(out) / "checkpoints"
    root.mkdir(exist_ok=True)
    final = root / f"round_{completed_round:03d}"
    if final.exists():
        raise ValueError("Refusing to overwrite a committed checkpoint")
    stage = root / (".writing-" + uuid4().hex)
    stage.mkdir()
    options = {"selected_adapters": ["default"]} if "previous" in getattr(model, "peft_config", {}) else {}
    model.save_pretrained(stage / "adapter", **options)
    torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "completed_round": completed_round}, stage / "training_state.pt")
    with (stage / "training_state.pt").open("rb") as stream:
        os.fsync(stream.fileno())
    atomic_json(stage / "complete.json", {"completed_round": completed_round,
                "compatibility": compatibility, "metrics": metrics})
    os.replace(stage, final)
    return final


def restore_checkpoint(path, optimizer, scaler):
    import torch
    import numpy as np
    state = torch.load(Path(path) / "training_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    return state["completed_round"]


def save_update(path, identity, model, optimizer, scaler, stats):
    """One rolling, atomic LoRA/Adam snapshot until the round commits."""
    import torch
    import numpy as np
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(dict(identity=identity, stats=stats,
            params={k: v.detach() for k, v in model.named_parameters() if v.requires_grad},
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
            cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
            python=random.getstate(), numpy=np.random.get_state()), stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def resume_update(path, identity, policy, optimizer, scaler):
    import torch
    import numpy as np
    from .local_policy import sync_trainable
    state = torch.load(path, map_location="cpu", weights_only=False)
    params = {k: v for k, v in policy.network.named_parameters() if v.requires_grad}
    if state["identity"] != identity or params.keys() != state["params"].keys():
        raise ValueError("Update checkpoint does not match rollouts or model")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(state["params"][key])
    if policy.peer:
        sync_trainable(policy.network, policy.peer.network)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    return state["stats"]
