"""Spirit — the bottled output of a distillation run.

A Spirit bundles model weights + tokenizer + recipe + metrics so it can be
deployed, audited, forked, and shared.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from distillarium.engine.core import AttentionOnlyTransformer
from distillarium.engine.tokenizer import FunctionCallTokenizer
from distillarium.recipe import Recipe


@dataclass
class Spirit:
    """A bottled, deployable Spirit."""
    name: str
    recipe: Recipe
    model: AttentionOnlyTransformer
    tokenizer: FunctionCallTokenizer
    metrics: dict[str, Any] = field(default_factory=dict)
    loss_curve: list[float] = field(default_factory=list)
    n_params: int = 0

    @property
    def proof(self) -> int:
        """The headline proof — main task metric × 100, rounded."""
        for key in ("tool_name_accuracy", "exact_call_accuracy", "macro_f1", "accuracy"):
            if key in self.metrics:
                v = self.metrics[key]
                if isinstance(v, (int, float)):
                    return round(v * 100 if v <= 1.0 else v)
        return 0

    def save(self, path: str | Path) -> Path:
        """Save the Spirit as a single .pt file (PyTorch native)."""
        from distillarium import __version__

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "name": self.name,
                "recipe": self.recipe.to_dict(),
                "model_state_dict": self.model.state_dict(),
                "model_config": {
                    "vocab_size": self.model.vocab_size,
                    "d_model": self.recipe.student.d_model,
                    "n_heads": self.recipe.student.n_heads,
                    "n_layers": self.recipe.student.n_layers,
                    "max_seq_len": self.recipe.student.max_seq_len,
                },
                "tokenizer_state": self._serialize_tokenizer(),
                "metrics": self.metrics,
                "loss_curve": self.loss_curve,
                "n_params": self.n_params,
                "distillarium_version": __version__,
            },
            path,
        )
        return path

    def _serialize_tokenizer(self) -> dict:
        """Serialize the tokenizer's HF backing object to bytes."""
        if self.tokenizer._tokenizer is None:
            return {}
        # PreTrainedTokenizerFast can save to a temp dir then we read the json
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            self.tokenizer._tokenizer.save_pretrained(tmpdir)
            files: dict[str, bytes] = {}
            for p in Path(tmpdir).iterdir():
                files[p.name] = p.read_bytes()
            return {"hf_files": files, "vocab_size": self.tokenizer.vocab_size}


def _torch_load(path: Path) -> dict:
    """Read a checkpoint on CPU. Tensors and plain containers only, first.

    The tensors-only reader cannot run code stored in the file, which matters
    for a checkpoint downloaded from the internet. Files with other pickled
    objects fall back to the full reader, with a warning.
    """
    import pickle
    import warnings

    try:
        return torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError:
        warnings.warn(
            f"{path} holds objects the tensors-only reader refuses; loading it "
            "with the full pickle reader. Do this only for files you trust.",
            stacklevel=3,
        )
        return torch.load(path, weights_only=False, map_location="cpu")


def _config_from_state_dict(state: dict) -> dict:
    """Read vocab size, width, depth and context length off the weight shapes.

    The number of attention heads is not stored in any shape, so it is not
    returned here.
    """
    try:
        vocab_size, d_model = state["tok_emb.weight"].shape
        max_seq_len = state["pos_emb.weight"].shape[0]
    except KeyError as e:
        raise ValueError(
            f"model_state_dict has no {e.args[0]!r}: not a distillarium student"
        ) from None
    layer_ids = {
        int(k.split(".")[1]) for k in state if k.startswith("layers.")
    }
    return {
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "max_seq_len": int(max_seq_len),
        "n_layers": len(layer_ids),
    }


def _as_tokenizer(tokenizer, vocab_size: int) -> FunctionCallTokenizer:
    """Accept a FunctionCallTokenizer, or a path to a Hugging Face tokenizer
    folder (or its tokenizer.json), and check it against the model."""
    if tokenizer is None:
        import warnings

        warnings.warn(
            "No tokenizer was given and the checkpoint holds none: the model "
            "loads, but text cannot be encoded or decoded until a tokenizer "
            "trained on the original Mash is supplied.",
            stacklevel=3,
        )
        return FunctionCallTokenizer(vocab_size=vocab_size)
    if not isinstance(tokenizer, FunctionCallTokenizer):
        from transformers import PreTrainedTokenizerFast

        tp = Path(tokenizer)
        hf = (
            PreTrainedTokenizerFast(
                tokenizer_file=str(tp),
                unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                sep_token="[SEP]", mask_token="[MASK]",
            )
            if tp.is_file()
            else PreTrainedTokenizerFast.from_pretrained(tp)
        )
        tokenizer = FunctionCallTokenizer(vocab_size=hf.vocab_size)
        tokenizer._tokenizer = hf
        tokenizer._trained = True
    if tokenizer.get_vocab_size() != vocab_size:
        raise ValueError(
            f"tokenizer has {tokenizer.get_vocab_size()} tokens but the model "
            f"was trained with {vocab_size}"
        )
    return tokenizer


def load_spirit(
    path: str | Path,
    recipe: Recipe | dict | str | Path | None = None,
    tokenizer: FunctionCallTokenizer | str | Path | None = None,
) -> Spirit:
    """Load a Spirit from a .pt file, onto the CPU.

    Two file layouts are read:

    * A Spirit written by ``Spirit.save`` (``distillery distill``): weights,
      model config, recipe, tokenizer and scores in one file. ``recipe`` and
      ``tokenizer`` are not needed.
    * A training checkpoint written by ``FunctionCallTrainer.save_checkpoint``
      (the ``needle-0.1.0.pt`` offered on the site): weights, optimizer state
      and loss history only. The recipe is needed, because the head count is
      not stored in the weights; pass the recipe the model was trained with
      (a Recipe, a dict or a YAML path). The tokenizer is not in the file
      either. Pass the one trained on the original Mash, or the loaded model
      cannot read text.
    """
    path = Path(path)
    ckpt = _torch_load(path)

    if "model_config" not in ckpt:
        # Training checkpoint: weights only.
        if "model_state_dict" not in ckpt:
            raise ValueError(f"{path} is not a Spirit or a training checkpoint")
        if recipe is None:
            raise ValueError(
                f"{path} is a training checkpoint (weights, optimizer state and "
                "loss history): it holds no recipe and no tokenizer. Pass "
                "load_spirit(path, recipe=..., tokenizer=...) with the recipe "
                "it was trained with."
            )
        if isinstance(recipe, (str, Path)):
            recipe = Recipe.from_file(recipe)
        elif isinstance(recipe, dict):
            recipe = Recipe.from_dict(recipe)
        mc = _config_from_state_dict(ckpt["model_state_dict"])
        st = recipe.student
        for key, want in (("d_model", st.d_model), ("n_layers", st.n_layers),
                          ("max_seq_len", st.max_seq_len)):
            if mc[key] != want:
                raise ValueError(
                    f"recipe says {key}={want} but the weights have {mc[key]}"
                )
        mc["n_heads"] = st.n_heads
        ckpt = {
            "name": recipe.name,
            "recipe": recipe.to_dict(),
            "model_config": mc,
            "model_state_dict": ckpt["model_state_dict"],
            "loss_curve": ckpt.get("loss_history", []),
        }
        tokenizer = _as_tokenizer(tokenizer, mc["vocab_size"])
    else:
        recipe = Recipe.from_dict(ckpt["recipe"])
        mc = ckpt["model_config"]
        tokenizer = _deserialize_tokenizer(ckpt.get("tokenizer_state", {}))

    model = AttentionOnlyTransformer(
        vocab_size=mc["vocab_size"],
        d_model=mc["d_model"],
        n_heads=mc["n_heads"],
        n_layers=mc["n_layers"],
        max_seq_len=mc["max_seq_len"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return Spirit(
        name=ckpt.get("name", path.stem),
        recipe=recipe,
        model=model,
        tokenizer=tokenizer,
        metrics=ckpt.get("metrics", {}),
        loss_curve=ckpt.get("loss_curve", []),
        n_params=ckpt.get("n_params") or model.count_parameters(),
    )


def _deserialize_tokenizer(state: dict) -> FunctionCallTokenizer:
    """Rebuild the FunctionCallTokenizer from a serialized state."""
    import tempfile
    from transformers import PreTrainedTokenizerFast

    if not state or "hf_files" not in state:
        return FunctionCallTokenizer(vocab_size=state.get("vocab_size", 4096))

    tok = FunctionCallTokenizer(vocab_size=state.get("vocab_size", 4096))
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, blob in state["hf_files"].items():
            (Path(tmpdir) / name).write_bytes(blob)
        tok._tokenizer = PreTrainedTokenizerFast.from_pretrained(tmpdir)
        tok._trained = True
    return tok
