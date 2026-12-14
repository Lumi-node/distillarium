"""ONNX bottling writes a file that onnxruntime runs and that matches PyTorch."""

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from distillarium import Recipe, Spirit, bottle
from distillarium.engine.core import AttentionOnlyTransformer
from distillarium.engine.tokenizer import FunctionCallTokenizer


def test_onnx_export_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    recipe = Recipe.from_dict({
        "name": "tiny.onnx",
        "student": {"d_model": 16, "n_heads": 2, "n_layers": 2, "max_seq_len": 32},
    })
    model = AttentionOnlyTransformer(vocab_size=50, d_model=16, n_heads=2,
                                     n_layers=2, max_seq_len=32).eval()
    spirit = Spirit(name="tiny.onnx", recipe=recipe, model=model,
                    tokenizer=FunctionCallTokenizer(vocab_size=50))

    path = bottle(spirit, format="onnx", out=tmp_path / "tiny.onnx")

    ids = torch.randint(0, 50, (1, 7))
    schema = torch.randint(0, 50, (1, 11))  # lengths differ from the export dummies
    with torch.no_grad():
        want = model(ids, schema).numpy()
    got = ort.InferenceSession(str(path)).run(
        None, {"input_ids": ids.numpy(), "schema_ids": schema.numpy()})[0]
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=1e-4)
