"""load_spirit reads both file layouts: a saved Spirit and a training checkpoint.

The training-checkpoint case is the layout of the `needle-0.1.0.pt` download
(weights, optimizer state, loss history; no recipe, no tokenizer). A tiny model
in the same layout stands in for the 249 MB file.
"""

from __future__ import annotations

import pytest
import torch

from distillarium import Recipe, Spirit, load_spirit
from distillarium.engine.core import AttentionOnlyTransformer
from distillarium.engine.inference import FunctionCallGenerator
from distillarium.engine.tokenizer import FunctionCallTokenizer
from distillarium.engine.trainer import FunctionCallTrainer

TOOLS = [
    {"name": "set_timer", "description": "Set a timer", "params": {"minutes": {"type": "integer"}}},
    {"name": "send_message", "description": "Send a text", "params": {"contact": {"type": "string"}}},
]
CORPUS = [
    "[QUERY] set a timer for five minutes [/QUERY]",
    "[CALL] [{\"name\": \"set_timer\", \"args\": {\"minutes\": 5}}] [/CALL]",
    "[QUERY] text mom hello [/QUERY]",
    "[CALL] [{\"name\": \"send_message\", \"args\": {\"contact\": \"mom\"}}] [/CALL]",
    "[TOOL] set_timer [/TOOL]", "[TOOL] send_message [/TOOL]",
]


def _recipe() -> Recipe:
    return Recipe.from_dict({
        "name": "tiny.test",
        "student": {"d_model": 16, "n_heads": 2, "n_layers": 2, "max_seq_len": 32,
                    "tokenizer": "wordpiece-200"},
    })


@pytest.fixture()
def tiny(tmp_path):
    torch.manual_seed(0)
    tok = FunctionCallTokenizer(vocab_size=200)
    tok.train(CORPUS)
    st = _recipe().student
    model = AttentionOnlyTransformer(
        vocab_size=tok.get_vocab_size(), d_model=st.d_model, n_heads=st.n_heads,
        n_layers=st.n_layers, max_seq_len=st.max_seq_len,
    )
    return model, tok, tmp_path


def _training_checkpoint(model, tok, tmp_path):
    trainer = FunctionCallTrainer(model=model, tokenizer=tok)
    trainer.loss_history = [2.0, 1.5]
    path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(path)
    return path


def test_loads_a_saved_spirit(tiny):
    model, tok, tmp_path = tiny
    spirit = Spirit(name="tiny.test", recipe=_recipe(), model=model, tokenizer=tok,
                    metrics={"tool_name_accuracy": 0.5}, loss_curve=[1.0], n_params=1)
    path = spirit.save(tmp_path / "spirit.pt")
    back = load_spirit(path)
    assert back.proof == 50
    assert back.tokenizer.encode_to_ids("set a timer") == tok.encode_to_ids("set a timer")


def test_training_checkpoint_needs_a_recipe(tiny):
    model, tok, tmp_path = tiny
    path = _training_checkpoint(model, tok, tmp_path)
    with pytest.raises(ValueError, match="training checkpoint"):
        load_spirit(path)


def test_loads_a_training_checkpoint_and_runs_inference(tiny):
    model, tok, tmp_path = tiny
    path = _training_checkpoint(model, tok, tmp_path)
    tok.get_hf_tokenizer().save_pretrained(tmp_path / "tok")

    spirit = load_spirit(path, recipe=_recipe(), tokenizer=tmp_path / "tok")

    assert spirit.name == "tiny.test"
    assert spirit.loss_curve == [2.0, 1.5]
    assert spirit.n_params == model.count_parameters()
    assert next(spirit.model.parameters()).device.type == "cpu"
    assert not spirit.model.training
    # Same weights as the file.
    for k, v in model.state_dict().items():
        assert torch.equal(spirit.model.state_dict()[k], v)
    # One inference: logits, then the generator end to end.
    ids = tok.encode("set a timer").unsqueeze(0)
    schema = tok.encode("[TOOLS] [/TOOLS]").unsqueeze(0)
    with torch.no_grad():
        assert torch.equal(spirit.model(ids, schema), model.eval()(ids, schema))
    out = FunctionCallGenerator(spirit.model, spirit.tokenizer).generate(
        "set a timer", TOOLS, max_new_tokens=4)
    assert isinstance(out, list)


def test_recipe_that_disagrees_with_the_weights_is_refused(tiny):
    model, tok, tmp_path = tiny
    path = _training_checkpoint(model, tok, tmp_path)
    bad = _recipe()
    bad.student.n_layers = 3
    with pytest.raises(ValueError, match="n_layers"):
        load_spirit(path, recipe=bad, tokenizer=tok)


def test_tokenizer_of_the_wrong_size_is_refused(tiny):
    model, tok, tmp_path = tiny
    path = _training_checkpoint(model, tok, tmp_path)
    other = FunctionCallTokenizer(vocab_size=50)
    other.train(CORPUS)
    assert other.get_vocab_size() != tok.get_vocab_size()
    with pytest.raises(ValueError, match="tokens"):
        load_spirit(path, recipe=_recipe(), tokenizer=other)


def test_missing_tokenizer_warns_and_text_fails(tiny):
    model, tok, tmp_path = tiny
    path = _training_checkpoint(model, tok, tmp_path)
    with pytest.warns(UserWarning, match="No tokenizer"):
        spirit = load_spirit(path, recipe=_recipe())
    with pytest.raises(RuntimeError, match="not trained"):
        spirit.tokenizer.encode("hi")
