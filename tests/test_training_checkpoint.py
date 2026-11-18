"""Real CPU PEFT/AdamW interruption witness in the optional train environment."""

import json

import pytest

from tool_calling_lab.io import read_jsonl, sha256
from tool_calling_lab.worker import train_model


def test_interrupted_training_matches_uninterrupted_cpu(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    examples = []
    for i in range(11):
        ids = [3, 4, 5, 6 + i, 17, 18]
        examples.append(
            dict(input_ids=ids, labels=[-100, -100, -100, *ids[3:]], input_tokens=len(ids), loss_tokens=3)
        )
    monkeypatch.setattr("tool_calling_lab.worker.prepare_bundles", lambda *args: (examples.copy(), {}))
    config = dict(
        lora_rank=2,
        lora_alpha=4,
        lora_dropout=0.15,
        lora_targets=["q_proj", "v_proj"],
        learning_rate=0.001,
        gradient_accumulation=3,
    )

    def run(name, **options):
        directory = tmp_path / name
        directory.mkdir()
        transformers.set_seed(431)
        model = transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=32,
            )
        )
        record = dict(run_dir=str(directory), kind="train", strategy="random", seed=42, **options)
        train_model(record, config, model, None)
        return directory

    continuous = run("continuous")
    with pytest.raises(SystemExit) as pause:
        run("first", checkpoint_every=1, stop_after_steps=2)
    assert pause.value.code == 75
    parent = tmp_path / "first" / "checkpoint.pt"
    resume = dict(run_id="first", path=str(parent), sha256=sha256(parent))
    restored = run("second", resume_from=resume, checkpoint_every=1)

    def log(path):
        return read_jsonl(path / "training.jsonl")

    assert log(continuous) == log(tmp_path / "first") + log(restored)
    a, b = (json.loads((directory / "metrics.json").read_text()) for directory in (continuous, restored))
    for field in (
        "examples",
        "actual_input_tokens",
        "actual_loss_tokens",
        "optimizer_steps",
        "first_loss",
        "last_loss",
        "mean_loss",
    ):
        assert a[field] == b[field]
    assert (b["examples"], b["actual_input_tokens"], b["actual_loss_tokens"], b["optimizer_steps"]) == (
        11,
        66,
        33,
        4,
    )
    expected, actual = (
        load_file(directory / "adapter/adapter_model.safetensors") for directory in (continuous, restored)
    )
    assert expected.keys() == actual.keys() and all(torch.equal(expected[key], actual[key]) for key in actual)
    assert not (restored / "checkpoint.pt").exists()
    reversed_examples = list(reversed(examples))
    monkeypatch.setattr(
        "tool_calling_lab.worker.prepare_bundles", lambda *args: (reversed_examples.copy(), {})
    )
    with pytest.raises(ValueError, match="shuffled examples"):
        run("wrong_order", resume_from=resume)
