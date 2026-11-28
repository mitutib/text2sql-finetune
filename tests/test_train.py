import math

import pytest

from text2sql.train import batches, lr_at, mask_prompt, pad_batch


def test_only_the_answer_is_learned():
    input_ids, labels = mask_prompt(prompt_ids=[5, 6, 7], answer_ids=[8, 9])
    assert input_ids == [5, 6, 7, 8, 9]
    assert labels == [-100, -100, -100, 8, 9]


def test_shorter_examples_are_padded_and_the_padding_is_ignored():
    batch = pad_batch([([1, 2, 3], [-100, 2, 3]), ([4], [4])], pad_id=0)
    assert batch["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert batch["labels"] == [[-100, 2, 3], [4, -100, -100]]


def test_learning_rate_warms_up_then_decays_to_zero():
    peak = 2e-4
    assert lr_at(0, total=100, warmup=10, peak=peak) == pytest.approx(peak / 10)
    assert lr_at(9, total=100, warmup=10, peak=peak) == pytest.approx(peak)
    assert lr_at(55, total=100, warmup=10, peak=peak) == pytest.approx(peak * (1 + math.cos(math.pi * 46 / 90)) / 2)
    assert lr_at(99, total=100, warmup=10, peak=peak) == pytest.approx(0.0, abs=1e-9)
    rates = [lr_at(s, 100, 10, peak) for s in range(10, 100)]
    assert rates == sorted(rates, reverse=True)


def test_batches_cover_every_example_once_in_a_shuffled_order():
    result = batches(10, batch_size=4, seed=0)
    assert [len(b) for b in result] == [4, 4, 2]
    assert sorted(i for b in result for i in b) == list(range(10))
    assert result != batches(10, batch_size=4, seed=1)
    assert result == batches(10, batch_size=4, seed=0)


def test_the_loop_makes_the_loss_go_down():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from text2sql.train import train_loop

    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size=50, n_positions=16, n_embd=32, n_layer=1, n_head=2)
    model = transformers.GPT2LMHeadModel(config)
    # one sequence repeated: a model that learns anything at all will fit it
    items = [([1, 2, 3, 4, 5, 6, 7, 8], [-100, -100, -100, -100, 5, 6, 7, 8])] * 8
    log = train_loop(model, items, items, pad_id=0, epochs=30, batch_size=4, peak_lr=1e-2, warmup=2, eval_every=10)
    losses = [row["train_loss"] for row in log]
    assert losses[-1] < losses[0] / 5
    assert all("val_loss" in row for row in log if row["step"] % 10 == 0)


def test_loss_on_answer_positions_equals_the_full_loss():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from text2sql.train import answer_loss

    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size=50, n_positions=16, n_embd=32, n_layer=1, n_head=2)
    model = transformers.GPT2LMHeadModel(config).eval()
    items = [([1, 2, 3, 4, 5, 6], [-100, -100, -100, 4, 5, 6]), ([7, 8, 9], [-100, 8, 9])]
    batch = {k: torch.tensor(v) for k, v in pad_batch(items, pad_id=0).items()}
    with torch.no_grad():
        expected = model(**batch).loss
        loss, tokens = answer_loss(model, batch)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert tokens == 5
