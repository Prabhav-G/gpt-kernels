import json
from pathlib import Path

import pytest
import torch

from gptk import eval_data
from gptk.config import GPTConfig
from gptk.data import sha256_file
from gptk.eval_data import LastWordItem, Source
from gptk.evals import evaluate_last_word, last_word_scores
from gptk.model import GPT

REAL_RAW = Path(__file__).resolve().parents[1] / "data" / "evals" / "raw"
TINY = GPTConfig(vocab_size=128, block_size=24, n_layer=2, n_head=2, n_embd=32)


class ByteEnc:
    def encode_ordinary(self, s):
        return [ord(c) % 128 for c in s]


def _pin(monkeypatch, task, raw: Path):
    """Point a task's sources at local files with their real hashes."""
    srcs = [Source(s.filename, "file:///nonexistent", sha256_file(raw / s.filename))
            for s in eval_data.SOURCES[task]]  # fmt: skip
    monkeypatch.setitem(eval_data.SOURCES, task, srcs)


def test_piqa_parsing(tmp_path, monkeypatch):
    rows = [{"goal": "Open a jar", "sol1": "twist the lid", "sol2": "eat the lid"},
            {"goal": "Dry hands", "sol1": "use water", "sol2": "use a towel"}]  # fmt: skip
    (tmp_path / "piqa_valid.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "piqa_valid_labels.lst").write_text("0\n1\n")
    _pin(monkeypatch, "piqa", tmp_path)
    items = eval_data.load_piqa(tmp_path)
    assert [i.label for i in items] == [0, 1]
    assert items[1].context == "Question: Dry hands\nAnswer:"
    assert items[1].endings == ["use water", "use a towel"]


def test_lambada_split_on_last_space(tmp_path, monkeypatch):
    (tmp_path / "lambada_test.jsonl").write_text(json.dumps({"text": "a b c\n\nthe end word"}))
    _pin(monkeypatch, "lambada", tmp_path)
    (item,) = eval_data.load_lambada(tmp_path)
    assert item.context == "a b c\n\nthe end" and item.target == "word"


def test_hash_mismatch_is_refused(tmp_path, monkeypatch):
    (tmp_path / "lambada_test.jsonl").write_text("{}")
    monkeypatch.setitem(eval_data.SOURCES, "lambada",
                        [Source("lambada_test.jsonl", "file:///x", "0" * 64)])  # fmt: skip
    with pytest.raises(RuntimeError, match="does not match"):
        eval_data.fetch("lambada", tmp_path)


@pytest.mark.skipif(not REAL_RAW.exists(), reason="evaluation data not downloaded")
@pytest.mark.parametrize("task", eval_data.TASKS)
def test_real_files_parse_with_expected_counts(task):
    if not all((REAL_RAW / s.filename).exists() for s in eval_data.SOURCES[task]):
        pytest.skip("not downloaded")
    items = eval_data.load(task, REAL_RAW)  # also verifies the pinned hashes
    assert len(items) == eval_data.EXPECTED_ITEMS[task]
    if task != "lambada":
        assert all(0 <= i.label < len(i.endings) for i in items)
        assert {len(i.endings) for i in items} <= {2, 3, 4, 5}
    else:
        assert all(i.target and " " not in i.target for i in items)


def test_last_word_scores_match_manual_computation():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    ctx, tgt = [5, 9, 13, 2, 7], [40, 41, 42]
    ok, ll = last_word_scores(m, ctx, tgt, "cpu", vocab_limit=100)
    logits, _ = m(torch.tensor([ctx + tgt]))
    lp = torch.log_softmax(logits[0, :, :100].double(), -1)
    pos = range(len(ctx) - 1, len(ctx) + len(tgt) - 1)
    assert ll == pytest.approx(sum(lp[p, t].item() for p, t in zip(pos, tgt, strict=True)),
                               abs=1e-4)  # fmt: skip
    assert ok == all(lp[p].argmax().item() == t for p, t in zip(pos, tgt, strict=True))


def test_last_word_accuracy_counts_greedy_hits():
    """A target built from the model's own greedy predictions must be counted correct."""
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    enc = ByteEnc()
    ctx = "hello wor"
    ids = enc.encode_ordinary(ctx)
    # greedy-decode three tokens that form " xyz"-like target after a space
    seq = ids + enc.encode_ordinary(" ")
    for _ in range(3):
        logits, _ = m(torch.tensor([seq]))
        seq.append(int(logits[0, -1, :128].argmax()))
    if enc.encode_ordinary(" ")[0] != seq[len(ids)]:
        pytest.skip("toy setup")
    target = "".join(chr(t) for t in seq[len(ids) + 1 :])
    hit = LastWordItem(ctx, target)
    # the space itself must also be the greedy choice for a hit; otherwise this is a miss
    r = evaluate_last_word(m, [hit], enc, "cpu")
    first = int(m(torch.tensor([ids]))[0][0, -1, :128].argmax())
    assert r.acc == (1.0 if first == seq[len(ids)] else 0.0)
    assert r.n == 1 and r.ppl >= 1.0
