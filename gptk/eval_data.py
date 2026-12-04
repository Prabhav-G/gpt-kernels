"""Evaluation datasets: pinned sources, hash checks and parsing (docs/DESIGN.md section 8).

| Task | Split | Items | License | Format |
|---|---|---|---|---|
| ARC-Easy | test | 2,376 | CC BY-SA 4.0 | multiple choice, 3-5 answers |
| PIQA | validation | 1,838 | AFL 3.0 | multiple choice, 2 answers |
| LAMBADA (OpenAI version) | test | 5,153 | MIT (this copy) | predict the last word |

Files are downloaded from pinned commits and refused if their SHA-256 differs.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from gptk.data import sha256_file
from gptk.evals import MCItem

_HF = "https://huggingface.co/datasets"
_PIQA = "https://raw.githubusercontent.com/ybisk/ybisk.github.io/16c6be5562fdf2e56a6d5ee4f39a047494eb0617/piqa/data"


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    sha256: str


SOURCES: dict[str, list[Source]] = {
    "arc_easy": [
        Source(
            "arc_easy_test.parquet",
            f"{_HF}/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/"
            "ARC-Easy/test-00000-of-00001.parquet",
            "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
        )
    ],
    "piqa": [
        Source(
            "piqa_valid.jsonl",
            f"{_PIQA}/valid.jsonl",
            "93503cc97c679e459b065c3d13e848282e44b2a25213985bed3e5d458abef72d",
        ),
        Source(
            "piqa_valid_labels.lst",
            f"{_PIQA}/valid-labels.lst",
            "b4192dc3a2a0363d9d60ccf79800cbbe2f32ebb17726efdde6970e0b8131bceb",
        ),
    ],
    "lambada": [
        Source(
            "lambada_test.jsonl",
            f"{_HF}/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/"
            "data/lambada_test.jsonl",
            "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
        )
    ],
}
EXPECTED_ITEMS = {"arc_easy": 2376, "piqa": 1838, "lambada": 5153}
TASKS = tuple(SOURCES)


def fetch(task: str, raw_dir: Path) -> list[Path]:
    """Download the task's files if missing; verify every file's SHA-256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in SOURCES[task]:
        p = raw_dir / s.filename
        if not p.exists():
            tmp = p.with_suffix(p.suffix + ".part")
            urllib.request.urlretrieve(s.url, tmp)
            tmp.rename(p)
        got = sha256_file(p)
        if got != s.sha256:
            raise RuntimeError(f"{p}: SHA-256 {got} does not match pinned {s.sha256}")
        paths.append(p)
    return paths


@dataclass
class LastWordItem:
    context: str
    target: str  # the final word, without its leading space


def load_arc_easy(raw_dir: Path) -> list[MCItem]:
    import pyarrow.parquet as pq

    (path,) = fetch("arc_easy", raw_dir)
    items = []
    for row in pq.read_table(path).to_pylist():
        labels = row["choices"]["label"]
        items.append(
            MCItem(
                f"Question: {row['question']}\nAnswer:",
                list(row["choices"]["text"]),
                labels.index(row["answerKey"]),
            )
        )
    return items


def load_piqa(raw_dir: Path) -> list[MCItem]:
    qpath, lpath = fetch("piqa", raw_dir)
    rows = [json.loads(l) for l in qpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = [int(l) for l in lpath.read_text().split()]
    if len(rows) != len(labels):
        raise RuntimeError("PIQA questions and labels differ in length")
    return [
        MCItem(f"Question: {r['goal']}\nAnswer:", [r["sol1"], r["sol2"]], y)
        for r, y in zip(rows, labels, strict=True)
    ]


def load_lambada(raw_dir: Path) -> list[LastWordItem]:
    (path,) = fetch("lambada", raw_dir)
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            text = json.loads(line)["text"]
            context, target = text.rsplit(" ", 1)
            items.append(LastWordItem(context, target))
    return items


LOADERS = {"arc_easy": load_arc_easy, "piqa": load_piqa, "lambada": load_lambada}


def load(task: str, raw_dir: Path):
    items = LOADERS[task](raw_dir)
    if len(items) != EXPECTED_ITEMS[task]:
        raise RuntimeError(f"{task}: {len(items)} items, expected {EXPECTED_ITEMS[task]}")
    return items
