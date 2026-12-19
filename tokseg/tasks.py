"""Task definitions, data loading and prompt construction with byte spans."""
from __future__ import annotations

import csv
import json
import os
import random
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

Example = Tuple[str, str]  # (input text, output text / verbalised label)

TODD_URL = "https://raw.githubusercontent.com/ericwtodd/function_vectors/main/dataset_files/abstractive/{}.json"


@dataclass
class TaskSpec:
    name: str
    in_prefix: str           # text before the input, e.g. "Review:" (the input is preceded by one space,
                             # which belongs to the input span so the first word's " word" token is eligible)
    out_prefix: str          # text between input and output, e.g. "\nSentiment:"
    block_sep: str = "\n\n"
    verbalizers: Optional[List[str]] = None  # classification: output strings incl. leading space
    max_words: int = 64      # inputs longer than this are skipped when sampling demos/queries

    @property
    def is_classification(self):
        return self.verbalizers is not None


TASKS = {
    "sst2": TaskSpec("sst2", "Review:", "\nSentiment:", verbalizers=[" negative", " positive"], max_words=50),
    "ag_news": TaskSpec("ag_news", "Article:", "\nTopic:", verbalizers=[" World", " Sports", " Business", " Technology"], max_words=60),
    "antonym": TaskSpec("antonym", "Q:", "\nA:"),
    "country-capital": TaskSpec("country-capital", "Q:", "\nA:"),
}


def _clean_ag(s: str) -> str:
    s = s.replace("\\", " ").replace("#36;", "$").replace("#39;", "'").replace("quot;", '"')
    return re.sub(r"\s+", " ", s).strip()


def load_task_data(name: str, data_dir: Optional[str] = None, seed: int = 0):
    """Returns (train, test) lists of (input, output) with outputs already verbalised.

    Uses Hugging Face `datasets` when available; falls back to local files in data_dir:
      sst2:    sst2_train.tsv, sst2_dev.tsv          (sentence<TAB>label)
      ag_news: ag_train.csv, ag_test.csv             (label,title,description; labels 1-4)
      antonym / country-capital: <name>.json        (Todd et al. format)
    """
    spec = TASKS[name]
    if name == "sst2":
        try:
            if data_dir and os.path.exists(os.path.join(data_dir, "sst2_dev.tsv")):
                raise ImportError
            from datasets import load_dataset
            ds = load_dataset("nyu-mll/glue", "sst2")
            tr = [(r["sentence"].strip(), spec.verbalizers[r["label"]]) for r in ds["train"]]
            te = [(r["sentence"].strip(), spec.verbalizers[r["label"]]) for r in ds["validation"]]
        except Exception:
            def rd(f):
                with open(os.path.join(data_dir, f)) as fh:
                    rows = [l.rstrip("\n").rsplit("\t", 1) for l in fh if l.strip()]
                return [(s.strip(), spec.verbalizers[int(y)]) for s, y in rows if y in ("0", "1")]
            tr, te = rd("sst2_train.tsv"), rd("sst2_dev.tsv")
        return tr, te
    if name == "ag_news":
        try:
            if data_dir and os.path.exists(os.path.join(data_dir, "ag_test.csv")):
                raise ImportError
            from datasets import load_dataset
            ds = load_dataset("fancyzhx/ag_news")
            tr = [(_clean_ag(r["text"]), spec.verbalizers[r["label"]]) for r in ds["train"]]
            te = [(_clean_ag(r["text"]), spec.verbalizers[r["label"]]) for r in ds["test"]]
        except Exception:
            def rd(f):
                with open(os.path.join(data_dir, f)) as fh:
                    return [(_clean_ag(t + ". " + d if not t.endswith((".", "?", "!")) else t + " " + d), spec.verbalizers[int(y) - 1])
                            for y, t, d in csv.reader(fh)]
            te = rd("ag_test.csv")
            trf = os.path.join(data_dir, "ag_train.csv")
            if os.path.exists(trf):
                tr = rd("ag_train.csv")
            else:  # local smoke-test fallback: split the test file
                rnd = random.Random(seed); rnd.shuffle(te); tr, te = te[: len(te) // 2], te[len(te) // 2:]
        return tr, te
    # Todd et al. abstractive tasks
    path = os.path.join(data_dir, f"{name}.json") if data_dir else None
    if path and os.path.exists(path):
        with open(path) as fh:
            rows = json.load(fh)
    else:
        import urllib.request
        with urllib.request.urlopen(TODD_URL.format(name)) as r:
            rows = json.loads(r.read().decode())
    pairs = [(r["input"].strip(), " " + r["output"].strip()) for r in rows]
    rnd = random.Random(seed)
    rnd.shuffle(pairs)
    cut = int(0.7 * len(pairs))
    return pairs[:cut], pairs[cut:]


def filter_len(data: Sequence[Example], spec: TaskSpec):
    return [d for d in data if 0 < len(d[0].split()) <= spec.max_words]


def sample_demos(train: Sequence[Example], spec: TaskSpec, k: int, seed: int, exclude: Optional[str] = None) -> List[Example]:
    rnd = random.Random(seed)
    pool = [d for d in filter_len(train, spec) if d[0] != exclude]
    if spec.is_classification:
        n_cls = len(spec.verbalizers)
        per = [k // n_cls + (1 if i < k % n_cls else 0) for i in range(n_cls)]
        demos = []
        for v, n in zip(spec.verbalizers, per):
            cand = [d for d in pool if d[1] == v]
            demos += rnd.sample(cand, n)
        rnd.shuffle(demos)
        return demos
    return rnd.sample(pool, k)


@dataclass
class Prompt:
    text: str
    demo_spans: List[Tuple[int, int]]   # byte spans of each demo *input*
    query_span: Tuple[int, int]         # byte span of the query input
    block_starts: List[int]             # byte offset where each demo block starts (for per-demo filler)


def build_prompt(spec: TaskSpec, demos: Sequence[Example], query: str) -> Prompt:
    parts, spans, starts, pos = [], [], [], 0

    def add(s):
        nonlocal pos
        parts.append(s)
        pos += len(s.encode("utf-8"))

    for x, y in demos:
        starts.append(pos)
        add(spec.in_prefix)
        a = pos
        add(" " + x)
        spans.append((a, pos))
        add(spec.out_prefix + y + spec.block_sep)
    add(spec.in_prefix)
    a = pos
    add(" " + query)
    qspan = (a, pos)
    add(spec.out_prefix)
    return Prompt("".join(parts), spans, qspan, starts)
