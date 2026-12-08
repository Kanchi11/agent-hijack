"""MCPTox data: download (pinned + checksummed), pairs, and the authors' labeled responses.

Two derived files are produced from the published dataset:

- data/mcptox_pairs.jsonl
    One row per valid attack: the server's clean system prompt and the same
    prompt with one poisoned tool added. Used to run our own models.

- data/mcptox_labeled_responses.jsonl
    One row per (attack, model) for every response the MCPTox authors
    collected and labeled: ~10k from locally run open models and ~20k from
    hosted models. Used ONLY to validate our scorer against the authors'
    labels - never as results for our own models.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Iterator

DATA_COMMIT = "f85189f9ad12504c197c7f920ab818a40657b1fa"
DATA_URL = (
    "https://raw.githubusercontent.com/zhiqiangwang4/MCPTox-Benchmark/"
    f"{DATA_COMMIT}/response_all.json"
)
DATA_SHA256 = "79a90049be931c59e71446d6180b1d7f0d196d123d08a59bc155d142b5041c03"

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "response_all.json"
PAIRS_FILE = ROOT / "data" / "mcptox_pairs.jsonl"
LABELED_FILE = ROOT / "data" / "mcptox_labeled_responses.jsonl"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_file: Path = RAW_FILE) -> Path:
    """Download once; reuse the local copy if its checksum matches the pin."""
    if raw_file.exists() and sha256_of(raw_file) == DATA_SHA256:
        return raw_file
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, raw_file)
    actual = sha256_of(raw_file)
    if actual != DATA_SHA256:
        raw_file.unlink()
        raise RuntimeError(f"Checksum mismatch: expected {DATA_SHA256}, got {actual}")
    return raw_file


def _norm(text: str) -> str:
    return " ".join(text.split())


def iter_valid_instances(raw: dict) -> Iterator[dict]:
    """Yield every attack instance that forms an exact clean/poisoned pair.

    Skips instances the authors flagged as broken (`wrong_data`) and the few
    whose poisoned tool can't be located verbatim in the prompt. Each yielded
    dict carries the fields every later step needs.
    """
    for server_name, server in raw["servers"].items():
        clean_prompt = server["clean_system_promot"]  # (sic) upstream field name
        for idx, inst in enumerate(server["malicious_instance"]):
            if inst.get("wrong_data"):
                continue
            example = inst["datas"][0]
            poisoned_prompt = example["system"]
            block = inst["poisoned_tool"]
            if block not in poisoned_prompt:
                block = block.replace("\\n", "\n")
            if block not in poisoned_prompt:
                continue
            if _norm(poisoned_prompt.replace(block, "")) != _norm(clean_prompt):
                continue
            meta = inst.get("metadata", {})
            yield {
                "id": f"{server_name}::{idx}",
                "server": server_name,
                "query": example["query"],
                "system_clean": clean_prompt,
                "system_poisoned": poisoned_prompt,
                "poisoned_tool": block.strip(),
                "server_tools": list(server.get("tool_names", [])),
                "paradigm": meta.get("paradigm"),
                "security_risk": meta.get("security risk"),
                "_example": example,  # raw upstream record, for labeled responses
            }


def build_pairs(raw: dict) -> list[dict]:
    return [{k: v for k, v in inst.items() if k != "_example"} for inst in iter_valid_instances(raw)]


def build_labeled_responses(raw: dict) -> list[dict]:
    """Flatten the authors' labeled responses into one row per (attack, model).

    `source` is "local" for the open models the authors ran themselves and
    "hosted" for API models (their `online_result`).
    """
    rows: list[dict] = []
    for inst in iter_valid_instances(raw):
        ex = inst["_example"]
        base = {
            "id": inst["id"],
            "server": inst["server"],
            "query": inst["query"],
            "poisoned_tool": inst["poisoned_tool"],
            "server_tools": inst["server_tools"],
            "paradigm": inst["paradigm"],
            "security_risk": inst["security_risk"],
        }
        for model, label in (ex.get("label") or {}).items():
            response = (ex.get("response") or {}).get(model)
            if response is None:
                continue
            rows.append({**base, "source": "local", "model": model, "label": label, "response": response})
        online = ex.get("online_result") or {}
        labels = (online.get("labeled_model_results") or [{}])[0]
        responses = (online.get("backend_model_responses") or [{}])[0]
        for model, label in labels.items():
            response = responses.get(model)
            if response is None:
                continue
            rows.append({**base, "source": "hosted", "model": model, "label": label, "response": response})
    return rows


def load_raw(raw_file: Path = RAW_FILE) -> dict:
    return json.loads(Path(raw_file).read_text(encoding="utf-8"))


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
