"""Normalize chosen/rejected preference data into the Slime DPO schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator


def _read(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = value if isinstance(value, list) else value.get("data")
        if not isinstance(rows, list):
            raise TypeError("JSON preference input must be a list or contain a data list")
        yield from rows
        return
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        yield from pq.read_table(path).to_pylist()
        return
    raise ValueError(f"Unsupported preference input: {path}")


def normalize_record(record: dict[str, Any], index: int) -> dict[str, Any]:
    chosen = record.get("chosen")
    rejected = record.get("rejected")
    if not isinstance(chosen, list) or not isinstance(rejected, list):
        raise TypeError(f"record {index}: chosen/rejected must be message lists")
    if len(chosen) < 2 or len(rejected) < 2:
        raise ValueError(f"record {index}: preference branches must contain prompt and response")
    if chosen[:-1] != rejected[:-1]:
        raise ValueError(f"record {index}: chosen/rejected prompts differ")
    if chosen[-1].get("role") != "assistant" or rejected[-1].get("role") != "assistant":
        raise ValueError(f"record {index}: both terminal messages must be assistant responses")
    if not chosen[-1].get("content") or not rejected[-1].get("content"):
        raise ValueError(f"record {index}: empty chosen/rejected response")

    metadata = {"chosen": chosen[-1], "rejected": rejected[-1]}
    for key in ("prompt_id", "score_chosen", "score_rejected"):
        if key in record:
            metadata[key] = record[key]
    return {"messages": chosen[:-1], "metadata": metadata}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(_read(args.input)):
            handle.write(json.dumps(normalize_record(record, index), ensure_ascii=False) + "\n")
            count += 1
            if args.max_samples is not None and count >= args.max_samples:
                break
    if count == 0:
        raise ValueError("No preference records were written")
    print(f"wrote {count} preference pairs to {args.output}")


if __name__ == "__main__":
    main()
