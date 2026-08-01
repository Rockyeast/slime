"""Convert math datasets into JSONL records consumed directly by Slime.

Two output modes are supported:

* ``sft`` converts ``problem + solution`` into user/assistant messages;
* ``eval`` converts ``prompt + answer`` into standalone generation records.

The conversion only changes the schema; it never generates or fabricates answers.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def _read_records(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
                if not isinstance(value, dict):
                    raise TypeError(f"{path}:{line_number} must contain a JSON object")
                yield value
        return

    if path.suffix == ".json":
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        records = value if isinstance(value, list) else [value]
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise TypeError(f"entry {index} in {path} must be a JSON object")
            yield record
        return

    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Reading parquet input requires pyarrow") from exc
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches():
            yield from batch.to_pylist()
        return

    raise ValueError(f"Unsupported input format {path.suffix}; expected .jsonl, .json, or .parquet")


def _required_text(record: dict[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"record {index} is missing a non-empty string field {key!r}")
    return value.strip()


def _sft_records(records: Iterable[dict[str, Any]], args: argparse.Namespace) -> Iterator[dict[str, Any]]:
    for index, record in enumerate(records):
        problem = _required_text(record, args.problem_key, index)
        solution = _required_text(record, args.solution_key, index)
        metadata = {
            key: record[key]
            for key in ("answer", "subject", "level", "unique_id", "source", "id")
            if key in record
        }
        yield {
            "messages": [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": solution},
            ],
            "metadata": metadata,
        }


def _eval_records(records: Iterable[dict[str, Any]], args: argparse.Namespace) -> Iterator[dict[str, Any]]:
    suffix = " Please reason step by step and put the final answer within \\boxed{}."
    for index, record in enumerate(records):
        prompt = _required_text(record, args.problem_key, index)
        answer = record.get(args.answer_key)
        if answer is None or not str(answer).strip():
            raise ValueError(f"record {index} is missing answer field {args.answer_key!r}")
        yield {
            "prompt": prompt + suffix,
            "label": str(answer).strip(),
            "metadata": {
                key: record[key]
                for key in ("source", "id", "subject", "level", "unique_id")
                if key in record
            },
        }


def _write_jsonl(records: Iterable[dict[str, Any]], output: Path, max_samples: int | None) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            if max_samples is not None and count >= max_samples:
                break
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        output.unlink(missing_ok=True)
        raise ValueError("The input dataset is empty; no records were written")
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sft", "eval"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--problem-key", default=None)
    parser.add_argument("--solution-key", default="solution")
    parser.add_argument("--answer-key", default="answer")
    args = parser.parse_args()
    if args.problem_key is None:
        args.problem_key = "problem" if args.mode == "sft" else "prompt"
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max-samples must be greater than zero")
    return args


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input dataset does not exist: {args.input}")
    source = _read_records(args.input)
    converted = _sft_records(source, args) if args.mode == "sft" else _eval_records(source, args)
    count = _write_jsonl(converted, args.output, args.max_samples)
    print(f"Wrote {count} {args.mode.upper()} records to {args.output}")


if __name__ == "__main__":
    main()
