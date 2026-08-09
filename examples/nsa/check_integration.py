"""CPU/static preflight for the Slime Megatron NSA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from slime.utils.misc import load_function
from slime_plugins.models.nsa_attention import NSACoreAttention


def main() -> None:
    assert NSACoreAttention.__name__ == "NSACoreAttention"
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", nargs=2, required=True)
    parser.add_argument("--custom-config-path", type=Path, required=True)
    args = parser.parse_args()
    spec = load_function(".".join(args.spec))
    assert callable(spec), f"NSA spec is not callable: {args.spec}"
    assert args.custom_config_path.is_file(), f"NSA config does not exist: {args.custom_config_path}"
    config = yaml.safe_load(args.custom_config_path.read_text(encoding="utf-8"))
    kernel_path = config.get("nsa_kernel_path")
    assert kernel_path, "NSA config must define nsa_kernel_path"
    kernel = load_function(kernel_path)
    assert callable(kernel), f"NSA kernel is not callable: {kernel_path}"
    print(
        "NSA adapter preflight passed: "
        f"spec={'.'.join(args.spec)}, kernel={kernel_path}, config={args.custom_config_path}"
    )


if __name__ == "__main__":
    main()
