"""CPU/static preflight for the Slime Megatron NSA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from slime.utils.misc import load_function
from slime_plugins.models.nsa_attention import NSACoreAttention


def main() -> None:
    assert NSACoreAttention.__name__ == "NSACoreAttention"
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", nargs=2, required=True)
    parser.add_argument("--custom-config-path", type=Path, required=True)
    args = parser.parse_args()
    spec = load_function(".".join(args.spec))
    assert callable(spec), f"NSA spec 不可调用：{args.spec}"
    assert args.custom_config_path.is_file(), f"找不到 NSA 配置：{args.custom_config_path}"
    print(f"NSA adapter preflight passed: spec={'.'.join(args.spec)}, config={args.custom_config_path}")


if __name__ == "__main__":
    main()
