"""CPU-side preflight check for the Slime -> SGLang -> Vortex argument path.

Run this inside the Slime runtime after installing ``vortex_torch``. It does
not load a model or allocate a GPU; it only proves that SGLang discovered the
Vortex plugin before Slime copied ``ServerArgs`` into its prefixed CLI surface.
"""

from dataclasses import fields

from sglang.srt.server_args import ServerArgs

from slime.backends.sglang_utils.arguments import sglang_parse_args


def main() -> None:
    server_arg_fields = {field.name for field in fields(ServerArgs)}
    assert "vortex" in server_arg_fields, (
        "Vortex plugin is not active: ServerArgs has no 'vortex' field. "
        "Install vortex_torch in this Python environment before importing Slime."
    )

    args = sglang_parse_args()
    vortex_json = getattr(args, "sglang_vortex", None)
    assert vortex_json is not None, (
        "Slime did not parse --sglang-vortex-config. Check plugin loading order."
    )

    print("Slime -> SGLang -> Vortex argument preflight passed")
    print(f"sglang_vortex={vortex_json}")


if __name__ == "__main__":
    main()
