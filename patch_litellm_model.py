#!/usr/bin/env python3
"""Insert a sensevoice-asr entry into a LiteLLM config.yaml `model_list`.

Idempotent: refuses to run if the model is already registered, and refuses if
`model_list:` is in an unexpected shape, so it never rewrites your config blind.

    python3 patch_litellm_model.py --config /path/to/config.yaml --api-key sk-xxx
    python3 patch_litellm_model.py --config ... --api-key ... --api-base http://sensevoice:8000/v1
"""

import argparse
import shutil
import sys
import time

TEMPLATE = """model_list:
- model_name: {name}
  litellm_params:
    model: openai/whisper-1
    api_base: {api_base}
    api_key: {api_key}
    timeout: {timeout}"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--api-key", required=True, help="SENSEVOICE_API_KEY")
    ap.add_argument("--api-base", default="http://sensevoice:8000/v1")
    ap.add_argument("--name", default="sensevoice-asr")
    ap.add_argument("--timeout", default="120")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        s = f.read()

    if f"- model_name: {args.name}" in s:
        print(f"already registered: {args.name} — nothing to do")
        return 0

    if "model_list: []" not in s:
        print("refusing to edit: expected an empty `model_list: []` to replace.")
        print("merge examples/litellm.yaml into your existing model_list by hand.")
        return 1

    backup = f"{args.config}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(args.config, backup)

    entry = TEMPLATE.format(
        name=args.name, api_base=args.api_base, api_key=args.api_key, timeout=args.timeout
    )
    s = s.replace("model_list: []", entry, 1)
    with open(args.config, "w", encoding="utf-8") as f:
        f.write(s)

    print(f"patched {args.config} (backup: {backup})")
    print("restart the gateway to apply, e.g. docker restart litellm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
