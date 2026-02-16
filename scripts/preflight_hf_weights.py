#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Mapping, Set, Tuple


DEFAULT_MODEL_ID = "microsoft/TRELLIS.2-4B"
DEFAULT_TIMEOUT = 30
PIPELINE_FILES = ("pipeline.json", "texturing_pipeline.json")


def _get_json(url: str, timeout: int) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "trellis2-preflight/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _collect_siblings(model_id: str, timeout: int) -> Set[str]:
    api_url = f"https://huggingface.co/api/models/{model_id}"
    payload = _get_json(api_url, timeout=timeout)
    siblings = payload.get("siblings", [])
    if not isinstance(siblings, list):
        raise ValueError(f"Unexpected siblings payload type: {type(siblings)!r}")

    filenames = set()
    for item in siblings:
        if not isinstance(item, Mapping):
            continue
        filename = item.get("rfilename")
        if isinstance(filename, str) and filename:
            filenames.add(filename)
    return filenames


def _fetch_pipeline_manifests(model_id: str, timeout: int) -> Dict[str, Dict[str, Any]]:
    base_url = f"https://huggingface.co/{model_id}/raw/main"
    manifests: Dict[str, Dict[str, Any]] = {}
    for name in PIPELINE_FILES:
        manifests[name] = _get_json(f"{base_url}/{name}", timeout=timeout)
    return manifests


def _split_model_ref(default_model_id: str, model_ref: str) -> Tuple[str, str]:
    """
    Split a model reference into (repo_id, base_path_without_extension).
    """
    model_ref = model_ref.strip().strip("/")
    if not model_ref:
        raise ValueError("Model reference cannot be empty.")

    parts = model_ref.split("/")
    if len(parts) >= 3 and all(parts[:2]):
        repo_id = "/".join(parts[:2])
        base = "/".join(parts[2:])
        return repo_id, base

    return default_model_id, model_ref


def _required_from_manifest(
    model_id: str,
    manifest_name: str,
    manifest: Mapping[str, Any],
) -> Dict[str, Set[str]]:
    args = manifest.get("args", {})
    if not isinstance(args, Mapping):
        raise ValueError(f"Invalid manifest '{manifest_name}': 'args' must be an object.")

    models = args.get("models")
    if not isinstance(models, Mapping) or not models:
        raise ValueError(f"Invalid manifest '{manifest_name}': expected non-empty 'args.models'.")

    required: Dict[str, Set[str]] = {model_id: {manifest_name}}
    for key, ref in models.items():
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(
                f"Invalid model ref at '{manifest_name}:args.models.{key}': {ref!r}"
            )
        repo_id, base = _split_model_ref(default_model_id=model_id, model_ref=ref)
        required.setdefault(repo_id, set()).add(f"{base}.json")
        required.setdefault(repo_id, set()).add(f"{base}.safetensors")
    return required


def _required_files(model_id: str, manifests: Mapping[str, Mapping[str, Any]]) -> Dict[str, Set[str]]:
    required: Dict[str, Set[str]] = {}
    for name, manifest in manifests.items():
        manifest_required = _required_from_manifest(
            model_id=model_id,
            manifest_name=name,
            manifest=manifest,
        )
        for repo_id, files in manifest_required.items():
            required.setdefault(repo_id, set()).update(files)
    return required


def _print_lines(header: str, values: Iterable[str]) -> None:
    print(header)
    for value in values:
        print(f"  - {value}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight TRELLIS Hugging Face assets by comparing required model files from "
            "pipeline manifests against model API siblings."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model id.")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="HTTP timeout in seconds.")
    args = parser.parse_args()

    try:
        manifests = _fetch_pipeline_manifests(model_id=args.model, timeout=args.timeout)
        required = _required_files(model_id=args.model, manifests=manifests)
    except urllib.error.URLError as exc:
        print(f"[error] network request failed: {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[error] failed to parse model metadata: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - keep CLI failures explicit
        print(f"[error] unexpected failure: {exc}", file=sys.stderr)
        return 2

    print(f"[info] root_model={args.model}")
    any_missing = False
    total_required = 0

    for repo_id in sorted(required.keys()):
        siblings = _collect_siblings(model_id=repo_id, timeout=args.timeout)
        repo_required_sorted = sorted(required[repo_id])
        total_required += len(repo_required_sorted)
        missing = sorted(required[repo_id] - siblings)
        print(
            f"[info] repo={repo_id} siblings={len(siblings)} required={len(repo_required_sorted)}"
        )
        if missing:
            any_missing = True
            _print_lines(f"[error] missing required files in {repo_id}:", missing)
        else:
            _print_lines(f"[ok] required files present in {repo_id}:", repo_required_sorted)

    if any_missing:
        return 1

    print(f"[ok] preflight passed with {total_required} required files across {len(required)} repos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
