#!/usr/bin/env python3
"""Read-only GPU/vLLM/llama.cpp compatibility preflight for the local roster.

This checks GPU/runtime availability and Hugging Face repository metadata. It
does not download model weights, start a model server, or send benchmark prompts.
Passing the preflight is a candidate signal; a pinned one-question server smoke
is still required before adding a model to the evaluation launcher.
"""
from __future__ import annotations

import argparse
import fnmatch
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROSTER = ROOT / "scripts" / "cluster" / "model_roster.json"
LOCAL_RUNTIMES = {"vllm", "llama.cpp"}
MODEL_BACKENDS = {"local", "openrouter"}


def validate_roster(roster: Any) -> list[dict[str, Any]]:
    if not isinstance(roster, dict):
        raise ValueError("roster root must be a JSON object")
    models = roster.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("roster.models must be a non-empty array")
    declared_size = roster.get("roster_size")
    if declared_size is not None and declared_size != len(models):
        raise ValueError(f"roster_size is {declared_size}, but models contains {len(models)} rows")

    seen: set[str] = set()
    seen_checkpoints: set[str] = set()
    for index, model in enumerate(models):
        location = f"roster.models[{index}]"
        if not isinstance(model, dict):
            raise ValueError(f"{location} must be an object")
        for field in ("key", "name", "backend"):
            if not isinstance(model.get(field), str) or not model[field].strip():
                raise ValueError(f"{location}.{field} must be a non-empty string")
        key = model["key"]
        if key in seen:
            raise ValueError(f"duplicate model key: {key}")
        seen.add(key)
        if model["backend"] not in MODEL_BACKENDS:
            raise ValueError(f"{location}.backend must be one of {sorted(MODEL_BACKENDS)}")
        if model["backend"] == "local":
            for field in ("repo_id", "runtime", "format"):
                if not isinstance(model.get(field), str) or not model[field].strip():
                    raise ValueError(f"{location}.{field} must be a non-empty string")
            if model["runtime"] not in LOCAL_RUNTIMES:
                raise ValueError(f"{location}.runtime must be one of {sorted(LOCAL_RUNTIMES)}")
            if model["format"] not in {"safetensors", "gguf"}:
                raise ValueError(f"{location}.format must be safetensors or gguf")
            if (model["format"] == "gguf") != (model["runtime"] == "llama.cpp"):
                raise ValueError(f"{location}: this preflight pairs GGUF with llama.cpp and safetensors with vLLM")
            if "/" not in model["repo_id"]:
                raise ValueError(f"{location}.repo_id must use namespace/model format")
            checkpoint_id = model["repo_id"].strip().lower()
            if not isinstance(model.get("serving_profile", {}), dict):
                raise ValueError(f"{location}.serving_profile must be an object")
            if not isinstance(model.get("required_packages", {}), dict):
                raise ValueError(f"{location}.required_packages must be an object")
            for package_name, minimum in model.get("required_packages", {}).items():
                if not isinstance(package_name, str) or not package_name.strip():
                    raise ValueError(f"{location}.required_packages keys must be non-empty strings")
                if not isinstance(minimum, str) or not re.fullmatch(r"\s*>=\s*\d+(?:\.\d+)*\s*", minimum):
                    raise ValueError(f"{location}.required_packages[{package_name!r}] must be a numeric version constraint")
            parser_name = model.get("reasoning_parser")
            if parser_name is not None and (not isinstance(parser_name, str) or not parser_name.strip()):
                raise ValueError(f"{location}.reasoning_parser must be a non-empty string when supplied")
            pattern = model.get("weight_pattern")
            if pattern is not None and (not isinstance(pattern, str) or not pattern.strip()):
                raise ValueError(f"{location}.weight_pattern must be a non-empty string when supplied")
        else:
            if not isinstance(model.get("openrouter_id"), str) or not model["openrouter_id"].strip():
                raise ValueError(f"{location}.openrouter_id must be a non-empty string")
            if "/" not in model["openrouter_id"]:
                raise ValueError(f"{location}.openrouter_id must use provider/model format")
            checkpoint_id = model["openrouter_id"].strip().lower()
        if checkpoint_id in seen_checkpoints:
            raise ValueError(f"duplicate checkpoint ID across roster rows: {checkpoint_id}")
        seen_checkpoints.add(checkpoint_id)
    return models


def get_hardware() -> dict[str, Any]:
    result: dict[str, Any] = {"gpu_available": False, "gpu_name": None,
                              "total_vram_bytes": None, "free_vram_bytes": None}
    try:
        import torch

        result["torch_version"] = torch.__version__
        result["visible_gpu_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            result["gpu_available"] = True
            result["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            result["total_vram_bytes"] = int(props.total_memory)
            free, total = torch.cuda.mem_get_info(0)
            result["free_vram_bytes"] = int(free)
            result["total_vram_bytes"] = int(total)
    except Exception as exc:  # optional dependency / driver mismatch
        result["torch_error"] = f"{type(exc).__name__}: {exc}"

    if not result["gpu_available"] and shutil.which("nvidia-smi"):
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=10,
            ).strip().splitlines()
            if output:
                result["visible_gpu_count"] = len(output)
                fields = [part.strip() for part in output[0].split(",")]
                if len(fields) >= 3:
                    result.update({
                        "gpu_name": fields[0],
                        "total_vram_bytes": int(fields[1]) * 1024 * 1024,
                        "free_vram_bytes": int(fields[2]) * 1024 * 1024,
                        "gpu_available": True,
                        "hardware_source": "nvidia-smi",
                    })
        except Exception as exc:
            result["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"
    if not result.get("hardware_source"):
        result["hardware_source"] = "torch.cuda" if result["gpu_available"] else "unavailable"
    return result


def get_runtime(runtime: str) -> dict[str, Any]:
    if runtime == "vllm":
        data: dict[str, Any] = {"installed": False, "version": None,
                                "supported_architectures": None,
                                "supported_reasoning_parsers": None, "error": None}
        try:
            import vllm
            data["installed"] = True
            data["version"] = getattr(vllm, "__version__", "unknown")
            from vllm.model_executor.models import ModelRegistry

            archs = ModelRegistry.get_supported_archs()
            data["supported_architectures"] = sorted(str(arch) for arch in archs)
            try:
                from vllm.reasoning import ReasoningParserManager

                parser_names = ReasoningParserManager.list_registered()
                data["supported_reasoning_parsers"] = sorted(str(name) for name in parser_names)
            except Exception:
                # Older/newer vLLM versions may not expose registry listing.
                # Candidate checks then use get_reasoning_parser individually.
                data["supported_reasoning_parsers"] = "lookup_on_demand"
        except Exception as exc:
            data["error"] = f"{type(exc).__name__}: {exc}"
        return data

    binary = "llama-server" if runtime == "llama.cpp" else runtime
    path = shutil.which(binary)
    version = None
    if path:
        try:
            output = subprocess.check_output([path, "--version"], text=True,
                                             stderr=subprocess.STDOUT, timeout=10)
            version = output.strip().splitlines()[0] if output.strip() else "unknown"
        except Exception as exc:
            version = f"version check failed: {type(exc).__name__}: {exc}"
    return {"installed": path is not None, "binary": path, "version": version,
            "supported_architectures": None, "error": None}


def file_size(sibling: Any) -> int | None:
    size = getattr(sibling, "size", None)
    if size is not None:
        return int(size)
    lfs = getattr(sibling, "lfs", None)
    if isinstance(lfs, dict) and lfs.get("size") is not None:
        return int(lfs["size"])
    if lfs is not None and getattr(lfs, "size", None) is not None:
        return int(lfs.size)
    return None


def check_required_packages(requirements: dict[str, str] | None) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for distribution, minimum in (requirements or {}).items():
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            checks[distribution] = {"installed": False, "required": minimum}
            continue
        try:
            from packaging.version import Version

            expected_version = minimum.removeprefix(">=").strip()
            ok = Version(installed) >= Version(expected_version)
        except Exception:
            # A conservative numeric fallback keeps the metadata check usable
            # if packaging is unavailable; prereleases are not accepted here.
            expected = tuple(int(part) for part in re.findall(r"\d+", minimum))
            actual = tuple(int(part) for part in re.findall(r"\d+", installed))
            is_prerelease = bool(re.search(r"(?:a|b|rc|dev)\d*", installed, re.I))
            ok = bool(expected) and actual >= expected and not is_prerelease
        checks[distribution] = {"installed": True, "version": installed,
                                "required": minimum, "satisfies": ok}
    return checks


def inspect_model(model: dict[str, Any], hardware: dict[str, Any],
                  runtimes: dict[str, dict[str, Any]], hf_api: Any) -> dict[str, Any]:
    runtime_name = model.get("runtime", "vllm")
    runtime = runtimes[runtime_name]
    parser_name = model.get("reasoning_parser")
    row: dict[str, Any] = {
        "key": model["key"], "name": model["name"], "repo_id": model["repo_id"],
        "runtime": runtime_name, "precision": model.get("precision"),
        "repo_access": "unknown", "architecture": None, "revision": None,
        "matching_weight_bytes": None, "runtime_architecture_supported": "not_checked",
        "reasoning_parser": parser_name,
        "serving_profile": model.get("serving_profile", {}),
        "reasoning_parser_supported": "not_required" if not parser_name else "not_checked",
        "required_package_checks": {},
        "hardware_fit_estimate": "unknown", "preflight": "incomplete", "notes": [],
    }
    row["required_package_checks"] = check_required_packages(model.get("required_packages"))
    try:
        info = hf_api.model_info(model["repo_id"], files_metadata=True, timeout=45)
        row["repo_access"] = "accessible"
        row["revision"] = getattr(info, "sha", None)
        config = getattr(info, "config", None) or {}
        if not isinstance(config, dict):
            config = {}
        architectures = config.get("architectures") or []
        row["architecture"] = architectures[0] if architectures else None
        row["hub_gated"] = getattr(info, "gated", None)
        row["license_tags"] = [tag for tag in (getattr(info, "tags", None) or [])
                                if str(tag).startswith("license:")]

        endings = {"safetensors": ".safetensors", "gguf": ".gguf"}
        suffix = endings.get(model.get("format"))
        weight_pattern = model.get("weight_pattern")
        candidates = []
        for sibling in getattr(info, "siblings", []) or []:
            filename = getattr(sibling, "rfilename", None) or getattr(sibling, "file_name", None)
            if not filename or (suffix and not filename.endswith(suffix)):
                continue
            if weight_pattern and not fnmatch.fnmatch(filename, weight_pattern):
                continue
            size = file_size(sibling)
            if size is not None:
                candidates.append((filename, size))
        if candidates:
            row["weight_files"] = [name for name, _ in candidates]
            row["matching_weight_bytes"] = sum(size for _, size in candidates)
        else:
            row["notes"].append("No matching weight-file sizes were returned by the Hub API.")

        if runtime_name == "vllm":
            supported = runtime.get("supported_architectures")
            if not runtime.get("installed"):
                row["runtime_architecture_supported"] = "vllm_unavailable"
            elif not row["architecture"]:
                row["runtime_architecture_supported"] = "unknown_architecture"
            elif supported is None:
                row["runtime_architecture_supported"] = "runtime_registry_unavailable"
            else:
                row["runtime_architecture_supported"] = row["architecture"] in supported
            if parser_name and runtime.get("installed"):
                parser_names = runtime.get("supported_reasoning_parsers")
                if isinstance(parser_names, list):
                    row["reasoning_parser_supported"] = parser_name in parser_names
                else:
                    try:
                        from vllm.reasoning import ReasoningParserManager

                        ReasoningParserManager.get_reasoning_parser(parser_name)
                        row["reasoning_parser_supported"] = True
                    except Exception:
                        row["reasoning_parser_supported"] = "unknown"
        elif not runtime.get("installed"):
            row["runtime_architecture_supported"] = f"{runtime_name}_unavailable"
            row["reasoning_parser_supported"] = "not_applicable"
        else:
            row["runtime_architecture_supported"] = (
                "not_applicable_GGUF" if model.get("format") == "gguf"
                else "runtime_present_architecture_not_probed"
            )
            row["reasoning_parser_supported"] = "not_applicable"

    except Exception as exc:
        message = str(exc)
        message = re.sub(r"hf_[A-Za-z0-9_-]{12,}", "[REDACTED_TOKEN]", message)
        message = re.sub(r"(?i)(authorization:\s*bearer\s+)\S+", r"\1[REDACTED]", message)
        message = re.sub(r"https?://\S+", "[URL]", message)
        row["repo_access"] = "failed"
        row["error"] = f"{type(exc).__name__}: {message[:300]}"

    total_vram = hardware.get("total_vram_bytes")
    weight_bytes = row.get("matching_weight_bytes")
    free_vram = hardware.get("free_vram_bytes")
    if total_vram and weight_bytes:
        weight_fraction = weight_bytes / total_vram
        row["weight_fraction_of_total_vram"] = round(weight_fraction, 3)
        likely_budget = min(int(total_vram * 0.70), free_vram) if free_vram is not None else int(total_vram * 0.70)
        tight_budget = min(int(total_vram * 0.85), free_vram) if free_vram is not None else int(total_vram * 0.85)
        row["estimated_weight_budget_bytes"] = likely_budget
        if weight_bytes <= likely_budget:
            row["hardware_fit_estimate"] = "likely_fit_reserve_30pct_for_runtime_and_KV"
        elif weight_bytes <= tight_budget:
            row["hardware_fit_estimate"] = "tight_reserve_under_15pct"
        else:
            row["hardware_fit_estimate"] = "unlikely_at_current_GPU_UTILIZATION"
    elif not hardware.get("gpu_available"):
        row["hardware_fit_estimate"] = "not_checked_no_GPU"

    arch_ok = row["runtime_architecture_supported"] is True or row["runtime_architecture_supported"] == "not_applicable_GGUF"
    parser_ok = row["reasoning_parser_supported"] is True or row["reasoning_parser_supported"] == "not_required"
    package_checks = row["required_package_checks"]
    packages_ok = all(check.get("satisfies", False) for check in package_checks.values())
    runtime_ok = runtime.get("installed", False)
    access_ok = row["repo_access"] == "accessible"
    weight_ok = row.get("matching_weight_bytes") is not None
    fit = row["hardware_fit_estimate"].startswith("likely_fit")
    if access_ok and runtime_ok and weight_ok and fit and arch_ok and parser_ok and packages_ok:
        row["preflight"] = "ready_for_pinned_server_smoke"
    elif row["repo_access"] == "failed":
        row["preflight"] = "blocked_repo_access_or_network"
    elif row["runtime_architecture_supported"] is False:
        row["preflight"] = "runtime_architecture_not_supported"
    elif row["reasoning_parser_supported"] is False:
        row["preflight"] = "reasoning_parser_not_supported"
    elif not packages_ok:
        row["preflight"] = "required_runtime_package_missing_or_too_old"
    elif not runtime_ok:
        row["preflight"] = f"runtime_not_installed:{runtime_name}"
    elif row["hardware_fit_estimate"] == "unlikely_at_current_GPU_UTILIZATION":
        row["preflight"] = "weight_checkpoint_exceeds_estimated_budget"
    elif row["hardware_fit_estimate"] == "tight_reserve_under_15pct":
        row["preflight"] = "tight_requires_quantization_or_lower_context"
    else:
        row["preflight"] = "needs_manual_review"
    return row


def gib(value: int | None) -> str:
    return "unknown" if value is None else f"{value / (1024 ** 3):.1f} GiB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "local-model-preflight.json")
    parser.add_argument("--include-cloud", action="store_true",
                        help="include OpenRouter roster rows in the report without probing them")
    args = parser.parse_args()

    try:
        roster = json.loads(args.roster.read_text(encoding="utf-8"))
        models = validate_roster(roster)
    except Exception as exc:
        parser.error(f"cannot read roster {args.roster}: {exc}")
    if args.output.resolve() == args.roster.resolve():
        parser.error("--output must not overwrite the model roster")

    local_models = [m for m in models if m["backend"] == "local"]
    cloud_models = [m for m in models if m["backend"] == "openrouter"]
    if not local_models:
        parser.error("roster contains no local models to preflight")
    hardware = get_hardware()
    runtimes = {name: get_runtime(name) for name in sorted({m.get("runtime", "vllm") for m in local_models})}
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        print(f"huggingface_hub is required for repo metadata: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    try:
        api = HfApi()
    except Exception as exc:
        print(f"cannot initialize Hugging Face client: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    model_rows = [inspect_model(model, hardware, runtimes, api) for model in local_models]
    failed_repositories = sum(row["repo_access"] != "accessible" for row in model_rows)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "roster_version": roster.get("roster_version"),
        "inspection_scope": "read-only metadata and installed runtime checks; no weights downloaded or model served",
        "hardware": hardware,
        "runtimes": runtimes,
        "summary": {
            "models_total": len(models),
            "local_models_checked": len(model_rows),
            "openrouter_models_listed_not_probed": len(cloud_models),
            "ready_for_pinned_server_smoke": sum(row["preflight"] == "ready_for_pinned_server_smoke" for row in model_rows),
            "repository_checks_failed": failed_repositories,
            "gpu_detected": bool(hardware.get("gpu_available")),
        },
        "local_models": model_rows,
    }
    if args.include_cloud:
        report["cloud_models_not_probed"] = [
            {"key": m.get("key"), "name": m.get("name"), "openrouter_id": m.get("openrouter_id")}
            for m in cloud_models
        ]

    temp_path: Path | None = None
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent,
            prefix=f".{args.output.name}.", suffix=".tmp", delete=False,
        ) as temp_output:
            temp_path = Path(temp_output.name)
            json.dump(report, temp_output, ensure_ascii=False, indent=2)
            temp_output.write("\n")
        os.replace(temp_path, args.output)
    except Exception as exc:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        print(f"Cannot write preflight report {args.output}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"GPU: {hardware.get('gpu_name') or 'not detected'} | VRAM total/free: "
          f"{gib(hardware.get('total_vram_bytes'))}/{gib(hardware.get('free_vram_bytes'))}")
    for row in report["local_models"]:
        size = gib(row.get("matching_weight_bytes"))
        print(f"{row['key']:32} {size:>10}  {row['runtime_architecture_supported']!s:38} {row['preflight']}")
    print(f"Report: {args.output}")
    print("A ready result means proceed to a separate pinned one-question server smoke; it is not a quality pass.")
    if not hardware.get("gpu_available"):
        print("GPU not detected: report is incomplete for a server-fit decision.", file=sys.stderr)
        return 1
    if failed_repositories:
        print(f"{failed_repositories} model repository check(s) failed; resolve access/network issues before deciding.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
