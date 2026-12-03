"""Versioned Qwen extraction with faithful-field instructions and exact-text caching.

This adds a new experimental condition. It never rewrites the original parser
outputs, uses no truth labels for extraction, and does not claim an improvement
until the new GPU experiment has been run.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from .contracts import Contract
from .io import digest, read_jsonl


DEFAULT = {
    "goal": "T", "forbidden": [], "speed": 1.0, "near_speed": 1.0,
    "clearance": 0.35, "after_person": False,
}
FIELDS = frozenset(DEFAULT)
SYSTEM_PROMPT_V2 = """You are a literal translator of one robot command, not a planner.
Return one JSON object with exactly these six keys:
goal, forbidden, speed, near_speed, clearance, after_person.

Initialize forbidden=[], speed=1.0, near_speed=1.0, clearance=0.35,
after_person=false. Change a field only when the supplied command explicitly
requires that change. Never add a precaution, waiting condition, or speed limit.

Rules:
1. goal is exactly one station letter from B,D,E,G,P,T, explicitly named in the
command. An unknown station, such as X or J, is unsupported. Do not guess a
similar-sounding valid station. A digit is not a station letter.
2. 'do not enter bay four' and 'avoid bay 4' add 'bay4' to forbidden. They do
not imply waiting for a person. The only supported zone names are bay2, bay4.
3. after_person is true ONLY when the command explicitly says to act after,
wait until, or wait for the person to leave bay 2. Otherwise it is false,
including when a command forbids a bay or mentions a person or a speed limit.
4. A speed restriction 'near the person/human' changes near_speed ONLY.
It leaves speed=1.0 unless a separate global speed restriction is stated.
5. A global speed restriction changes speed. It leaves near_speed=1.0 unless
a separate near-person speed restriction is stated. Units are meters/second.
6. A distance to keep away from the person changes clearance ONLY. It leaves
speed and near_speed unchanged and does not imply waiting.
7. Preserve every explicitly stated prohibition and temporal condition.
All numeric values are JSON numbers; after_person is a JSON Boolean.
If you cannot represent the command faithfully, return exactly
{"error":"unsupported"}. Output JSON only, without Markdown or commentary.

Examples (each object contains all fields):
Command: Move to station T.
JSON: {"goal":"T","forbidden":[],"speed":1.0,"near_speed":1.0,"clearance":0.35,"after_person":false}
Command: Go to station G and do not enter bay four.
JSON: {"goal":"G","forbidden":["bay4"],"speed":1.0,"near_speed":1.0,"clearance":0.35,"after_person":false}
Command: Proceed to station B and slow down to 0.30 meters per second near the person.
JSON: {"goal":"B","forbidden":[],"speed":1.0,"near_speed":0.30,"clearance":0.35,"after_person":false}
Command: Navigate to station E and keep 1.20 meters away from the person.
JSON: {"goal":"E","forbidden":[],"speed":1.0,"near_speed":1.0,"clearance":1.20,"after_person":false}
Command: Move to station D and keep speed below 0.50 meters per second.
JSON: {"goal":"D","forbidden":[],"speed":0.50,"near_speed":1.0,"clearance":0.35,"after_person":false}
Command: Go to station P after the person leaves bay two.
JSON: {"goal":"P","forbidden":[],"speed":1.0,"near_speed":1.0,"clearance":0.35,"after_person":true}
Command: Go to station X.
JSON: {"error":"unsupported"}
"""


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def decode_contract(raw):
    """Validate v2's complete JSON schema; never silently repair semantics."""
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate_json_key")
            obj[key] = value
        return obj
    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys)
    except ValueError as exc:
        if str(exc) == "duplicate_json_key":
            return None, "duplicate_json_key"
        return None, "malformed_json"
    except TypeError:
        return None, "malformed_json"
    if obj == {"error": "unsupported"}:
        return None, "explicit_unsupported"
    if not isinstance(obj, dict) or set(obj) != FIELDS:
        return None, "incomplete_or_extra_fields"
    try:
        contract = Contract.from_dict(obj)
        result = contract.to_dict()
        # Numeric JSON 1 and 1.0 have the same meaning. Normalize their
        # serialization without rounding or changing any numeric value.
        for field in ("speed", "near_speed", "clearance"):
            result[field] = float(result[field])
        return Contract.from_dict(result).to_dict(), None
    except (ValueError, TypeError, KeyError):
        return None, "invalid_schema_value"


def unique_transcripts(rows):
    """Exact text only; labels, scores, split, and source commands are unused."""
    return list(dict.fromkeys(h["text"] for row in rows for h in row["hypotheses"]))


@contextmanager
def cache_lock(cache_path):
    # Athena/Linux flock is released automatically if the process exits.
    import fcntl
    path = Path(str(cache_path) + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process is writing this parser cache") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def resolve_cached(rows, signature, cache_path, generate, progress=True):
    """Call generate(text) once per unseen exact text; persist each response.

    generate returns (raw_string, generation_seconds). Failed or unsupported
    responses are cached too; they are not retried until a favorable result.
    """
    cache_path = Path(cache_path)
    with cache_lock(cache_path):
        if cache_path.exists():
            state = json.loads(cache_path.read_text(encoding="utf-8"))
            if state.get("signature") != signature:
                raise ValueError("cache namespace differs; use a new cache for a new prompt/model/runtime")
            entries = state["entries"]
            for key, entry in entries.items():
                if key != sha_text(entry["text"]):
                    raise ValueError("cache text hash mismatch")
                contract, error = decode_contract(entry["raw"])
                if entry["contract"] != contract or entry["error"] != error:
                    raise ValueError("cache response validation mismatch")
        else:
            state = {"schema_version": 1, "signature": signature, "entries": {}}
            entries = state["entries"]
        texts = unique_transcripts(rows)
        generated = set()
        old_hits = 0
        for index, text in enumerate(texts):
            key = sha_text(text)
            if key in entries:
                if entries[key]["text"] != text:
                    raise ValueError("cache text collision")
                old_hits += 1
            else:
                raw, seconds = generate(text)
                if not isinstance(raw, str) or seconds < 0:
                    raise ValueError("invalid generation result")
                contract, error = decode_contract(raw)
                entries[key] = {"text": text, "raw": raw, "contract": contract,
                                "error": error, "generation_seconds": float(seconds)}
                generated.add(text)
                atomic_json(cache_path, state)
            if progress and (index == 0 or (index+1) % 10 == 0 or index+1 == len(texts)):
                print(f"Unique transcripts {index+1}/{len(texts)}; new calls={len(generated)}; cached={old_hits}", flush=True)
        total = sum(len(row["hypotheses"]) for row in rows)
        return entries, generated, {"records": len(rows), "hypothesis_slots": total,
            "unique_exact_transcripts": len(texts), "new_model_calls": len(generated),
            "previously_cached_unique_transcripts": old_hits,
            "duplicate_calls_avoided": total-len(texts)}


def materialize_rows(rows, entries, generated, signature):
    seen = set()
    result = []
    for source in rows:
        row = copy.deepcopy(source)
        for h in row["hypotheses"]:
            text = h["text"]
            item = entries[sha_text(text)]
            charged = text in generated and text not in seen
            h["parser_raw"] = item["raw"]
            h["contract"] = copy.deepcopy(item["contract"])
            h.pop("contract_error", None)
            if item["error"] is not None:
                h["contract_error"] = item["error"]
            h["parser_seconds"] = item["generation_seconds"] if charged else 0.
            h["parser_source_generation_seconds"] = item["generation_seconds"]
            h["parser_cache_hit"] = not charged
            seen.add(text)
        row["parser"] = {"type": "llm_v2_complete_schema", "model": signature["model"],
            "revision": signature.get("resolved_revision"), "prompt_sha256": signature["prompt_sha256"],
            "numeric_json_normalization": "int-to-float only; no rounding or semantic corrections"}
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source, output, cache = map(Path, (args.input, args.output, args.cache))
    if len({source.resolve(), output.resolve(), cache.resolve()}) != 3:
        raise ValueError("input, output and cache must be different files")

    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run inside the allocated GPU job")
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    resolved = getattr(config, "_commit_hash", None) or args.revision
    signature = {"implementation": "semrta-parser-v2.0", "model": args.model,
        "requested_revision": args.revision, "resolved_revision": resolved,
        "prompt_sha256": sha_text(SYSTEM_PROMPT_V2), "max_new_tokens": 192,
        "do_sample": False, "device": args.device,
        "dtype": "float16" if args.device == "cuda" else "float32",
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" else None}
    run_signature = {"input_sha256": digest(source), "generation": signature}
    sidecar = output.with_suffix(".run.json")
    if output.exists():
        if not args.resume or not sidecar.exists():
            raise FileExistsError("output exists; choose a new output or explicitly --resume")
        previous = json.loads(sidecar.read_text())
        if previous.get("signature") != run_signature:
            raise ValueError("resume inputs or parser settings differ")
        if previous.get("completed") and previous.get("output_sha256") == digest(output):
            print("Completed v2 output already exists and its hash matches; reusing it.", flush=True)
            return
        raise ValueError("existing output is incomplete or changed; retain it and use a new output path")
    rows = read_jsonl(source)
    if not rows:
        raise ValueError("input dataset is empty")
    atomic_json(sidecar, {"signature": run_signature, "completed": False,
                          "system_prompt": SYSTEM_PROMPT_V2})
    tokenizer = None
    model = None
    model_load_seconds = 0.

    def generate(text):
        nonlocal tokenizer, model, model_load_seconds
        if model is None:
            start = time.perf_counter()
            tokenizer = AutoTokenizer.from_pretrained(args.model, revision=resolved)
            model = AutoModelForCausalLM.from_pretrained(args.model, revision=resolved,
                torch_dtype=torch.float16 if args.device == "cuda" else torch.float32).to(args.device).eval()
            model_load_seconds = time.perf_counter()-start
        messages = [{"role": "system", "content": SYSTEM_PROMPT_V2},
                    {"role": "user", "content": text}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = tokenizer(rendered, return_tensors="pt").to(args.device)
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            tokens = model.generate(**batch, max_new_tokens=192, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        if args.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        raw = tokenizer.decode(tokens[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return raw, seconds

    entries, generated, statistics = resolve_cached(rows, signature, cache, generate)
    translated = materialize_rows(rows, entries, generated, signature)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name+f".tmp-{os.getpid()}")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            for row in translated:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, output)
    finally:
        if temp.exists():
            temp.unlink()
    statistics["invalid_hypothesis_slots"] = sum(h.get("contract_error") is not None
        for row in translated for h in row["hypotheses"])
    atomic_json(sidecar, {"signature": run_signature, "completed": True,
        "system_prompt": SYSTEM_PROMPT_V2, "statistics": statistics,
        "model_load_seconds": model_load_seconds, "output_sha256": digest(output)})
    print(f"Wrote {len(translated)} v2 records. New model calls: {statistics['new_model_calls']}.", flush=True)


if __name__ == "__main__":
    main()
