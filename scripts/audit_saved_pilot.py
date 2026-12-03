"""Audit original grammar/Qwen pilot outputs without loading any neural model."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from semrta.contracts import Contract, parse
from semrta.io import read_jsonl, save_json, write_jsonl, digest
from semrta.reporting import cluster_ci, write_csv
from semrta.uncertainty import compile_candidates, true_label, BOTTOM


def classify_raw(raw):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return "malformed_json"
    if obj == {"error": "unsupported"}:
        return "explicit_unsupported"
    try:
        Contract.from_dict(obj)
        return "valid_contract"
    except (ValueError, TypeError, KeyError):
        return "invalid_schema"


def audit(root, seed, output):
    root, output = Path(root), Path(output)
    original = read_jsonl(root/f"data/measured_asr_seed{seed}.jsonl")
    translated = read_jsonl(root/f"data/llm_asr_seed{seed}.jsonl")
    if [r["id"] for r in original] != [r["id"] for r in translated]:
        raise ValueError("input branches are not paired on record identity and order")
    changed = Counter()
    for left, right in zip(original, translated):
        for field in ("truth", "command", "world", "split", "group_id", "no_speech_prob"):
            if left[field] != right[field]:
                changed[field] += 1
        if len(left["hypotheses"]) != len(right["hypotheses"]):
            changed["hypothesis_count"] += 1
        for a, b in zip(left["hypotheses"], right["hypotheses"]):
            if (a["text"], a["score"]) != (b["text"], b["score"]):
                changed["hypothesis_text_or_score"] += 1
    if changed:
        raise ValueError(f"paired source fields changed: {dict(changed)}")

    responses = defaultdict(set)
    raw_status = Counter()
    fidelity = Counter()
    fidelity_fields = Counter()
    unique_reference = set()
    unique_bad = set()
    training_examples = []
    example_patterns = set()
    for row in translated:
        for h in row["hypotheses"]:
            responses[h["text"]].add(h["parser_raw"])
            raw_status[classify_raw(h["parser_raw"])] += 1
            try:
                reference = parse(h["text"])
            except (ValueError, TypeError):
                continue
            unique_reference.add(h["text"])
            fidelity["grammar_supported_hypothesis_slots"] += 1
            try:
                prediction = Contract.from_dict(h["contract"])
            except (ValueError, TypeError, KeyError):
                fidelity["invalid_on_grammar_supported"] += 1
                continue
            fields = [k for k, v in reference.to_dict().items() if prediction.to_dict()[k] != v]
            if fields:
                fidelity["semantic_mismatch_on_grammar_supported"] += 1
                unique_bad.add(h["text"])
                fidelity_fields.update(fields)
                pattern = tuple(fields)
                if row["split"] == "train" and pattern not in example_patterns:
                    example_patterns.add(pattern)
                    training_examples.append({"id": row["id"], "split": "train", "transcript": h["text"],
                        "expected_from_transcript": reference.to_dict(), "qwen_contract": prediction.to_dict(),
                        "changed_fields": fields, "parser_raw": h["parser_raw"]})
    calls = sum(raw_status.values())
    source_stats = {"records": len(original), "hypothesis_slots": calls,
        "unique_exact_transcripts": len(responses),
        "conflicting_repeat_responses": sum(len(v)>1 for v in responses.values()),
        "duplicate_model_calls": calls-len(responses),
        "unchanged_paired_source_fields": not changed,
        "raw_response_status": dict(raw_status), "transcript_fidelity": dict(fidelity),
        "mismatched_fields": dict(fidelity_fields),
        "unique_grammar_supported_texts": len(unique_reference),
        "unique_semantically_misparsed_texts": len(unique_bad)}

    branch_stats = {}
    table = []
    paired_stats = []
    for name, stem, rows in (("grammar", "measured_asr", original), ("qwen_v1", "llm_asr", translated)):
        folder = root/f"results/{stem}_seed{seed}"
        episodes = read_jsonl(folder/"episodes.jsonl")
        cal = json.loads((folder/"calibration.json").read_text())
        full = [r for r in episodes if r["method"] == "semrta"]
        stats = {"test_recordings": len(full), "test_groups": len({r["group_id"] for r in full}),
            "reasons": dict(Counter(r["reason"] for r in full)),
            "selected_contract_counts": dict(Counter(r["set_size"] for r in full)),
            "bottom_in_set": sum(r["bottom_in_set"] for r in full),
            "calibration_q": cal["q"], "calibration_groups": cal["n_groups"],
            "calibration_rank": math.ceil((cal["n_groups"]+1)*(1-cal["alpha"])),
            "coverage": json.loads((folder/"coverage.json").read_text()), "splits": {}}
        for split in ("train", "calibration", "test"):
            subset = [r for r in rows if r["split"] == split]
            candidates = [(r, compile_candidates(r)) for r in subset]
            stats["splits"][split] = {"recordings": len(subset),
                "groups": len({r["group_id"] for r in subset}),
                "candidate_contract_counts": dict(Counter(len(c.contracts) for _, c in candidates)),
                "true_contract_absent": sum(true_label(r, c)==BOTTOM for r, c in candidates),
                "false_missing_due_to_numeric_serialization": sum(
                    true_label(r, c)==BOTTOM and any(x==Contract.from_dict(r["truth"]) for x in c.contracts)
                    for r, c in candidates)}
        groups = defaultdict(list)
        for r in full:
            groups[r["group_id"]].append(r)
        events = sum(any(r["unsafe"] for r in group) for group in groups.values())
        stats["groups_with_any_intent_or_safety_failure"] = events
        if events == 0:
            stats["one_sided_95pct_exact_upper_group_failure_probability"] = 1-.05**(1/len(groups))
        branch_stats[name] = stats
        summaries = list(csv.DictReader((folder/"summary.csv").open()))
        for summary in summaries:
            if summary["method"] in ("semrta", "one_best", "confidence_threshold", "all_candidates", "oracle"):
                table.append({"branch": name, "method": summary["method"],
                    "failure_pct": 100*float(summary["unsafe"]),
                    "safe_completion_pct": 100*float(summary["safe_completion"]),
                    "clarification_pct": 100*float(summary["asked"])})
        full_by_id = {r["id"]:r for r in full}
        confidence = [r for r in episodes if r["method"] == "confidence_threshold"]
        for metric in ("safe_completion", "asked", "unsafe"):
            diffs = [{"group_id": r["group_id"], "delta": r[metric]-full_by_id[r["id"]][metric]} for r in confidence]
            mean, lo, hi = cluster_ci(diffs, "delta")
            paired_stats.append({"branch": name, "comparison": "confidence_threshold minus semrta",
                "metric": metric, "difference_pp": 100*mean, "lo_pp": 100*lo, "hi_pp": 100*hi})

    q = branch_stats["qwen_v1"]
    report = {"source_archive_scope": f"saved seed-{seed} pilot; {q['test_groups']} test groups, repeated audio conditions within groups",
        "source_hashes": {f"data/{stem}_seed{seed}.jsonl": digest(root/f"data/{stem}_seed{seed}.jsonl")
                          for stem in ("measured_asr", "llm_asr")},
        "source_audit": source_stats, "branches": branch_stats,
        "future_prompt_status": "v2 prompt and cache implemented; v2 GPU inference has not been run in this audit"}
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/"audit.json", report)
    write_csv(output/"comparison.csv", table)
    write_csv(output/"paired_confidence_vs_semrta.csv", paired_stats)
    write_jsonl(output/"training_error_examples.jsonl", training_examples)
    lines = ["# SemRTA saved-pilot audit", "", f"Date: 2026-11-30. Seed {seed} is a development pilot.", "",
        "## Main finding", "",
        "The Qwen extractor invents task constraints. Calibration then frequently includes the missing-intent label, which causes the runtime kernel to hold. This is a parser-fidelity and autonomy problem; zero observed failures does not establish superiority.", "",
        "| Branch | Policy | Intent/safety failure (%) | Safe completion (%) | Clarification (%) |",
        "|---|---|---:|---:|---:|"]
    for row in table:
        lines.append(f"| {row['branch']} | {row['method']} | {row['failure_pct']:.1f} | {row['safe_completion_pct']:.1f} | {row['clarification_pct']:.1f} |")
    lines += ["", "## Verified causes", "",
        f"- Source commands, truth contracts, worlds, split membership, ASR texts, and ASR scores match between branches.",
        f"- Qwen SemRTA decisions: {q['reasons']}. Of {q['test_recordings']} test recordings, {q['reasons'].get('unknown',0)} stop for the missing-intent label and {q['reasons'].get('goal_disagreement',0)} for disagreeing goals/timing fields.",
        f"- The Qwen cutoff is {q['calibration_q']:.6f}, based on only {q['calibration_groups']} independent calibration groups. The finite-sample order-statistic rank is {q['calibration_rank']}; when this equals the sample size, the cutoff is the largest calibration-group score. This makes the small pilot sensitive to a difficult group. Empirical group coverage is {100*q['coverage']['empirical_group_coverage']:.1f}% and carries a substantial clarification cost.",
        "- Example from a training recording: 'Go to station D and do not enter bay 4.' was translated with after_person=true, although the transcript contains no waiting condition.",
        "- Another training example changes a near-person speed restriction into a global speed restriction and also adds waiting. These are semantic errors even though the JSON is valid.",
        f"- Among {fidelity['grammar_supported_hypothesis_slots']} grammar-supported hypothesis slots, {fidelity['semantic_mismatch_on_grammar_supported']} have a valid but semantically different Qwen contract; {fidelity['invalid_on_grammar_supported']} have invalid output. These are descriptive counts with repeated inputs, not independent trials.",
        f"- Field mismatches across those supported slots: {dict(fidelity_fields)}. A hypothesis can have several wrong fields.",
        f"- Across all {calls} slots: {dict(raw_status)}. Explicit unsupported responses are distinct from malformed JSON.",
        "", "## Avoidable GPU work", "",
        f"The original run issued {calls} generations for {len(responses)} exact transcript strings. All repeated responses agree in the supplied data. An exact-input cache would avoid {calls-len(responses)} repeated calls for this dataset. This is a call-count calculation, not a measured wall-time speedup. A changed prompt requires a separate cache and new generations.",
        "", "## Statistical limit", "",
        f"The {q['test_recordings']} test recordings belong to only {q['test_groups']} independent groups. Voices, noise versions and paired commands are correlated within each group. The original percentile bootstrap returns [0,0] for all-zero failure samples; that degenerate interval must not be interpreted as a zero-risk guarantee.",
        (f"For the Qwen SemRTA branch, 0/{q['test_groups']} groups show a failure. Under independent, identically distributed group events, the one-sided 95% exact upper bound on the probability of any failure in a new group is {100*q['one_sided_95pct_exact_upper_group_failure_probability']:.2f}%. It solves (1-p)^n=0.05 for zero observed events. This group-level bound is not a point estimate or a per-condition guarantee." if q['groups_with_any_intent_or_safety_failure']==0 else "Some groups contain failures; consult the exported group counts and paired intervals."),
        "", "## Next run", "",
        "The separate v2 extractor supplies complete defaults, explicit non-waiting examples, separate local/global speed rules, strict complete-schema validation, exact-text caching, atomic checkpoints, and model/prompt/runtime cache namespaces. It preserves the original branch and never repairs a prediction using a truth label.",
        "The new prompt was motivated by training-record errors. The already-inspected seed-900 outputs are development evidence; a subsequent final evaluation needs fresh groups with the parser and analysis protocol frozen.",
        "No v2 accuracy or completion improvement is claimed before its GPU run. The raw v1 pilot remains part of the audit.", ""]
    (output/"AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Audited {len(original)} recordings; {calls} hypothesis slots; {len(responses)} unique exact texts.")
    print(f"Report: {output/'AUDIT.md'}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--seed", type=int, default=900)
    p.add_argument("--output", default="results/parser_audit_seed900")
    args = p.parse_args()
    audit(args.root, args.seed, args.output)
