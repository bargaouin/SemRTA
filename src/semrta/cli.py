from __future__ import annotations
import argparse
import json
from pathlib import Path
from .dataset import generate
from .experiment import suite, fit, evaluate, validate_dataset
from .io import read_jsonl, save_json, write_jsonl
from .methods import METHODS
from .reporting import analyze

def main():
    p = argparse.ArgumentParser(description="SemRTA controlled benchmark and speech experiment pipeline")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("generate")
    q.add_argument("--output", required=True)
    q.add_argument("--groups", type=int, default=240)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--stress", action="store_true")
    q = sub.add_parser("validate")
    q.add_argument("--data", required=True)
    q = sub.add_parser("fit")
    q.add_argument("--data", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--alpha", type=float, default=.1)
    q = sub.add_parser("run")
    q.add_argument("--data", required=True)
    q.add_argument("--calibration", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    q.add_argument("--dt", type=float, default=.2)
    q.add_argument("--horizon", type=float, default=24.)
    q = sub.add_parser("suite")
    q.add_argument("--config", required=True)
    q = sub.add_parser("analyze")
    q.add_argument("--episodes", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--bootstrap", type=int, default=1500)
    args = p.parse_args()
    if args.command == "generate":
        rows = generate(args.output, args.groups, args.seed, args.stress)
        print(f"generated {len(rows)} records in {args.groups} independent groups")
    elif args.command == "validate":
        rows = read_jsonl(args.data)
        validate_dataset(rows)
        print(f"validated {len(rows)} records")
    elif args.command == "fit":
        save_json(args.output, fit(read_jsonl(args.data), args.alpha))
    elif args.command == "run":
        rows = read_jsonl(args.data)
        validate_dataset(rows)
        cal = json.loads(Path(args.calibration).read_text())
        result, _ = evaluate(rows, cal, args.methods, args.dt, args.horizon)
        write_jsonl(args.output, result)
        print(f"executed {len(result)} episodes")
    elif args.command == "suite":
        out = suite(json.loads(Path(args.config).read_text()))
        analyze(out/"episodes.jsonl", out)
        print(f"results: {out}")
    elif args.command == "analyze":
        analyze(args.episodes, args.output, args.bootstrap)

if __name__ == "__main__":
    main()
