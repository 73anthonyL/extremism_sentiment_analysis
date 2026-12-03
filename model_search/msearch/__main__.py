"""Command line for the model search. Run from `model_search/`:

    python -m msearch status
    python -m msearch run <candidate> [<candidate> ...]   # cv, then screening and the decision
    python -m msearch cv <candidate>                      # cross-validation only
    python -m msearch advance <candidate>                 # screening and the decision only
    python -m msearch fit-members <stack>                 # fit a stack's members that lack predictions
    python -m msearch train-local <candidate>             # a fine-tune candidate, on this machine
    python -m msearch ingest <candidate> <run folder>     # a fine-tune job's predictions
    python -m msearch export-data                         # the file a fine-tune job reads
    python -m msearch analyze <candidate> [--against <other>]
    python -m msearch close-round
    python -m msearch leaderboard
    python -m msearch stop --reason "..."
    python -m msearch unseal                              # after the loop has stopped

`--smoke` runs on whatever split the checkout has and keeps everything under
external/model_search_smoke/: for checking the code, never for results.
"""

import argparse
import json
import sys

from . import data, loop, report
from .store import LoopError, Store


def _line(record):
    cv = record["cv"]["at_threshold"]
    text = (f"{record['name']}: OOF accuracy {cv['accuracy']:.4f} (repeat sd {record['cv']['accuracy_repeat_sd']:.4f}), "
            f"macro-F1 {cv['f1_macro']:.4f}, ROC-AUC {cv['roc_auc']:.4f}, {record['cv']['seconds']:.0f}s")
    screening = record.get("screening") or {}
    if "p_a_ahead" in screening:
        text += (f" | vs {screening['against']}: {screening['difference']:+.4f}, "
                 f"P(ahead) {screening['p_a_ahead']:.2f}")
    if "validation" in record:
        text += f" | validation accuracy {record['validation']['accuracy']:.4f}"
    if "confirmation" in record:
        text += (f", with OOF {record['confirmation']['difference']:+.4f}, "
                 f"P(ahead) {record['confirmation']['p_a_ahead']:.2f}")
    return text + f" | {record['status']}"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="msearch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "cv", "advance"):
        commands.add_parser(name).add_argument("candidates", nargs="+")
    commands.add_parser("train-local").add_argument("candidate")
    commands.add_parser("fit-members").add_argument("candidate")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("candidate")
    ingest.add_argument("run_dir")
    commands.add_parser("export-data")
    analyze = commands.add_parser("analyze")
    analyze.add_argument("candidate")
    analyze.add_argument("--against")
    for name in ("status", "close-round", "leaderboard", "unseal", "duplicates"):
        commands.add_parser(name)
    commands.add_parser("stop").add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    store = Store(smoke=args.smoke)
    if args.command in ("run", "cv", "advance", "fit-members", "train-local", "ingest", "close-round", "stop", "unseal"):
        with store.exclusive():
            return _dispatch(args, store)
    return _dispatch(args, store)


def _dispatch(args, store):
    try:
        if args.command in ("run", "cv", "advance"):
            frame = data.load(allow_other_split=args.smoke)
            store.check_pin(data.data_pin())
            for name in args.candidates:
                record = loop.run_cv(store, name, frame) if args.command in ("run", "cv") else None
                if args.command in ("run", "advance"):
                    record = loop.advance(store, name, frame)
                print(_line(record), flush=True)
            report.write_leaderboard(store)
        elif args.command == "fit-members":
            frame = data.load(allow_other_split=args.smoke)
            store.check_pin(data.data_pin())
            for member in loop.members_without_full(store, args.candidate):
                print(f"fitting {member} on all training rows", flush=True)
                loop.fit_full(store, member, frame, fit_members=True)
        elif args.command in ("train-local", "ingest"):
            frame = data.load(allow_other_split=args.smoke)
            store.check_pin(data.data_pin())
            if args.command == "train-local":
                loop.train_local(store, args.candidate, frame)
            else:
                loop.ingest(store, args.candidate, args.run_dir, frame)
            print(_line(loop.advance(store, args.candidate, frame)), flush=True)
            report.write_leaderboard(store)
        elif args.command == "export-data":
            print(loop.export_training_csv(store, data.load(allow_other_split=args.smoke)))
        elif args.command == "analyze":
            frame = data.load(allow_other_split=args.smoke)
            print(json.dumps(report.error_breakdown(store, args.candidate, frame, args.against), indent=2))
        elif args.command == "duplicates":
            print(json.dumps(data.duplicate_report(data.load(allow_other_split=args.smoke)), indent=2))
        elif args.command == "close-round":
            print(json.dumps(loop.close_round(store), indent=2))
            report.write_leaderboard(store)
        elif args.command == "stop":
            print(json.dumps(loop.stop(store, args.reason), indent=2))
            report.write_leaderboard(store)
        elif args.command == "unseal":
            for record in loop.unseal(store):
                print(f"{record['name']}: test accuracy {record['test']['accuracy']:.4f}, "
                      f"macro-F1 {record['test']['f1_macro']:.4f}")
            report.write_leaderboard(store)
        elif args.command == "leaderboard":
            print(report.write_leaderboard(store))
        elif args.command == "status":
            print(json.dumps(store.state(), indent=2))
            for record in sorted(store.all_results(), key=lambda r: -r["cv"]["at_threshold"]["accuracy"]):
                print(_line(record))
    except (LoopError, data.DataError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
