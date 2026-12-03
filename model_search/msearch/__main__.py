"""Command line for the model search. Run from `model_search/`:

    python -m msearch status
    python -m msearch run <candidate> [<candidate> ...]   # cv, then screening and the decision
    python -m msearch cv <candidate>                      # cross-validation only
    python -m msearch advance <candidate>                 # screening and the decision only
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
    analyze = commands.add_parser("analyze")
    analyze.add_argument("candidate")
    analyze.add_argument("--against")
    for name in ("status", "close-round", "leaderboard", "unseal", "duplicates"):
        commands.add_parser(name)
    commands.add_parser("stop").add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    store = Store(smoke=args.smoke)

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
