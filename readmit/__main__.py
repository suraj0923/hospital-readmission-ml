"""python -m readmit {train,report,serve,score,monitor}"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="readmit", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="nested CV, then final model and report")
    t.add_argument("--data", default="data/diabetic_data.csv")
    t.add_argument("--out", default="artifacts")
    sub.add_parser("report", help="rebuild MODEL_CARD.md and the dashboard")
    s = sub.add_parser("serve", help="local API")
    s.add_argument("--port", type=int, default=8092)
    c = sub.add_parser("score", help="score encounters from a JSON file")
    c.add_argument("file")
    m = sub.add_parser("monitor", help="drift check for a CSV batch")
    m.add_argument("csv")
    args = ap.parse_args(argv)

    if args.command == "train":
        from . import train
        train.run(args.data, args.out)
    elif args.command == "report":
        from . import report
        report.write()
    else:
        from . import scoring
        bundle = scoring.load_bundle()
        if args.command == "serve":
            from . import api
            print(f"Listening on http://127.0.0.1:{args.port}")
            api.serve(bundle, args.port)
        elif args.command == "score":
            body = json.loads(Path(args.file).read_text())
            print(json.dumps(scoring.score(bundle, body["encounters"], explain=True), indent=2))
        else:
            from . import data, monitor
            frame, _ = data.cohort(data.load(args.csv))
            print(json.dumps(monitor.drift(bundle, frame), indent=2))


if __name__ == "__main__":
    main()
