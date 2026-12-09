import argparse
import logging


def main():
    parser = argparse.ArgumentParser(prog="bench-audit")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="run the contamination audit")
    run_parser.add_argument("--config", default="configs/audit.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "run":
        from scripts.run_pipeline import run
        run(args.config)
