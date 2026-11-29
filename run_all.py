"""
Runs the project: python run_all.py [--data-dir data/ml-1m] [--out results] [--parts 1 2 3]
"""
import argparse
import logging
import sys
import time
from pathlib import Path


def _setup_logging(out_dir: Path):
    # The file log (results/logs/run.log) is committed, so it must be reproducible:
    # no timestamps and no wall-clock durations, so it only changes when results/code change.
    # The console keeps timestamps.
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    file = logging.FileHandler(out_dir / "logs" / "run.log", mode="w", encoding="utf-8")
    file.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[console, file])
    # matplotlib's one-off "building the font cache" warning would make the log machine-dependent
    logging.getLogger("matplotlib").setLevel(logging.ERROR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/ml-1m", help="folder containing ratings.dat and movies.dat")
    ap.add_argument("--out", default="results")
    # Part 2 takes about 5 minutes, so one part can be rerun alone: --parts 3
    ap.add_argument("--parts", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    args = ap.parse_args()

    out_dir = Path(args.out)
    _setup_logging(out_dir)
    log = logging.getLogger("run_all")

    data_dir = Path(args.data_dir)
    missing = [f for f in ("ratings.dat", "movies.dat") if not (data_dir / f).exists()]
    if missing:
        log.error("missing %s in %s — point --data-dir at the unzipped ml-1m folder", missing, data_dir)
        sys.exit(1)

    from src.experiments.run_part1 import run_part1
    from src.experiments.run_part2 import run_part2
    from src.experiments.run_part3 import run_part3
    for part, run_part in [(1, run_part1), (2, run_part2), (3, run_part3)]:
        if part not in args.parts:
            continue
        t0 = time.time()
        log.info("===== Part %d =====", part)
        run_part(data_dir, out_dir)
        log.info("Part %d done", part)
        print(f"Part {part} done in {time.time() - t0:.1f} s")  # console only, keeps run.log deterministic


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger("run_all").exception("run failed")
        sys.exit(1)
