from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from twoe_lrpm.csns import sequential_parameter_search, solve_csns
from twoe_lrpm.generator import generate_benchmark_like_instance
from twoe_lrpm.milp import solve_compact_milp
from twoe_lrpm.models import CSNSConfig, Instance
from twoe_lrpm.teacher_adapter import adapt_teacher_workbook


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["synthetic", "teacher"], default="synthetic")
    parser.add_argument("--teacher-file", default=str(ROOT.parent / "data_100200400.xlsx"))
    parser.add_argument("--customers", type=int, default=20)
    parser.add_argument("--cds", type=int, default=5)
    parser.add_argument("--cps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--time-limit", type=int, default=120)
    parser.add_argument("--skip-milp", action="store_true")
    parser.add_argument("--n-cd", type=int, default=2)
    parser.add_argument("--n-ct", type=int, default=2)
    parser.add_argument("--n-cf", type=int, default=4)
    parser.add_argument("--itmax", type=int, default=20)
    parser.add_argument("--hmax", type=int, default=5)
    parser.add_argument("--gmax", type=int, default=20)
    parser.add_argument("--intensity", type=int, default=20)
    parser.add_argument("--parameter-search-repeats", type=int, default=30)
    return parser


def make_instance(args: argparse.Namespace) -> Instance:
    if args.mode == "teacher":
        return adapt_teacher_workbook(args.teacher_file, cp_count=args.cps)
    return generate_benchmark_like_instance(
        name=f"C{args.customers}-S{args.cds}-P{args.cps}-seed{args.seed}",
        n_cd_candidates=args.cds,
        n_cp_candidates=args.cps,
        n_customers=args.customers,
        seed=args.seed,
    )


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instance = make_instance(args)
    instance_path = out_dir / f"{instance.name}.instance.json"
    instance.to_json(instance_path)

    base = CSNSConfig(
        n_cd=max(1, min(args.n_cd, len(instance.cds))),
        n_ct=args.n_ct,
        n_cf=args.n_cf,
        itmax=args.itmax,
        hmax=args.hmax,
        gmax=args.gmax,
        intensity=args.intensity,
        parameter_search_repeats=args.parameter_search_repeats,
        random_seed=args.seed,
    )
    tuned = sequential_parameter_search(
        instance=instance,
        base_config=base,
        max_ct=min(4, len(instance.cps)),
        max_cf=min(8, max(2, len(instance.customers) // 3)),
    )
    csns_solution = solve_csns(instance, tuned)
    csns_solution.to_json(out_dir / f"{instance.name}.csns.json")

    if not args.skip_milp and len(instance.customers) <= 20:
        milp_solution = solve_compact_milp(instance, tuned, time_limit=args.time_limit)
        milp_solution.to_json(out_dir / f"{instance.name}.milp.json")
        gap = (csns_solution.objective - milp_solution.objective) / max(1.0, csns_solution.objective)
        summary = {
            "instance": instance.name,
            "csns_objective": csns_solution.objective,
            "milp_objective": milp_solution.objective,
            "relative_gap_vs_csns": gap,
            "config": tuned.__dict__,
        }
    else:
        summary = {
            "instance": instance.name,
            "csns_objective": csns_solution.objective,
            "config": tuned.__dict__,
            "milp": "skipped for larger instance",
        }

    (out_dir / f"{instance.name}.summary.json").write_text(
        __import__("json").dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
