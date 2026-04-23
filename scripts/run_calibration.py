#!/usr/bin/env python3
"""
CLI for running Apriori simulation calibration standalone.

Usage:
  python3 scripts/run_calibration.py \\
    --dag-config product_flow/loop_health/dag_config.json \\
    --target-group "mid-income salaried employees in Bengaluru" \\
    --num-personas 20 \\
    --max-iterations 5

Flags:
  --dry-run            Compute delta only, don't update params
  --tribe              Enable TRIBE v2 scoring (requires tribev2 installed)
  --output json|text   Output format for final report (default: text)
  --product-domain     fintech|dating (default: fintech)
  --country            IN|US (default: IN)
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.calibration.calibration_engine import calibration_engine
from src.calibration.config_store import calibration_config_store
from src.core.dag_flow import dag_flow_from_dict
from src.core.langgraph_orchestrator import SimulationOrchestrator
from src.utils.config import BASE_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apriori calibration CLI — closes gap between simulation and real analytics"
    )
    parser.add_argument(
        "--dag-config",
        required=True,
        help="Path to dag_config.json relative to repo root",
    )
    parser.add_argument(
        "--target-group",
        required=True,
        help="Free-text persona segment description (e.g. 'mid-income salaried employees in Bengaluru')",
    )
    parser.add_argument("--num-personas", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--convergence-threshold", type=float, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute delta only — do not update calibration params",
    )
    parser.add_argument(
        "--tribe",
        action="store_true",
        help="Enable TRIBE v2 brain activation scoring (requires tribev2 installed)",
    )
    parser.add_argument("--product-domain", default="fintech", choices=["fintech", "dating"])
    parser.add_argument("--country", default="IN", choices=["IN", "US"])
    parser.add_argument("--output", default="text", choices=["text", "json"])
    return parser.parse_args()


async def main():
    args = parse_args()

    dag_path = Path(args.dag_config)
    if not dag_path.is_absolute():
        dag_path = BASE_DIR / dag_path
    if not dag_path.exists():
        print(f"ERROR: dag_config.json not found: {dag_path}", file=sys.stderr)
        sys.exit(1)

    config = calibration_config_store.load(args.dag_config)
    if config is None:
        print(
            f"ERROR: No calibration_config.json found alongside {args.dag_config}.\n"
            "Run POST /api/v1/calibration/setup first, or create calibration_config.json manually.",
            file=sys.stderr,
        )
        sys.exit(1)

    dag_data = json.loads(dag_path.read_text())
    dag_flow = dag_flow_from_dict(dag_data)
    orchestrator = SimulationOrchestrator()

    if args.dry_run:
        print("DRY RUN — computing current delta without updating params...")
        report = await calibration_engine.compute_current_delta(
            dag_config_path=args.dag_config,
            dag_flow=dag_flow,
            simulation_orchestrator=orchestrator,
            target_group=args.target_group,
            num_personas=args.num_personas,
            product_domain=args.product_domain,
            country=args.country,
        )
        if report is None:
            print("ERROR: Could not compute delta.", file=sys.stderr)
            sys.exit(1)
        _print_report(report, args.output)
        return

    # Full calibration loop with streaming progress
    print(f"Starting calibration for {config.flow_id}...\n")

    async for event in calibration_engine.run_calibration(
        dag_config_path=args.dag_config,
        dag_flow=dag_flow,
        simulation_orchestrator=orchestrator,
        target_group=args.target_group,
        num_personas=args.num_personas,
        product_domain=args.product_domain,
        country=args.country,
        max_iterations=args.max_iterations,
        convergence_threshold_pct=args.convergence_threshold,
    ):
        _print_event(event, args.output)
        if event.type in ("converged", "max_iterations_reached", "error"):
            break

    print("\nCalibration complete.")


def _print_event(event, fmt: str):
    if fmt == "json":
        print(json.dumps({"type": event.type, "iteration": event.iteration, "data": event.data}))
        return

    t = event.type
    d = event.data
    if t == "calibration_started":
        print(f"[START] flow={d.get('flow_id')} max_iter={d.get('max_iterations')} threshold={d.get('threshold_pct')}%")
    elif t == "analytics_fetched":
        print(f"[ANALYTICS] {d.get('total_events')} events from {d.get('sources')}")
    elif t == "tribe_scored":
        print(f"[TRIBE] scored {len(d.get('scored_nodes', []))} screens")
    elif t == "simulation_complete":
        print(f"[SIM] iter={d.get('iteration')} journeys={d.get('num_journeys')}")
    elif t == "delta_computed":
        print(
            f"[DELTA] iter={event.iteration} convergence={d.get('convergence_metric'):.1f}% "
            f"bias={d.get('bias')} critical={d.get('critical_nodes')}"
        )
    elif t == "params_updated":
        print(f"[PARAMS] updated nodes={d.get('updated_nodes')} target={d.get('completion_rate_target')}")
    elif t == "converged":
        print(f"[CONVERGED] ✅ convergence={d.get('convergence_metric'):.1f}% < {d.get('threshold_pct')}%")
    elif t == "max_iterations_reached":
        print(f"[MAX ITER] ⚠️  convergence={d.get('convergence_metric'):.1f}% (threshold={d.get('threshold_pct')}%)")
    elif t == "error":
        print(f"[ERROR] {d.get('message')}", file=sys.stderr)


def _print_report(report, fmt: str):
    if fmt == "json":
        print(json.dumps({
            "overall_convergence_metric": report.overall_convergence_metric,
            "overall_bias": report.overall_bias,
            "critical_nodes": report.critical_nodes,
            "moderate_nodes": report.moderate_nodes,
        }, indent=2))
        return
    print(f"\n{'='*60}")
    print(f"DELTA REPORT")
    print(f"{'='*60}")
    print(f"Convergence metric: {report.overall_convergence_metric:.1f}% mean absolute delta")
    print(f"Overall bias:       {report.overall_bias}")
    print(f"Critical nodes:     {report.critical_nodes or 'none'}")
    print(f"Moderate nodes:     {report.moderate_nodes or 'none'}")
    print(f"OK nodes:           {report.ok_nodes or 'none'}")
    print(f"Skipped (low data): {report.skipped_nodes or 'none'}")
    print()
    for nid, delta in report.node_deltas.items():
        if delta.skipped:
            continue
        print(f"  {nid}: real={delta.real.drop_off_rate_pct:.1f}% sim={delta.simulated.drop_off_rate_pct:.1f}% delta={delta.drop_off_delta_pct:+.1f}% [{delta.severity.upper()}]")


if __name__ == "__main__":
    asyncio.run(main())
