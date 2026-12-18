"""Head-to-head reproducible benchmark: Baseline C9 StratOS vs Factory Engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracks.cloud9.baseline import BaselineStratOSEngine
from tracks.cloud9.dataset import Cloud9Dataset, generate_cloud9_dataset
from tracks.cloud9.factory_engine import FactoryStratOSEngine


def run_benchmark(
    seed: int = 42,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run baseline vs factory_engine on identical dataset and emit results.json."""
    dataset: Cloud9Dataset = generate_cloud9_dataset(seed=seed)

    baseline_engine = BaselineStratOSEngine(dataset)
    base_res = baseline_engine.run()

    factory_engine = FactoryStratOSEngine(dataset)
    fac_res = factory_engine.run()

    # Compare tactical scouting parity
    scouting_matches = sum(
        1
        for b, f in zip(base_res.scouting_results, fac_res.scouting_results)
        if b[2] == f[2] and abs(b[0] - f[0]) < 1e-9 and b[3] == f[3]
    )
    scouting_acc = scouting_matches / max(1, len(base_res.scouting_results))

    base_p99_ms = base_res.scouting_p99_s * 1000.0
    fac_p99_ms = fac_res.scouting_p99_s * 1000.0

    results: dict[str, Any] = {
        "track": "cloud9",
        "seed": seed,
        "dataset": {
            "num_matches": dataset.num_matches,
            "num_events": dataset.num_events,
            "num_draft_scenarios": len(dataset.draft_scenarios),
            "num_scouting_queries": len(dataset.scouting_queries),
        },
        "bounded_metrics": {
            "draft_expected_winrate": {
                "baseline": round(base_res.mean_expected_winrate, 6),
                "factory": round(fac_res.mean_expected_winrate, 6),
                "ratio": round(
                    fac_res.mean_expected_winrate / max(1e-12, base_res.mean_expected_winrate),
                    6,
                ),
                "unit": "win_prob",
            },
            "scouting_recommendation_accuracy": {
                "baseline": 1.0,
                "factory": round(scouting_acc, 6),
                "ratio": round(scouting_acc, 6),
                "unit": "accuracy",
            },
        },
        "unbounded_metrics": {
            "match_event_ingestion_throughput": {
                "baseline": round(base_res.ingest_events_per_sec, 2),
                "factory": round(fac_res.ingest_events_per_sec, 2),
                "ratio": round(
                    fac_res.ingest_events_per_sec / max(1e-12, base_res.ingest_events_per_sec),
                    2,
                ),
                "unit": "events/sec",
            },
            "ban_pick_draft_simulation_rate": {
                "baseline": round(base_res.draft_states_per_sec, 2),
                "factory": round(fac_res.draft_states_per_sec, 2),
                "ratio": round(
                    fac_res.draft_states_per_sec / max(1e-12, base_res.draft_states_per_sec),
                    2,
                ),
                "unit": "states/sec",
            },
            "p99_tactical_scouting_latency_speedup": {
                "baseline": round(base_p99_ms, 6),
                "factory": round(fac_p99_ms, 6),
                "ratio": round(base_p99_ms / max(1e-12, fac_p99_ms), 2),
                "unit": "ms (ratio = baseline_p99 / factory_p99)",
            },
            "strategy_regression_contract_assertions": {
                "baseline": float(base_res.assertions_count),
                "factory": float(fac_res.assertions_count),
                "ratio": round(
                    fac_res.assertions_count / max(1, base_res.assertions_count),
                    2,
                ),
                "unit": "assertions/run",
            },
        },
        "governance": {
            "frozen_core_passed": fac_res.governance.frozen_core_passed,
            "finish_gate_passed": fac_res.governance.finish_gate_passed,
            "steady_state_passed": fac_res.governance.steady_state_passed,
            "ipr_succeeded": fac_res.governance.ipr_succeeded,
            "km_mttf": round(fac_res.governance.km_mttf, 4),
            "admission_verdict": fac_res.governance.admission_verdict,
            "compiled_hyperedges": fac_res.governance.compiled_hyperedges,
            "metering_allowed": fac_res.governance.metering_allowed,
            "total_assertions": fac_res.governance.total_assertions,
        },
    }

    out = output_path or (Path(__file__).resolve().parent / "results.json")
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
