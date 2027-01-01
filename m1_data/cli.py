"""CLI entry point for Module 1 data generation and realism reporting.

Usage:
    python -m m1_data.cli --config config.yaml --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

from contracts.config import load_config
from m1_data.generate import generate
from m1_data.report import generate_realism_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TRACE synthetic data and realism report.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Override project.seed")
    parser.add_argument("--no-persist", action="store_true", help="Do not write CSV/SQLite files")
    parser.add_argument("--no-report", action="store_true", help="Skip realism report and plots")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    ds = generate(cfg, seed=args.seed, persist=not args.no_persist)
    print(
        f"Generated {ds.metadata['n_accounts']} accounts, "
        f"{ds.metadata['n_transactions']} txns "
        f"({ds.metadata['suspicious_txn_ratio']*100:.2f}% suspicious, "
        f"{ds.metadata['mixed_pattern_ratio']*100:.1f}% mixed). "
        f"SHA-256: {ds.checksum}"
    )

    if not args.no_report:
        rep = generate_realism_report(ds, cfg, write_files=not args.no_persist)
        print(
            f"Realism checks -> neg_bal={rep['negative_balances']}, "
            f"orphans={rep['orphan_senders'] + rep['orphan_receivers']}, "
            f"split_leaks={rep['split_leak_accounts']}, "
            f"auc_violations={rep['auc_violations']}"
        )


if __name__ == "__main__":
    main()
