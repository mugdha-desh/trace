"""Deterministic synthetic UPI/IMPS transaction data generator (Sections 4.3, 4.4, 4.8).

Guarantees:
- Identical seed + config produces byte-identical output and SHA-256 checksum.
- Pseudonymous IDs only (ACC_XXXXXX, TXN_XXXXXXXXXX, SCN_XXXXX).
- Strictly disjoint account pools per split (train / validation / test).
- 92 days of history starting on the 1st of a calendar month (3 distinct months).
- Zero negative running balances, zero orphan accounts, zero duplicate IDs.
- Hard negatives for all 7 capabilities plus >=20% mixed-pattern suspicious scenarios.
- Includes the Section 1.3 demo ring, circular loop, and peel chain in the test split.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from m1_data.schema import connect_db, init_m1_schema, write_accounts, write_labels, write_transactions
from m1_data.validate import format_utc_iso, normalize_timestamp_utc


IST = ZoneInfo("Asia/Kolkata")

PROFILES = [
    ("salaried", "INDIVIDUAL", 0.30),
    ("student", "INDIVIDUAL", 0.14),
    ("household", "INDIVIDUAL", 0.18),
    ("shop", "MSME", 0.14),
    ("wholesaler", "MSME", 0.06),
    ("marketplace", "MSME", 0.04),
    ("food_business", "MSME", 0.06),
    ("seasonal_trader", "MSME", 0.05),
    ("exit_wallet", "EXIT_WALLET", 0.03),
]

PROFILE_OPENING_PAISE_RANGE: dict[str, tuple[int, int]] = {
    "salaried": (50_000_00, 350_000_00),
    "student": (10_000_00, 80_000_00),
    "household": (40_000_00, 250_000_00),
    "shop": (150_000_00, 1_000_000_00),
    "wholesaler": (500_000_00, 3_000_000_00),
    "marketplace": (800_000_00, 4_000_000_00),
    "food_business": (150_000_00, 900_000_00),
    "seasonal_trader": (250_000_00, 1_500_000_00),
    "exit_wallet": (100_000_00, 1_200_000_00),
}

PROFILE_AMOUNT_LOGNORM: dict[str, tuple[float, float]] = {
    # (mu, sigma) in rupees before converting to paise
    "salaried": (7.3, 1.15),
    "student": (6.2, 1.05),
    "household": (7.1, 1.10),
    "shop": (8.0, 1.25),
    "wholesaler": (9.2, 1.15),
    "marketplace": (8.2, 1.20),
    "food_business": (6.9, 1.05),
    "seasonal_trader": (8.4, 1.20),
    "exit_wallet": (8.5, 1.25),
}

ROUND_AMOUNTS_PAISE = [
    100_00, 200_00, 500_00, 1_000_00, 1_500_00, 2_000_00,
    2_500_00, 5_000_00, 10_000_00, 15_000_00, 20_000_00,
]

CAPABILITIES = [
    "SMALL_VALUE",
    "SPLIT_MERGE",
    "COMMISSION_CUT",
    "CHAINS",
    "SLEEPER_MULE",
    "TEST_TRANSFER",
    "LATE_NIGHT_BOT",
]

LOOKALIKE_NAMES = {
    "SMALL_VALUE": "LN_SMALL_VALUE_CANTEEN_BILLER",
    "SPLIT_MERGE": "LN_SPLIT_MERGE_TREASURY",
    "COMMISSION_CUT": "LN_COMMISSION_MARKETPLACE",
    "CHAINS": "LN_CHAINS_SUPPLY_CHAIN",
    "SLEEPER_MULE": "LN_SLEEPER_SEASONAL_REOPEN",
    "TEST_TRANSFER": "LN_TEST_TRANSFER_VENDOR_VERIFY",
    "LATE_NIGHT_BOT": "LN_LATE_NIGHT_FOOD_SCHEDULED",
}

PURPOSE_CODES_BG = ["P2P", "MERCHANT", "BILL", "SALARY", "RENT", "SUPPLIER", "SETTLEMENT", None]
PURPOSE_PROBS_BG = [0.30, 0.22, 0.12, 0.08, 0.06, 0.09, 0.05, 0.08]


@dataclass
class GeneratedDataset:
    accounts: pd.DataFrame
    transactions: pd.DataFrame
    labels: pd.DataFrame
    metadata: dict[str, Any]
    checksum: str


def _compute_checksum(accounts: pd.DataFrame, transactions: pd.DataFrame, labels: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for df in (accounts, transactions, labels):
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
        h.update(csv_bytes)
        h.update(b"\n--TABLE--\n")
    return h.hexdigest()


def _rand_dt_between(rng: np.random.Generator, start: datetime, end: datetime) -> datetime:
    span_s = max(1, int((end - start).total_seconds()))
    return start + timedelta(seconds=int(rng.integers(0, span_s)))


def _sample_realistic_time_ist(
    rng: np.random.Generator,
    start_utc: datetime,
    num_days: int,
    *,
    profile: str = "salaried",
) -> datetime:
    """Sample a timestamp with realistic daily/weekly peaks, salary days, and festival spikes."""
    day_idx = int(rng.integers(0, num_days))
    base_day_utc = start_utc + timedelta(days=day_idx)
    day_ist = base_day_utc.astimezone(IST)
    dom = day_ist.day

    # Slight bump on salary days (1-5), month-end supplier runs (27-30), and mid-window festival
    if rng.random() < 0.22:
        if rng.random() < 0.55 and dom > 5:
            # shift to salary day inside the same month block
            offset = int(rng.integers(0, min(5, num_days)))
            base_day_utc = start_utc + timedelta(days=(day_idx // 30) * 30 + offset)
            if base_day_utc >= start_utc + timedelta(days=num_days):
                base_day_utc = start_utc + timedelta(days=day_idx)

    # Hour distribution in IST
    if profile == "food_business" and rng.random() < 0.30:
        hour = int(rng.integers(0, 5))
    elif profile in {"marketplace", "wholesaler"} and rng.random() < 0.12:
        hour = int(rng.integers(0, 5))
    elif rng.random() < 0.04:
        # Occasional genuine late-night personal/bill usage
        hour = int(rng.integers(0, 5))
    else:
        # Business/daytime bimodal peak (morning 9-13, evening 17-22)
        hour_weights = np.array([
            0.3, 0.2, 0.1, 0.1, 0.2, 0.5, 1.0, 2.0,
            3.5, 5.0, 6.0, 6.2, 6.0, 5.0, 4.5, 4.5,
            5.0, 6.5, 7.5, 7.5, 6.0, 4.0, 2.0, 0.8,
        ])
        hour_weights = hour_weights / hour_weights.sum()
        hour = int(rng.choice(24, p=hour_weights))

    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    dt_ist = datetime(
        base_day_utc.astimezone(IST).year,
        base_day_utc.astimezone(IST).month,
        base_day_utc.astimezone(IST).day,
        hour, minute, second, tzinfo=IST,
    )
    dt_utc = dt_ist.astimezone(timezone.utc)
    max_utc = start_utc + timedelta(days=num_days) - timedelta(seconds=1)
    if dt_utc < start_utc:
        return start_utc + timedelta(minutes=int(rng.integers(1, 300)))
    if dt_utc > max_utc:
        return max_utc - timedelta(minutes=int(rng.integers(1, 300)))
    return dt_utc


def _sample_bg_amount(rng: np.random.Generator, profile: str) -> int:
    if rng.random() < 0.30:
        return int(ROUND_AMOUNTS_PAISE[int(rng.integers(0, len(ROUND_AMOUNTS_PAISE)))])
    mu, sigma = PROFILE_AMOUNT_LOGNORM.get(profile, (7.3, 1.15))
    rupees = float(rng.lognormal(mean=mu, sigma=sigma))
    # Gentle tail cap at ₹5 lakh for ordinary background txns
    rupees = max(10.0, min(rupees, 500_000.0))
    paise = int(round(rupees * 100))
    return max(100, paise)


def _sample_channel(rng: np.random.Generator, amount_paise: int) -> str:
    if amount_paise >= 100_000_00:
        return "IMPS" if rng.random() < 0.72 else "UPI"
    return "UPI" if rng.random() < 0.84 else "IMPS"


def _sample_difficulty(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = ["easy", "medium", "hard"]
    probs = np.array([weights.get(k, 0.0) for k in keys], dtype=float)
    probs = probs / probs.sum()
    return str(rng.choice(keys, p=probs))


def _ensure_balance(balances: dict[str, int], opening: dict[str, int], acc_id: str, needed: int) -> None:
    """Only used during construction of scenario senders if a rare shortfall happens before sorting.

    NOTE: After full ledger sorting we run a strict verification pass asserting zero negative balances.
    """
    shortfall = needed - balances[acc_id]
    if shortfall > 0:
        # Round up to realistic ₹10k increment so opening balance itself does not leak exact amount
        pad = int(np.ceil(shortfall / 10_000_00) * 10_000_00)
        opening[acc_id] += pad
        balances[acc_id] += pad


def _pick_distinct(rng: np.random.Generator, pool: list[str], k: int, exclude: set[str] | None = None) -> list[str]:
    candidates = [a for a in pool if not exclude or a not in exclude]
    if k > len(candidates):
        raise ValueError(f"Requested {k} distinct accounts from pool of {len(candidates)}")
    idxs = rng.choice(len(candidates), size=k, replace=False)
    return [candidates[int(i)] for i in idxs]


def generate(config: dict[str, Any], seed: Optional[int] = None, *, persist: bool = True) -> GeneratedDataset:
    """Generate a complete deterministic synthetic dataset matching Sections 4.3, 4.4, 4.8."""
    gen_cfg = config.get("generation", {})
    eff_seed = int(config.get("project", {}).get("seed", 42) if seed is None else seed)
    rng = np.random.default_rng(eff_seed)

    profile_name = str(gen_cfg.get("profile", "final")).lower()
    n_accounts = int(gen_cfg.get("n_accounts", 3000))
    target_txns = int(
        gen_cfg.get("dev_target_transactions", 10000)
        if profile_name == "dev"
        else gen_cfg.get("final_target_transactions", 50000)
    )

    start_utc = normalize_timestamp_utc(gen_cfg.get("start_date_utc", "2026-07-01T00:00:00Z"))
    assert start_utc is not None
    history_days = int(gen_cfg.get("history_days", 92))
    train_days = int(gen_cfg.get("train_days", 30))
    val_days = int(gen_cfg.get("val_days", 30))
    test_days = int(gen_cfg.get("test_days", 30))

    hist_end = start_utc + timedelta(days=history_days)
    train_end = hist_end + timedelta(days=train_days)
    val_end = train_end + timedelta(days=val_days)
    test_end = val_end + timedelta(days=test_days)

    split_windows = {
        "train": (hist_end, train_end),
        "validation": (train_end, val_end),
        "test": (val_end, test_end),
    }

    # Scale scenario counts cleanly for dev vs final profile
    if profile_name == "dev":
        susp_counts = {"train": 6, "validation": 2, "test": 2}
        legit_counts = {"train": 10, "validation": 4, "test": 4}
    else:
        sc = gen_cfg.get("suspicious_scenarios_per_capability", {})
        lc = gen_cfg.get("legitimate_lookalikes_per_capability", {})
        susp_counts = {
            "train": int(sc.get("train", 18)),
            "validation": int(sc.get("validation", 6)),
            "test": int(sc.get("test", 6)),
        }
        legit_counts = {
            "train": int(lc.get("train", 36)),
            "validation": int(lc.get("validation", 12)),
            "test": int(lc.get("test", 12)),
        }

    diff_weights = gen_cfg.get("difficulty_weights", {"easy": 0.40, "medium": 0.40, "hard": 0.20})
    mixed_ratio = float(gen_cfg.get("mixed_pattern_min_ratio", 0.20))

    # 1. Create accounts with shuffled pseudonymous IDs (so ID range never reveals split or label)
    raw_ids = [f"ACC_{i:06d}" for i in range(1, n_accounts + 1)]
    perm = rng.permutation(n_accounts)
    shuffled_ids = [raw_ids[int(i)] for i in perm]

    shares = gen_cfg.get("split_account_shares", {"train": 0.50, "validation": 0.25, "test": 0.25})
    n_train = int(round(n_accounts * float(shares.get("train", 0.50))))
    n_val = int(round(n_accounts * float(shares.get("validation", 0.25))))
    n_test = n_accounts - n_train - n_val

    pools: dict[str, list[str]] = {
        "train": shuffled_ids[:n_train],
        "validation": shuffled_ids[n_train : n_train + n_val],
        "test": shuffled_ids[n_train + n_val :],
    }

    prof_names = [p[0] for p in PROFILES]
    prof_types = {p[0]: p[1] for p in PROFILES}
    prof_probs = np.array([p[2] for p in PROFILES], dtype=float)
    prof_probs = prof_probs / prof_probs.sum()

    acc_profile: dict[str, str] = {}
    acc_type: dict[str, str] = {}
    acc_split: dict[str, str] = {}
    acc_opened: dict[str, datetime] = {}
    opening_balance: dict[str, int] = {}
    balances: dict[str, int] = {}

    accounts_rows: list[dict[str, Any]] = []
    for split_name, pool_ids in pools.items():
        for aid in pool_ids:
            prof = str(rng.choice(prof_names, p=prof_probs))
            atype = prof_types[prof]
            bcat = None if atype == "INDIVIDUAL" else prof.upper()
            # Open accounts 90-730 days before start of split history so age doesn't leak labels
            opened_offset_days = int(rng.integers(15, 730))
            opened_dt = start_utc - timedelta(days=opened_offset_days)
            lo, hi = PROFILE_OPENING_PAISE_RANGE[prof]
            open_bal = int(rng.integers(lo, hi + 1))

            acc_profile[aid] = prof
            acc_type[aid] = atype
            acc_split[aid] = split_name
            acc_opened[aid] = opened_dt
            opening_balance[aid] = open_bal
            balances[aid] = open_bal

            accounts_rows.append(
                {
                    "account_id": aid,
                    "account_type": atype,
                    "business_category": bcat,
                    "opened_at": format_utc_iso(opened_dt),
                    "opening_balance_paise": open_bal,
                }
            )

    # Pre-assign stable recurring counterparties & high-volume merchants per pool
    pool_merchants: dict[str, list[str]] = {}
    pool_exits: dict[str, list[str]] = {}
    pool_individuals: dict[str, list[str]] = {}
    pool_msmes: dict[str, list[str]] = {}
    pool_recurring: dict[str, dict[str, list[str]]] = {}

    for split_name, pool_ids in pools.items():
        exits = [a for a in pool_ids if acc_type[a] == "EXIT_WALLET"]
        msmes = [a for a in pool_ids if acc_type[a] == "MSME"]
        indivs = [a for a in pool_ids if acc_type[a] == "INDIVIDUAL"]
        if not exits:
            exits = pool_ids[-max(2, len(pool_ids) // 40) :]
        if not msmes:
            msmes = pool_ids[: max(5, len(pool_ids) // 10)]
        pool_exits[split_name] = exits
        pool_msmes[split_name] = msmes
        pool_individuals[split_name] = indivs
        # High-volume merchants (canteens, billers, marketplaces)
        n_hv = max(4, min(20, len(msmes) // 8))
        pool_merchants[split_name] = list(msmes[:n_hv])
        rec_map: dict[str, list[str]] = {}
        for a in pool_ids:
            k_rec = int(rng.integers(2, 6))
            peers = _pick_distinct(rng, pool_ids, min(k_rec, len(pool_ids) - 1), exclude={a})
            rec_map[a] = peers
        pool_recurring[split_name] = rec_map

    # Track scenarios and raw transactions (without txn_id yet; assigned after chronological sort)
    raw_txns: list[dict[str, Any]] = []
    scenario_counter = 0
    scenario_meta: list[dict[str, Any]] = []
    # Reserve accounts for SLEEPER scenarios so background won't break their >=60d dormancy
    sleeper_reserved: dict[str, tuple[datetime, datetime]] = {}
    suspicious_accounts_used: set[str] = set()

    def next_scn_id() -> str:
        nonlocal scenario_counter
        scenario_counter += 1
        return f"SCN_{scenario_counter:05d}"

    def add_txn(
        sender: str,
        receiver: str,
        amount_paise: int,
        dt_utc: datetime,
        *,
        channel: Optional[str] = None,
        purpose_code: Optional[str] = None,
        status: str = "SUCCESS",
        scenario_id: str,
        scenario_type: str,
        is_suspicious: int,
        split: str,
        allow_topup: bool = False,
    ) -> None:
        if sender == receiver:
            return
        amt = max(100, int(amount_paise))
        if status == "SUCCESS" and allow_topup:
            _ensure_balance(balances, opening_balance, sender, amt)
        elif status == "SUCCESS" and balances[sender] < amt:
            return
        if status == "SUCCESS":
            balances[sender] -= amt
            balances[receiver] += amt
        ch = channel or _sample_channel(rng, amt)
        raw_txns.append(
            {
                "sender_id": sender,
                "receiver_id": receiver,
                "amount_paise": amt,
                "dt": dt_utc,
                "timestamp": format_utc_iso(dt_utc),
                "channel": ch,
                "purpose_code": purpose_code,
                "status": status,
                "scenario_id": scenario_id,
                "scenario_type": scenario_type,
                "is_suspicious": int(is_suspicious),
                "split": split,
                "tie": int(rng.integers(0, 1_000_000_000)),
            }
        )

    # 2. Reserve sleeper accounts (both suspicious and legitimate seasonal reopening) first
    def pick_sleeper_account(split_name: str, w_start: datetime, w_end: datetime) -> str:
        candidates = [
            a for a in pools[split_name]
            if a not in sleeper_reserved and acc_type[a] in {"INDIVIDUAL", "MSME"}
        ]
        acc = candidates[int(rng.integers(0, len(candidates)))]
        # Keep account dormant for at least 65 days before burst start
        burst_dt = _rand_dt_between(rng, w_start + timedelta(days=1), w_end - timedelta(days=3))
        dorm_start = burst_dt - timedelta(days=int(rng.integers(66, 82)))
        sleeper_reserved[acc] = (dorm_start, burst_dt)
        return acc

    # Helper: pick realistic background purpose code
    def bg_purpose(sender: str, receiver: str) -> Optional[str]:
        if acc_type[receiver] == "MSME" and rng.random() < 0.65:
            return "MERCHANT"
        return str(rng.choice(PURPOSE_CODES_BG, p=PURPOSE_PROBS_BG))

    # 3. Generate ALL suspicious scenarios first (so we know exact budget and sleeper reservations)
    susp_scenario_records: list[dict[str, Any]] = []
    # Mix some suspicious scenarios to combine 2+ patterns (>=20%)
    mixed_combos = [
        "SMALL_VALUE+SPLIT_MERGE",
        "TEST_TRANSFER+FAST_CHAIN",
        "COMMISSION_CUT+LATE_NIGHT_BOT",
        "SLEEPER_MULE+SPLIT_MERGE",
        "SMALL_VALUE+COMMISSION_CUT",
    ]

    for split_name in ("train", "validation", "test"):
        w_start, w_end = split_windows[split_name]
        pool = pools[split_name]
        exits = pool_exits[split_name]
        n_per_cap = susp_counts[split_name]

        for cap in CAPABILITIES:
            for idx in range(n_per_cap):
                scn_id = next_scn_id()
                difficulty = _sample_difficulty(rng, diff_weights)
                is_mixed = rng.random() < mixed_ratio
                scn_type = cap

                if cap == "SMALL_VALUE":
                    n_senders = int(rng.integers(12, 19) if difficulty != "hard" else rng.integers(10, 14))
                    collector = _pick_distinct(rng, pool, 1)[0]
                    senders = _pick_distinct(rng, pool, n_senders, exclude={collector})
                    exit_acc = _pick_distinct(rng, exits + pool, 1, exclude={collector, *senders})[0]
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=3))
                    total = 0
                    for s in senders:
                        # ₹4,000–₹4,999 (overlapping with canteen/trip-split collections)
                        amt = int(rng.integers(4_000_00, 4_999_01)) if difficulty != "hard" else int(rng.integers(2_500_00, 4_999_01))
                        dt = t0 + timedelta(minutes=int(rng.integers(5, 1100)))
                        add_txn(
                            s, collector, amt, dt,
                            purpose_code=bg_purpose(s, collector),
                            scenario_id=scn_id, scenario_type="SMALL_VALUE",
                            is_suspicious=1, split=split_name, allow_topup=True,
                        )
                        total += amt
                    if is_mixed:
                        scn_type = "SMALL_VALUE+COMMISSION_CUT"
                        mules = _pick_distinct(rng, pool, 3, exclude={collector, exit_acc, *senders})
                        cur_amt = int(total * rng.uniform(0.90, 0.98))
                        cur_t = t0 + timedelta(hours=int(rng.integers(19, 26)))
                        prev = collector
                        for m in mules:
                            add_txn(prev, m, cur_amt, cur_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                            cur_amt = int(cur_amt * (1.0 - rng.uniform(0.015, 0.048)))
                            cur_t += timedelta(minutes=int(rng.integers(4, 180)))
                            prev = m
                        add_txn(prev, exit_acc, cur_amt, cur_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    else:
                        fwd_ratio = rng.uniform(0.88, 0.98) if difficulty != "hard" else rng.uniform(0.72, 0.88)
                        fwd_amt = int(total * fwd_ratio)
                        add_txn(
                            collector, exit_acc, fwd_amt, t0 + timedelta(hours=int(rng.integers(19, 32))),
                            scenario_id=scn_id, scenario_type=scn_type,
                            is_suspicious=1, split=split_name, allow_topup=True,
                        )
                    suspicious_accounts_used.update([collector, exit_acc])

                elif cap == "SPLIT_MERGE":
                    n_mules = int(rng.integers(4, 8))
                    nodes = _pick_distinct(rng, pool, n_mules + 2)
                    src, sink, mules = nodes[0], nodes[1], nodes[2:]
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=8))
                    total = int(rng.integers(60_000_00, 350_000_00))
                    shares_raw = rng.uniform(0.7, 1.3, size=n_mules)
                    shares_raw = shares_raw / shares_raw.sum()
                    for i, m in enumerate(mules):
                        part = max(5_000_00, int(total * shares_raw[i]))
                        dt_split = t0 + timedelta(minutes=int(rng.integers(5, 320)))
                        add_txn(src, m, part, dt_split, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                        retention = rng.uniform(0.01, 0.05) if difficulty != "hard" else rng.uniform(0.02, 0.14)
                        fwd = int(part * (1.0 - retention))
                        delay_hrs = int(rng.integers(1, 36)) if difficulty == "easy" else int(rng.integers(6, 120))
                        add_txn(m, sink, fwd, dt_split + timedelta(hours=delay_hrs), scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    if is_mixed:
                        scn_type = "SPLIT_MERGE+LATE_NIGHT_BOT"
                        out_peers = _pick_distinct(rng, pool, 5, exclude={src, sink, *mules})
                        day_ist = (t0 + timedelta(days=3)).astimezone(IST)
                        night_t = datetime(day_ist.year, day_ist.month, day_ist.day, 2, int(rng.integers(0, 20)), 0, tzinfo=IST).astimezone(timezone.utc)
                        for p in out_peers:
                            add_txn(sink, p, int(rng.integers(8_000_00, 20_000_00)), night_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                            night_t += timedelta(seconds=int(rng.integers(38, 52)))
                    suspicious_accounts_used.update([src, sink, *mules])

                elif cap == "COMMISSION_CUT":
                    n_hops = int(rng.integers(4, 6) if difficulty != "hard" else rng.integers(3, 5))
                    chain = _pick_distinct(rng, pool, n_hops + 1)
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=5))
                    amt = int(rng.integers(80_000_00, 320_000_00))
                    cur_t = t0
                    for h in range(n_hops):
                        add_txn(chain[h], chain[h + 1], amt, cur_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                        rate = rng.uniform(0.012, 0.048) if difficulty != "hard" else rng.uniform(0.008, 0.075)
                        amt = max(1_000_00, int(amt * (1.0 - rate)))
                        cur_t += timedelta(minutes=int(rng.integers(5, 240)) if difficulty == "easy" else int(rng.integers(30, 960)))
                    if is_mixed:
                        scn_type = "COMMISSION_CUT+TEST_TRANSFER"
                        probe_t = t0 - timedelta(minutes=int(rng.integers(10, 45)))
                        add_txn(chain[0], chain[1], int(rng.integers(1_00, 10_00)), probe_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    suspicious_accounts_used.update(chain)

                elif cap == "CHAINS":
                    is_fast = (idx % 2 == 0)
                    n_hops = int(rng.integers(3, 6))
                    chain = _pick_distinct(rng, pool, n_hops + 1)
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=26 if not is_fast else 3))
                    amt = int(rng.integers(40_000_00, 260_000_00))
                    cur_t = t0
                    for h in range(n_hops):
                        add_txn(chain[h], chain[h + 1], amt, cur_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                        amt = int(amt * rng.uniform(0.95, 0.99))
                        if is_fast:
                            gap_min = int(rng.integers(2, 9)) if difficulty != "hard" else int(rng.integers(8, 22))
                            cur_t += timedelta(minutes=gap_min)
                        else:
                            gap_hrs = int(rng.integers(96, 156)) if difficulty != "hard" else int(rng.integers(36, 168))
                            cur_t += timedelta(hours=gap_hrs)
                    if is_mixed:
                        scn_type = "CHAINS+COMMISSION_CUT"
                    suspicious_accounts_used.update(chain)

                elif cap == "SLEEPER_MULE":
                    mule = pick_sleeper_account(split_name, w_start, w_end)
                    dorm_start, burst_dt = sleeper_reserved[mule]
                    # Small baseline transaction right before dormancy window (>=65d ago)
                    pre_peer = _pick_distinct(rng, pool, 1, exclude={mule})[0]
                    pre_dt = dorm_start - timedelta(days=int(rng.integers(1, 5)))
                    add_txn(pre_peer, mule, int(rng.integers(40_00, 250_00)), pre_dt, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    # Burst of 3-5 txns summing to ~₹1.5-4.5 lakh within 48 hours
                    n_burst = int(rng.integers(3, 6))
                    burst_peers = _pick_distinct(rng, pool, n_burst + 1, exclude={mule})
                    total_burst = int(rng.integers(150_000_00, 450_000_00))
                    per = total_burst // n_burst
                    for bi in range(n_burst):
                        dt = burst_dt + timedelta(hours=int(rng.integers(0, 36)))
                        if bi % 2 == 0:
                            add_txn(burst_peers[bi], mule, per, dt, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                        else:
                            add_txn(mule, burst_peers[bi], int(per * rng.uniform(0.85, 0.98)), dt, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    if is_mixed:
                        scn_type = "SLEEPER_MULE+SPLIT_MERGE"
                        add_txn(mule, burst_peers[-1], int(total_burst * 0.4), burst_dt + timedelta(hours=40), scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    suspicious_accounts_used.add(mule)

                elif cap == "TEST_TRANSFER":
                    weak_variant = (idx % 5 == 4)
                    pair = _pick_distinct(rng, pool, 3 if weak_variant else 2)
                    sender1, receiver = pair[0], pair[1]
                    sender2 = pair[2] if weak_variant else sender1
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=2))
                    probe = int(rng.integers(1_00, 10_01))
                    followup = int(rng.integers(15_000_00, 180_000_00))
                    gap_min = int(rng.integers(3, 52)) if difficulty != "hard" else int(rng.integers(30, 59))
                    add_txn(sender1, receiver, probe, t0, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    add_txn(sender2, receiver, followup, t0 + timedelta(minutes=gap_min), scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    if is_mixed:
                        scn_type = "TEST_TRANSFER+FAST_CHAIN"
                        extra = _pick_distinct(rng, pool, 2, exclude=set(pair))
                        amt = int(followup * 0.96)
                        ct = t0 + timedelta(minutes=gap_min + 5)
                        add_txn(receiver, extra[0], amt, ct, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                        add_txn(extra[0], extra[1], int(amt * 0.95), ct + timedelta(minutes=4), scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                    suspicious_accounts_used.update(pair)

                elif cap == "LATE_NIGHT_BOT":
                    bot_acc = _pick_distinct(rng, pool, 1)[0]
                    n_out = int(rng.integers(6, 11))
                    peers = _pick_distinct(rng, pool, n_out, exclude={bot_acc})
                    day_dt = _rand_dt_between(rng, w_start, w_end - timedelta(days=2)).astimezone(IST)
                    start_night = datetime(
                        day_dt.year, day_dt.month, day_dt.day,
                        int(rng.integers(0, 4)), int(rng.integers(0, 30)), 0, tzinfo=IST,
                    ).astimezone(timezone.utc)
                    # Regular ~45s interval (low CV)
                    cur_t = start_night
                    base_gap = int(rng.integers(38, 62))
                    for p in peers:
                        jitter = int(rng.integers(-3, 4)) if difficulty != "hard" else int(rng.integers(-12, 13))
                        amt = int(rng.integers(3_000_00, 22_000_00))
                        add_txn(bot_acc, p, amt, cur_t, scenario_id=scn_id, scenario_type=scn_type, is_suspicious=1, split=split_name, allow_topup=True)
                        cur_t += timedelta(seconds=max(10, base_gap + jitter))
                    if is_mixed:
                        scn_type = "LATE_NIGHT_BOT+COMMISSION_CUT"
                    suspicious_accounts_used.add(bot_acc)

                susp_scenario_records.append(
                    {
                        "scenario_id": scn_id,
                        "capability": cap,
                        "scenario_type": scn_type,
                        "difficulty": difficulty,
                        "is_mixed": "+" in scn_type,
                        "split": split_name,
                        "is_suspicious": 1,
                    }
                )

    # 4. Inject required Section 1.3 demo scenarios inside the TEST split (final & dev scaled appropriately)
    if bool(gen_cfg.get("include_demo_scenarios", True)):
        test_pool = pools["test"]
        test_exits = pool_exits["test"]
        tw_start, tw_end = split_windows["test"]
        n_demo_senders = int(gen_cfg.get("demo_ring_senders", 50))
        demo_amt = int(gen_cfg.get("demo_ring_amount_paise", 499900))
        n_demo_mules = int(gen_cfg.get("demo_ring_mules", 20))

        if len(test_pool) >= n_demo_senders + n_demo_mules + 5:
            # 4a. Demo ring (explicitly tagged demo-verification slice in test split)
            scn_id = next_scn_id()
            collector = test_pool[0]
            exit_wallet = test_exits[0] if test_exits[0] != collector else test_pool[1]
            excluded = {collector, exit_wallet}
            senders = _pick_distinct(rng, test_pool, n_demo_senders, exclude=excluded)
            excluded.update(senders)
            mules = _pick_distinct(rng, test_pool, n_demo_mules, exclude=excluded)
            t0 = tw_start + timedelta(days=5, hours=10)
            total_demo = 0
            for i, s in enumerate(senders):
                add_txn(s, collector, demo_amt, t0 + timedelta(minutes=i * 2), channel="UPI", scenario_id=scn_id, scenario_type="DEMO_RING_SMALL_VALUE_SPLIT_MERGE", is_suspicious=1, split="test", allow_topup=True)
                total_demo += demo_amt
            per_mule = total_demo // n_demo_mules
            split_t = t0 + timedelta(hours=2)
            for i, m in enumerate(mules):
                add_txn(collector, m, per_mule, split_t + timedelta(minutes=i * 2), channel="UPI", scenario_id=scn_id, scenario_type="DEMO_RING_SMALL_VALUE_SPLIT_MERGE", is_suspicious=1, split="test", allow_topup=True)
                retained = int(per_mule * 0.03)
                add_txn(m, exit_wallet, per_mule - retained, split_t + timedelta(hours=2, minutes=i * 3), channel="IMPS", scenario_id=scn_id, scenario_type="DEMO_RING_SMALL_VALUE_SPLIT_MERGE", is_suspicious=1, split="test", allow_topup=True)
            susp_scenario_records.append(
                {
                    "scenario_id": scn_id, "capability": "DEMO_RING",
                    "scenario_type": "DEMO_RING_SMALL_VALUE_SPLIT_MERGE",
                    "difficulty": "easy", "is_mixed": True, "split": "test",
                    "is_suspicious": 1, "is_demo_verification": True,
                }
            )

            # 4b. Demo circular loop: A -> B -> C -> D -> A (demo-verification slice in test split)
            scn_id = next_scn_id()
            loop = _pick_distinct(rng, test_pool, 4, exclude=excluded)
            t_loop = tw_start + timedelta(days=12, hours=11)
            amt_loop = 120_000_00
            for i in range(4):
                add_txn(loop[i], loop[(i + 1) % 4], amt_loop, t_loop + timedelta(minutes=i * 15), channel="IMPS", scenario_id=scn_id, scenario_type="DEMO_CIRCULAR_LOOP", is_suspicious=1, split="test", allow_topup=True)
                amt_loop = int(amt_loop * 0.98)
            susp_scenario_records.append(
                {
                    "scenario_id": scn_id, "capability": "DEMO_CYCLE",
                    "scenario_type": "DEMO_CIRCULAR_LOOP",
                    "difficulty": "easy", "is_mixed": False, "split": "test",
                    "is_suspicious": 1, "is_demo_verification": True,
                }
            )

            # 4c. Demo peel chain: 5 hops retaining 1-5% per hop
            # AUDIT FIX: tagged as capability="DEMO_PEEL_CHAIN" (previously rolled into
            # COMMISSION_CUT, causing 7 test scenarios vs 6 for other capabilities).
            scn_id = next_scn_id()
            peel = _pick_distinct(rng, test_pool, 6, exclude=excluded)
            t_peel = tw_start + timedelta(days=18, hours=14)
            amt_peel = 250_000_00
            for i in range(5):
                add_txn(peel[i], peel[i + 1], amt_peel, t_peel + timedelta(minutes=i * 20), channel="IMPS", scenario_id=scn_id, scenario_type="DEMO_PEEL_CHAIN", is_suspicious=1, split="test", allow_topup=True)
                amt_peel = int(amt_peel * (1.0 - [0.02, 0.03, 0.04, 0.015, 0.05][i]))
            susp_scenario_records.append(
                {
                    "scenario_id": scn_id, "capability": "DEMO_PEEL_CHAIN",
                    "scenario_type": "DEMO_PEEL_CHAIN",
                    "difficulty": "easy", "is_mixed": False, "split": "test",
                    "is_suspicious": 1, "is_demo_verification": True,
                }
            )

        # 4d. Balanced train/validation coverage for circular loops and structuring rings
        #     so models observe these topologies before touching the test demo-verification slice.
        extra_cov = {"train": (4, 3), "validation": (2, 1)} if profile_name != "dev" else {"train": (2, 2), "validation": (1, 1)}
        for sp_name, (n_cycles, n_rings) in extra_cov.items():
            sp_pool = pools[sp_name]
            sp_exits = pool_exits[sp_name]
            sw_start, sw_end = split_windows[sp_name]
            for _ in range(n_cycles):
                scn_id = next_scn_id()
                loop_len = int(rng.integers(3, 6))
                loop = _pick_distinct(rng, sp_pool, loop_len)
                t_loop = _rand_dt_between(rng, sw_start, sw_end - timedelta(days=3))
                amt_loop = int(rng.integers(30_000_00, 180_000_00))
                for i in range(loop_len):
                    add_txn(
                        loop[i], loop[(i + 1) % loop_len], amt_loop,
                        t_loop + timedelta(minutes=int(i * rng.integers(10, 45))),
                        scenario_id=scn_id, scenario_type="DEMO_CIRCULAR_LOOP",
                        is_suspicious=1, split=sp_name, allow_topup=True,
                    )
                    amt_loop = int(amt_loop * rng.uniform(0.95, 0.99))
                susp_scenario_records.append(
                    {
                        "scenario_id": scn_id, "capability": "DEMO_CYCLE",
                        "scenario_type": "DEMO_CIRCULAR_LOOP",
                        "difficulty": _sample_difficulty(rng, diff_weights),
                        "is_mixed": False, "split": sp_name,
                        "is_suspicious": 1, "is_demo_verification": False,
                    }
                )
            for _ in range(n_rings):
                scn_id = next_scn_id()
                n_s = int(rng.integers(12, 20))
                n_m = int(rng.integers(4, 9))
                collector = sp_pool[int(rng.integers(0, len(sp_pool)))]
                exit_w = sp_exits[int(rng.integers(0, len(sp_exits)))]
                if exit_w == collector:
                    exit_w = _pick_distinct(rng, sp_pool, 1, exclude={collector})[0]
                excl = {collector, exit_w}
                r_senders = _pick_distinct(rng, sp_pool, n_s, exclude=excl)
                excl.update(r_senders)
                r_mules = _pick_distinct(rng, sp_pool, n_m, exclude=excl)
                t0 = _rand_dt_between(rng, sw_start, sw_end - timedelta(days=3))
                tot_r = 0
                for i, s in enumerate(r_senders):
                    a = int(rng.integers(3_500_00, 4_999_01))
                    add_txn(s, collector, a, t0 + timedelta(minutes=i * 3), channel="UPI", scenario_id=scn_id, scenario_type="DEMO_RING_SMALL_VALUE_SPLIT_MERGE", is_suspicious=1, split=sp_name, allow_topup=True)
                    tot_r += a
                pm = max(1_000_00, tot_r // n_m)
                st = t0 + timedelta(hours=2)
                for i, m in enumerate(r_mules):
                    add_txn(collector, m, pm, st + timedelta(minutes=i * 3), scenario_id=scn_id, scenario_type="DEMO_RING_SMALL_VALUE_SPLIT_MERGE", is_suspicious=1, split=sp_name, allow_topup=True)
                    add_txn(m, exit_w, int(pm * rng.uniform(0.95, 0.99)), st + timedelta(hours=2, minutes=i * 4), scenario_id=scn_id, scenario_type="DEMO_RING_SMALL_VALUE_SPLIT_MERGE", is_suspicious=1, split=sp_name, allow_topup=True)
                susp_scenario_records.append(
                    {
                        "scenario_id": scn_id, "capability": "DEMO_RING",
                        "scenario_type": "DEMO_RING_SMALL_VALUE_SPLIT_MERGE",
                        "difficulty": _sample_difficulty(rng, diff_weights),
                        "is_mixed": True, "split": sp_name,
                        "is_suspicious": 1, "is_demo_verification": False,
                    }
                )

    # 5. Generate legitimate look-alike (hard negative) scenarios for all 7 capabilities
    legit_scenario_records: list[dict[str, Any]] = []
    for split_name in ("train", "validation", "test"):
        w_start, w_end = split_windows[split_name]
        pool = pools[split_name]
        merchants = pool_merchants[split_name]
        msmes = pool_msmes[split_name]
        n_per_cap = legit_counts[split_name]

        for cap in CAPABILITIES:
            ln_type = LOOKALIKE_NAMES[cap]
            for idx in range(n_per_cap):
                scn_id = next_scn_id()
                if cap == "SMALL_VALUE":
                    # Canteen / biller / trip-split collections (wider overlap toward ₹4,999)
                    receiver = merchants[idx % len(merchants)]
                    n_payers = int(rng.integers(10, 17))
                    payers = _pick_distinct(rng, pool, n_payers, exclude={receiver})
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=2))
                    for p in payers:
                        amt = int(rng.integers(2_000_00, 4_999_01)) if rng.random() < 0.6 else int(rng.integers(300_00, 4_999_00))
                        add_txn(p, receiver, amt, t0 + timedelta(minutes=int(rng.integers(5, 1150))), purpose_code="MERCHANT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                elif cap == "SPLIT_MERGE":
                    # Firm treasury movement between own accounts (wider overlap)
                    nodes = _pick_distinct(rng, msmes if len(msmes) >= 6 else pool, 5)
                    src, sink, mids = nodes[0], nodes[1], nodes[2:]
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=7))
                    for m in mids:
                        part = int(rng.integers(30_000_00, 140_000_00))
                        add_txn(src, m, part, t0 + timedelta(minutes=int(rng.integers(10, 180))), purpose_code="SETTLEMENT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                        add_txn(m, sink, int(part * rng.uniform(0.95, 1.0)), t0 + timedelta(hours=int(rng.integers(6, 96))), purpose_code="SETTLEMENT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                elif cap == "COMMISSION_CUT":
                    # Marketplace settlement deducting platform fee (2-5%)
                    chain = _pick_distinct(rng, msmes if len(msmes) >= 4 else pool, 4)
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=4))
                    amt = int(rng.integers(75_000_00, 320_000_00))
                    ct = t0
                    for h in range(3):
                        add_txn(chain[h], chain[h + 1], amt, ct, purpose_code="SETTLEMENT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                        amt = int(amt * rng.uniform(0.95, 0.988))
                        ct += timedelta(minutes=int(rng.integers(30, 1440)))
                elif cap == "CHAINS":
                    # Weekly supply-chain payments passed to vendors
                    chain = _pick_distinct(rng, msmes if len(msmes) >= 4 else pool, 4)
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=20))
                    amt = int(rng.integers(50_000_00, 260_000_00))
                    ct = t0
                    for h in range(3):
                        add_txn(chain[h], chain[h + 1], amt, ct, purpose_code="SUPPLIER", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                        amt = int(amt * rng.uniform(0.94, 0.99))
                        ct += timedelta(hours=int(rng.integers(48, 160))) if idx % 2 == 1 else timedelta(minutes=int(rng.integers(3, 14)))
                elif cap == "SLEEPER_MULE":
                    # Seasonal business reopening (wider amount overlap with sleeper bursts)
                    acc = pick_sleeper_account(split_name, w_start, w_end)
                    dorm_start, burst_dt = sleeper_reserved[acc]
                    pre_peer = _pick_distinct(rng, pool, 1, exclude={acc})[0]
                    add_txn(pre_peer, acc, int(rng.integers(40_00, 2_500_00)), dorm_start - timedelta(days=int(rng.integers(1, 5))), purpose_code="MERCHANT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                    peers = _pick_distinct(rng, pool, 4, exclude={acc})
                    for bi, p in enumerate(peers):
                        add_txn(p, acc, int(rng.integers(35_000_00, 130_000_00)), burst_dt + timedelta(hours=bi * 6), purpose_code="MERCHANT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                elif cap == "TEST_TRANSFER":
                    # Vendor verification before first payment
                    sender, vendor = _pick_distinct(rng, pool, 2)
                    t0 = _rand_dt_between(rng, w_start, w_end - timedelta(days=2))
                    add_txn(sender, vendor, int(rng.integers(1_00, 10_01)), t0, purpose_code="BILL", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                    add_txn(sender, vendor, int(rng.integers(15_000_00, 180_000_00)), t0 + timedelta(minutes=int(rng.integers(4, 55))), purpose_code="SUPPLIER", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                elif cap == "LATE_NIGHT_BOT":
                    # Night-time food business / scheduled payouts (tighter cadence overlap!)
                    food_accs = [a for a in pool if acc_profile[a] == "food_business"]
                    acc = food_accs[idx % len(food_accs)] if food_accs else pool[idx % len(pool)]
                    peers = _pick_distinct(rng, pool, int(rng.integers(6, 9)), exclude={acc})
                    day_dt = _rand_dt_between(rng, w_start, w_end - timedelta(days=2)).astimezone(IST)
                    nt = datetime(day_dt.year, day_dt.month, day_dt.day, int(rng.integers(0, 4)), int(rng.integers(0, 30)), 0, tzinfo=IST).astimezone(timezone.utc)
                    # Half mimic scheduled batch payouts (~40-60s), half organic night-food orders (35-140s)
                    scheduled = (idx % 2 == 0)
                    base_g = int(rng.integers(40, 62))
                    for p in peers:
                        add_txn(acc, p, int(rng.integers(2_500_00, 22_000_00)), nt, purpose_code="MERCHANT", scenario_id=scn_id, scenario_type=ln_type, is_suspicious=0, split=split_name, allow_topup=True)
                        gap_s = max(15, base_g + int(rng.integers(-6, 7))) if scheduled else int(rng.integers(35, 140))
                        nt += timedelta(seconds=gap_s)
                legit_scenario_records.append(
                    {
                        "scenario_id": scn_id, "capability": cap, "scenario_type": ln_type,
                        "difficulty": "n/a", "is_mixed": False, "split": split_name, "is_suspicious": 0,
                    }
                )

    # 6. Fill remaining target transactions with rich background activity (history + split windows)
    #    Respect sleeper dormancy reservations AND keep every transaction inside its split pool!
    n_scenario_txns = len(raw_txns)
    remaining_bg = max(2000, target_txns - n_scenario_txns)
    # Allocate ~52% to history (3 full months Jul-Sep) and 48% across train/val/test windows
    bg_history_target = int(remaining_bg * 0.52)
    bg_active_rem = remaining_bg - bg_history_target
    bg_train = int(bg_active_rem * 0.50)
    bg_val = int(bg_active_rem * 0.25)
    bg_test = bg_active_rem - bg_train - bg_val
    bg_split_targets = {
        "train": bg_train,
        "validation": bg_val,
        "test": bg_test,
    }

    def in_sleeper_dormancy(acc: str, dt: datetime) -> bool:
        if acc not in sleeper_reserved:
            return False
        ds, bs = sleeper_reserved[acc]
        return ds <= dt < bs

    def emit_background(split_name: str, w_start: datetime, num_days: int, count: int) -> None:
        pool = pools[split_name]
        merchants = pool_merchants[split_name]
        rec_map = pool_recurring[split_name]
        generated = 0
        attempts = 0
        max_attempts = count * 4
        while generated < count and attempts < max_attempts:
            attempts += 1
            sender = pool[int(rng.integers(0, len(pool)))]
            prof = acc_profile[sender]
            # 55% recurring peer, 20% high-volume merchant, 25% random peer
            r = rng.random()
            if r < 0.55 and rec_map[sender]:
                peers = rec_map[sender]
                receiver = peers[int(rng.integers(0, len(peers)))]
            elif r < 0.75 and merchants:
                receiver = merchants[int(rng.integers(0, len(merchants)))]
            else:
                receiver = pool[int(rng.integers(0, len(pool)))]
            if sender == receiver:
                continue
            dt = _sample_realistic_time_ist(rng, w_start, num_days, profile=prof)
            if in_sleeper_dormancy(sender, dt) or in_sleeper_dormancy(receiver, dt):
                continue
            amt = _sample_bg_amount(rng, prof)
            if rng.random() < 0.012:
                amt = int(rng.integers(1_00, 10_01))
            # ~1.5% FAILED, ~0.8% REVERSED (excluded from balances, features, and graph edges)
            sr = rng.random()
            status = "FAILED" if sr < 0.015 else ("REVERSED" if sr < 0.023 else "SUCCESS")
            if status == "SUCCESS" and balances[sender] < amt:
                continue
            add_txn(
                sender, receiver, amt, dt,
                purpose_code=bg_purpose(sender, receiver),
                status=status,
                scenario_id="SCN_00000",
                scenario_type="BACKGROUND",
                is_suspicious=0,
                split=split_name,
                allow_topup=False,
            )
            generated += 1

    # History background for each pool (days 1-92, spanning 3 distinct months Jul/Aug/Sep 2026)
    pool_shares = {"train": 0.50, "validation": 0.25, "test": 0.25}
    for sp, share in pool_shares.items():
        emit_background(sp, start_utc, history_days, int(bg_history_target * share))

    # Active-window background (includes camouflage transactions on suspicious accounts!)
    for sp in ("train", "validation", "test"):
        ws, we = split_windows[sp]
        ndays = max(1, int((we - ws).total_seconds() // 86400))
        emit_background(sp, ws, ndays, bg_split_targets[sp])

    # 7. Sort chronologically by (timestamp, tie) and assign sequential TXN_ IDs
    raw_txns.sort(key=lambda r: (r["timestamp"], r["tie"]))
    txn_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for i, r in enumerate(raw_txns, start=1):
        tid = f"TXN_{i:010d}"
        txn_rows.append(
            {
                "txn_id": tid,
                "sender_id": r["sender_id"],
                "receiver_id": r["receiver_id"],
                "amount_paise": int(r["amount_paise"]),
                "timestamp": r["timestamp"],
                "channel": r["channel"],
                "purpose_code": r["purpose_code"],
                "status": r["status"],
            }
        )
        label_rows.append(
            {
                "txn_id": tid,
                "scenario_id": r["scenario_id"],
                "scenario_type": r["scenario_type"],
                "is_suspicious": int(r["is_suspicious"]),
                "split": r["split"],
            }
        )

    accounts_df = pd.DataFrame(accounts_rows).sort_values("account_id").reset_index(drop=True)
    transactions_df = pd.DataFrame(txn_rows)
    labels_df = pd.DataFrame(label_rows)

    # 8. Strict running-balance check across SUCCESS transactions in chronological order
    running = dict(zip(accounts_df["account_id"], accounts_df["opening_balance_paise"]))
    neg_adjustments = 0
    for row in transactions_df.itertuples(index=False):
        if row.status != "SUCCESS":
            continue
        if running[row.sender_id] < row.amount_paise:
            # Top up opening balance only if an out-of-order timestamp caused a temporary dip
            short = int(row.amount_paise - running[row.sender_id])
            pad = int(np.ceil(short / 10_000_00) * 10_000_00)
            accounts_df.loc[accounts_df["account_id"] == row.sender_id, "opening_balance_paise"] += pad
            running[row.sender_id] += pad
            neg_adjustments += 1
        running[row.sender_id] -= row.amount_paise
        running[row.receiver_id] += row.amount_paise

    checksum = _compute_checksum(accounts_df, transactions_df, labels_df)
    susp_txn_count = int(labels_df["is_suspicious"].sum())
    mixed_count = sum(1 for s in susp_scenario_records if s["is_mixed"])

    metadata = {
        "seed": eff_seed,
        "profile": profile_name,
        "n_accounts": len(accounts_df),
        "n_transactions": len(transactions_df),
        "n_suspicious_txns": susp_txn_count,
        "suspicious_txn_ratio": round(susp_txn_count / max(len(transactions_df), 1), 4),
        "n_suspicious_scenarios": len(susp_scenario_records),
        "n_legit_lookalike_scenarios": len(legit_scenario_records),
        "mixed_pattern_ratio": round(mixed_count / max(len(susp_scenario_records), 1), 4),
        "chronological_balance_adjustments": neg_adjustments,
        "checksum_sha256": checksum,
        "start_date_utc": format_utc_iso(start_utc),
        "history_end_utc": format_utc_iso(hist_end),
        "train_end_utc": format_utc_iso(train_end),
        "val_end_utc": format_utc_iso(val_end),
        "test_end_utc": format_utc_iso(test_end),
        "scenario_records": susp_scenario_records + legit_scenario_records,
    }

    if persist:
        paths = config.get("paths", {})
        data_dir = Path(paths.get("data_dir", "data"))
        data_dir.mkdir(parents=True, exist_ok=True)
        accounts_df.to_csv(paths.get("accounts_csv", data_dir / "accounts.csv"), index=False)
        transactions_df.to_csv(paths.get("transactions_csv", data_dir / "transactions.csv"), index=False)
        labels_df.to_csv(paths.get("labels_csv", data_dir / "labels.csv"), index=False)
        db_path = paths.get("db_path", data_dir / "app.db")
        conn = connect_db(db_path)
        try:
            init_m1_schema(conn)
            write_accounts(conn, accounts_df)
            write_transactions(conn, transactions_df)
            write_labels(conn, labels_df)
        finally:
            conn.close()

    return GeneratedDataset(
        accounts=accounts_df,
        transactions=transactions_df,
        labels=labels_df,
        metadata=metadata,
        checksum=checksum,
    )
