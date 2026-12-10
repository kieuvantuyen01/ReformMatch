"""Auditable upper-bound accounting for requests without provider usage."""
from decimal import Decimal
from pathlib import Path
from .workflow import read, write
from src.equiceval.replay import digest


def close_bounds(study):
    study = Path(study)
    ledger = read(study/"budget.json")["requests"]
    entries = {}
    for key, row in ledger.items():
        if row["status"] != "settled":
            entries[key] = {"request_sha256": digest(row), "actual_usd": None, "lower_usd": "0",
                "upper_usd": row["reserved_usd"], "status": "bounded_unknown",
                "basis": "pre-dispatch conservative reservation; provider usage unavailable"}
    value = {"version": "fresh-cost-bounds-v1", "policy": "user_selected_cost_intervals", "requests": entries}
    write(study/"cost_bounds.json", value)
    return value


def status(study, ledger):
    study = Path(study)
    bounds = read(study/"cost_bounds.json") if (study/"cost_bounds.json").exists() else {"requests": {}}
    rows = ledger["requests"]
    lower = sum((Decimal(str(r.get("actual_usd", 0))) for r in rows.values()), Decimal(0))
    pending = {k: r for k, r in rows.items() if r["status"] != "settled"}
    valid = bounds.get("version") == "fresh-cost-bounds-v1" and bounds.get("policy") == "user_selected_cost_intervals"
    for key, row in pending.items():
        entry = bounds["requests"].get(key, {})
        valid = valid and entry.get("request_sha256") == digest(row) and entry.get("actual_usd") is None and entry.get("lower_usd") == "0" and entry.get("upper_usd") == row["reserved_usd"] and entry.get("status") == "bounded_unknown"
    reserved = sum((Decimal(str(r["reserved_usd"])) for r in pending.values()), Decimal(0))
    imported = read(study/"budget_history.json")["requests"] if (study/"budget_history.json").exists() else {}
    missing_history = [key for key, row in imported.items() if rows.get(key) != row]
    return {"reconciled": (not pending or bool(valid)) and not missing_history, "usage_complete": not pending,
        "history_preserved": not missing_history, "missing_or_changed_history_requests": missing_history,
        "accounting": "bounded_unknown" if pending else "observed_usage", "requests": len(rows),
        "unsettled_requests": list(pending), "charged_usd": float(lower), "reserved_unsettled_usd": float(reserved),
        "cost_lower_usd": str(lower), "cost_upper_usd": str(lower+reserved)}
