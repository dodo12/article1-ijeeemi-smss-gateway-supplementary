"""
Standalone synthetic-data generator for Article 1.
All records are stochastic simulation outputs, NOT hospital observations
and NOT measurements from a physical Raspberry Pi, Arduino, SIM800L or GSM network.

Run from this directory:
    python scripts/generate_synthetic_data.py

Requires:
    pip install numpy pandas
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

SEED = 20261121
N_MESSAGES = 1000
rng = np.random.default_rng(SEED)

SCENARIOS = {
    "S1_nominal": {"network_availability": .995, "base_success": .985, "mean_delay_s": 7., "load_per_min": 4, "outage_mean_s": 0},
    "S2_intermittent": {"network_availability": .82, "base_success": .965, "mean_delay_s": 11., "load_per_min": 4, "outage_mean_s": 90},
    "S3_transmission_failure": {"network_availability": .94, "base_success": .78, "mean_delay_s": 13., "load_per_min": 4, "outage_mean_s": 20},
    "S4_delayed_ack": {"network_availability": .97, "base_success": .94, "mean_delay_s": 18., "load_per_min": 4, "outage_mean_s": 10},
    "S5_duplicate_delivery": {"network_availability": .98, "base_success": .96, "mean_delay_s": 9., "load_per_min": 4, "outage_mean_s": 10},
    "S6_high_load": {"network_availability": .96, "base_success": .93, "mean_delay_s": 10., "load_per_min": 35, "outage_mean_s": 15},
    "S7_gateway_restart": {"network_availability": .95, "base_success": .94, "mean_delay_s": 12., "load_per_min": 6, "outage_mean_s": 30},
}
CONFIGS = {
    "C0_baseline": {"max_attempts": 1, "dedup": False, "persistent_queue": False, "ack_timeout_s": 30, "backoff_s": 0},
    "C1_retry": {"max_attempts": 3, "dedup": False, "persistent_queue": False, "ack_timeout_s": 30, "backoff_s": 15},
    "C2_reliable": {"max_attempts": 4, "dedup": True, "persistent_queue": True, "ack_timeout_s": 35, "backoff_s": 12},
}
PROFILES = [
    ("H01", "University hospital", .34, .42),
    ("H02", "Regional referral hospital", .27, .31),
    ("H03", "Provincial hospital", .18, .22),
    ("H04", "Provincial hospital", .13, .16),
    ("H05", "District hospital", .08, .10),
]

def main():
    pd.DataFrame(PROFILES, columns=[
        "synthetic_site_id", "illustrative_facility_class",
        "relative_event_weight", "relative_priority_weight"
    ]).assign(
        data_status="synthetic illustrative profile; not an actual hospital record"
    ).to_csv(DATA / "synthetic_facility_profiles.csv", index=False)

    pd.DataFrame([
        {"scenario": name, **p,
         "parameter_status": "illustrative simulation assumption; not field-measured"}
        for name, p in SCENARIOS.items()
    ]).to_csv(DATA / "scenario_parameters.csv", index=False)

    rows = []
    for s_idx, (scenario, p) in enumerate(SCENARIOS.items()):
        for c_idx, (config, cfg) in enumerate(CONFIGS.items()):
            local_rng = np.random.default_rng(SEED + s_idx * 100 + c_idx)
            for i in range(N_MESSAGES):
                msg_id = f"{scenario}_{config}_{i+1:05d}"
                site_idx = int(local_rng.choice(
                    len(PROFILES), p=[x[2] for x in PROFILES]
                ))
                site = PROFILES[site_idx][0]
                priority = int(local_rng.choice([1, 2, 3, 4], p=[.12, .28, .42, .18]))
                created = float(local_rng.uniform(0, 24 * 3600))
                queue_delay = max(
                    0, float(local_rng.gamma(1.8, (p["load_per_min"] / 7.0) * 2.2))
                )
                if priority == 1:
                    queue_delay *= .65

                restart_penalty = 0.
                if scenario == "S7_gateway_restart" and local_rng.random() < .025:
                    restart_penalty = float(local_rng.uniform(45, 180))
                    if cfg["persistent_queue"]:
                        restart_penalty *= .35

                duplicate_risk = .055 if scenario == "S5_duplicate_delivery" else .008
                effective_prob = p["base_success"]
                # These are explicit model assumptions for recovery behavior,
                # not measured improvements of real hardware.
                if scenario == "S2_intermittent" and cfg["persistent_queue"]:
                    effective_prob = min(.995, effective_prob + .055)
                if scenario == "S3_transmission_failure" and cfg["max_attempts"] > 1:
                    effective_prob = min(.995, effective_prob + .025)
                if scenario == "S6_high_load":
                    effective_prob -= .035 if config == "C0_baseline" else .012
                effective_prob = max(.45, min(.995, effective_prob))

                attempts, delivered = 0, False
                total_delay = queue_delay + restart_penalty
                duplicates, network_downtime = 0, 0.
                for attempt in range(1, cfg["max_attempts"] + 1):
                    attempts = attempt
                    unavailable = local_rng.random() > p["network_availability"]
                    if unavailable:
                        mean_outage = p["outage_mean_s"] if p["outage_mean_s"] > 0 else 8
                        network_downtime += float(local_rng.exponential(mean_outage))
                        attempt_ok = False
                    else:
                        attempt_ok = local_rng.random() < effective_prob
                    total_delay += float(local_rng.exponential(p["mean_delay_s"]))
                    if attempt_ok:
                        delivered = True
                        if scenario in ("S4_delayed_ack", "S5_duplicate_delivery") and attempt > 1 and local_rng.random() < duplicate_risk:
                            duplicates += 1
                        break
                    if attempt < cfg["max_attempts"]:
                        total_delay += cfg["backoff_s"]

                ack_delay = float(local_rng.exponential(
                    5 if scenario != "S4_delayed_ack" else 28
                )) if delivered else np.nan
                ack_received = bool(delivered and ack_delay <= cfg["ack_timeout_s"])
                if delivered and not ack_received and cfg["max_attempts"] > 1:
                    if local_rng.random() < .35 and not cfg["dedup"]:
                        duplicates += 1
                if cfg["dedup"]:
                    duplicates = 0
                app_confirmed = bool(delivered and ack_received)
                if not delivered:
                    total_delay += cfg["ack_timeout_s"] * max(0, cfg["max_attempts"] - 1)

                rows.append({
                    "message_id": msg_id, "scenario": scenario, "configuration": config,
                    "synthetic_site_id": site, "priority_level": priority,
                    "creation_time_s_within_day": round(created, 3),
                    "queue_delay_s": round(queue_delay, 3),
                    "gateway_restart_penalty_s": round(restart_penalty, 3),
                    "network_availability_assumption": p["network_availability"],
                    "per_attempt_success_probability_assumption": round(effective_prob, 4),
                    "attempts": attempts, "delivered": int(delivered),
                    "ack_received": int(ack_received), "application_confirmed": int(app_confirmed),
                    "ack_delay_s": round(ack_delay, 3) if delivered else np.nan,
                    "network_downtime_s": round(network_downtime, 3),
                    "end_to_end_delay_s": round(total_delay, 3),
                    "duplicate_count": duplicates,
                    "deduplication_enabled": int(cfg["dedup"]),
                    "persistent_queue_enabled": int(cfg["persistent_queue"]),
                    "max_attempts": cfg["max_attempts"],
                    "data_status": "synthetic simulated observation; not measured in a hospital or on a GSM network"
                })

    events = pd.DataFrame(rows)
    events.to_csv(DATA / "synthetic_message_events.csv", index=False)

    summary = (events.groupby(["scenario", "configuration"])
        .agg(messages=("message_id", "count"),
             delivery_rate=("delivered", "mean"),
             application_confirmation_rate=("application_confirmed", "mean"),
             mean_delay_s=("end_to_end_delay_s", "mean"),
             median_delay_s=("end_to_end_delay_s", "median"),
             p95_delay_s=("end_to_end_delay_s", lambda x: x.quantile(.95)),
             mean_attempts=("attempts", "mean"),
             duplicate_messages=("duplicate_count", "sum"),
             mean_queue_delay_s=("queue_delay_s", "mean"),
             mean_network_downtime_s=("network_downtime_s", "mean"))
        .reset_index())
    summary["delivery_rate"] *= 100
    summary["application_confirmation_rate"] *= 100
    summary.to_csv(DATA / "synthetic_performance_summary.csv", index=False)

    arrivals = []
    arrival_rng = np.random.default_rng(SEED)
    for scenario, p in SCENARIOS.items():
        t, idx = 0., 0
        while t < 8 * 3600:
            t += float(arrival_rng.exponential(60 / p["load_per_min"]))
            if t >= 8 * 3600:
                break
            idx += 1
            arrivals.append({
                "scenario": scenario, "event_id": f"{scenario}_EV{idx:06d}",
                "arrival_time_s": round(t, 3),
                "priority_level": int(arrival_rng.choice([1,2,3,4], p=[.12,.28,.42,.18])),
                "data_status": "synthetic Poisson arrival process; not hospital operational data"
            })
    pd.DataFrame(arrivals).to_csv(DATA / "synthetic_maintenance_event_arrivals.csv", index=False)

    print(f"Generated {len(events):,} synthetic message records.")
    print(f"Seed: {SEED}; messages per scenario/configuration: {N_MESSAGES}")
    print("All records are simulation outputs, not field measurements.")

if __name__ == "__main__":
    main()
