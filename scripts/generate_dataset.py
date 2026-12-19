"""Generate synthetic weekly apparel machine observations. No factory data is used."""

from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "data/raw/apparel_machine_maintenance.csv"
SEED = 42
WEEKS = 40
MACHINES_PER_TYPE = 50

# Per type: min/max hours per shift day, base temperature (C), vibration (mm/s),
# and current (A). Illustrative simulation parameters, not equipment limits.
PROFILES = {
    "Single Needle Sewing Machine": (4, 14, 38, 1.3, 1.8),
    "Overlock Machine": (5, 16, 42, 1.9, 2.6),
    "Flatlock Machine": (4, 15, 40, 1.7, 2.3),
    "Buttonhole Machine": (2, 10, 36, 1.1, 1.6),
    "Cutting Machine": (3, 12, 44, 2.2, 5.5),
}


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    types = rng.permutation(np.repeat(list(PROFILES), MACHINES_PER_TYPE))
    n = len(types)
    ids = [f"AM-{i:04d}" for i in range(1, n + 1)]
    low, high, base_temp, base_vib, base_amps = np.array([PROFILES[t] for t in types]).T

    age = rng.uniform(0.5, 12, n)
    utilization = rng.uniform(0.2, 0.8, n)
    hours = age * 300 * (low + utilization * (high - low))
    service_days = rng.integers(0, 85, n)
    failures = rng.poisson(age * 0.8)
    condition = rng.normal(0, 0.45, n)
    weeks = []

    for date in pd.date_range("2025-01-05", periods=WEEKS, freq="W-SUN"):
        # A Sunday snapshot includes the preceding six workdays.
        load = np.clip(utilization + rng.normal(0, 0.17, n), 0, 1)
        daily = np.round(low + load * (high - low), 2)
        hours += daily * 6
        wear = 0.55 * (service_days / 60) + 0.45 * (hours / 30000) + condition
        temp = np.clip(base_temp + 10 * load + 6 * wear + rng.normal(0, 3, n),
                       base_temp - 8, base_temp + 32)
        vib = base_vib * np.clip(0.8 + 0.5 * load + 0.6 * wear + rng.normal(0, 0.22, n),
                                  0.35, 3.2)
        amps = base_amps * np.clip(0.65 + 0.65 * load + 0.13 * wear + rng.normal(0, 0.1, n),
                                   0.4, 1.8)

        # Sample the following seven days only after all predictors are available.
        log_odds = (
            -5.0 + 0.65 * load + 0.45 * service_days / 60
            + 0.035 * age + 0.06 * np.minimum(failures, 10)
            + 0.065 * (temp - base_temp - 8) + 1.1 * (vib / base_vib - 1.4)
            + 0.6 * (amps / base_amps - 1) + rng.normal(0, 0.55, n)
        )
        failed = rng.random(n) < 1 / (1 + np.exp(-log_odds))
        weeks.append(pd.DataFrame({
            "machine_id": ids,
            "observation_date": date,
            "machine_type": types,
            "machine_age_years": age.round(3),
            "running_hours": hours.round(2),
            "daily_operating_hours": daily,
            "temperature_celsius": temp.round(2),
            "vibration_mm_s": vib.round(2),
            "motor_current_amps": amps.round(2),
            "days_since_last_maintenance": service_days,
            "previous_failure_count": failures,
            "failure_next_7_days": failed.astype(int),
        }))

        # Repairs and routine service affect only subsequent observations.
        serviced = failed | (service_days >= rng.integers(42, 99, n))
        service_days = np.where(serviced, rng.integers(0, 7, n), service_days + 7)
        condition = np.where(serviced, -0.3, 0.75 * condition) + rng.normal(0, 0.32, n)
        failures = failures + failed
        age = age + 7 / 365.25

    return pd.concat(weeks, ignore_index=True)


if __name__ == "__main__":
    data = generate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False, lineterminator="\n")
    print(f"Wrote {len(data):,} synthetic observations to {OUTPUT}")
