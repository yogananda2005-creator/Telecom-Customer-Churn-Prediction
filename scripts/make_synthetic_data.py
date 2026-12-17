"""Generate SYNTHETIC development data with a deliberately planted churn pattern.

Nothing here comes from the client. Model scores on this file only show that the
pipeline can recover the pattern written below.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_config

LOCATIONS = {
    "Karnataka": "Bangalore",
    "Maharashtra": "Mumbai",
    "Tamil Nadu": "Chennai",
    "West Bengal": "Kolkata",
    "Telangana": "Hyderabad",
    "Delhi": "Delhi",
}


def generate(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states = rng.choice(list(LOCATIONS), n)
    age = rng.integers(18, 75, n)
    dependents = rng.integers(0, 5, n)
    calls = rng.integers(0, 101, n)
    sms = rng.integers(0, 51, n)
    data = rng.integers(100, 10001, n)
    # Planted pattern: low usage and younger age raise churn; dependents lower it.
    # Gender, location, partner, salary and SMS have no effect.
    logit = (
        -1.55
        - 1.1 * (data - 5000) / 2900
        - 0.8 * (calls - 50) / 29
        - 0.5 * (age - 46) / 16
        - 0.3 * (dependents - 2)
    )
    churn = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    start = np.datetime64("2020-01-01")
    return pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "telecom_partner": rng.choice(["Airtel", "BSNL", "Reliance Jio", "Vodafone"], n),
            "gender": rng.choice(["F", "M"], n),
            "age": age,
            "state": states,
            "city": [LOCATIONS[s] for s in states],
            "pincode": rng.integers(100000, 999999, n),
            "date_of_registration": (start + rng.integers(0, 1200, n)).astype(str),
            "num_dependents": dependents,
            "estimated_salary": rng.integers(20000, 150001, n),
            "calls_made": calls,
            "sms_sent": sms,
            "data_used": data,
            "churn": churn,
        }
    )


if __name__ == "__main__":
    target = ROOT / load_config()["data"]["synthetic_path"]
    if target.exists() and "--force" not in sys.argv:
        print(f"{target.name} already exists; use --force to regenerate.")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        df = generate()
        df.to_csv(target, index=False)
        print(f"Wrote {len(df)} SYNTHETIC rows, churn rate {df.churn.mean():.1%}: {target}")
