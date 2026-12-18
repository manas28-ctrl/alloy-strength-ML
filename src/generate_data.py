"""
Generate a synthetic dataset of aluminum-alloy yield strengths.

Each row is one imaginary tensile test. The four inputs (grain size, magnesium
content, cold work, test temperature) are drawn at random, and the yield
strength is computed from four textbook strengthening relations, then noise is
added to mimic measurement scatter.

The dataset is SYNTHETIC. The constants below are illustrative (loosely
Al-Mg-like) and were not fitted to measurements of any specific alloy.

Run from the repository root:
    python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_SAMPLES = 2000

# Illustrative constants -----------------------------------------------------
SIGMA_0 = 20.0   # MPa            lattice friction stress of pure aluminum
K_Y = 0.08       # MPa * m^0.5    Hall-Petch coefficient
K_S = 35.0       # MPa / wt%^(2/3) solid-solution strengthening by Mg
K_W = 180.0      # MPa            strain-hardening coefficient
BETA = 0.0009    # 1/degC         thermal softening above 20 degC

FEATURES = ["grain_size_um", "mg_wt_pct", "cold_work_pct", "test_temp_C"]
TARGET = "yield_strength_MPa"


def yield_strength(grain_size_um, mg_wt_pct, cold_work_pct, test_temp_C):
    """Noise-free yield strength in MPa.

    sigma_y = (sigma_0 + k_y / sqrt(d) + k_s * c^(2/3) + k_w * sqrt(cold work))
              * (1 - beta * (T - 20))
    """
    d = np.asarray(grain_size_um) * 1e-6                     # um -> m
    hall_petch = K_Y / np.sqrt(d)                             # smaller grains = stronger
    solid_solution = K_S * np.power(mg_wt_pct, 2.0 / 3.0)     # more Mg = stronger
    strain_hardening = K_W * np.sqrt(np.asarray(cold_work_pct) / 100.0)
    thermal = 1.0 - BETA * (np.asarray(test_temp_C) - 20.0)   # hotter = weaker
    return (SIGMA_0 + hall_petch + solid_solution + strain_hardening) * thermal


def noise_sd(clean_strength):
    """Standard deviation of the measurement scatter: 2 MPa plus 3% of the strength."""
    return 2.0 + 0.03 * np.asarray(clean_strength)


def generate(n=N_SAMPLES, seed=SEED):
    """Draw n random samples and return them as a DataFrame."""
    rng = np.random.default_rng(seed)

    # Grain size spans a factor of 40, so draw it log-uniformly.
    grain = np.exp(rng.uniform(np.log(5.0), np.log(200.0), n))   # micrometers
    mg = rng.uniform(0.0, 5.0, n)                                # wt% magnesium
    cold_work = rng.uniform(0.0, 40.0, n)                        # % reduction
    temp = rng.uniform(20.0, 200.0, n)                           # degrees C

    clean = yield_strength(grain, mg, cold_work, temp)

    # Measurement scatter (see noise_sd).
    noise = rng.normal(0.0, noise_sd(clean))
    measured = np.clip(clean + noise, 5.0, None)

    return pd.DataFrame(
        {
            "grain_size_um": grain.round(2),
            "mg_wt_pct": mg.round(3),
            "cold_work_pct": cold_work.round(2),
            "test_temp_C": temp.round(1),
            TARGET: measured.round(1),
        }
    )


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "alloy_strength.csv"
    out.parent.mkdir(exist_ok=True)

    df = generate()
    df.to_csv(out, index=False)

    print(f"Wrote {len(df)} rows to {out.relative_to(root)}")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
