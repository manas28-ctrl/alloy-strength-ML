"""
Train three regression models that predict yield strength from four inputs
(linear regression, random forest, and a neural network written in PyTorch),
compare them on held-out data, and save the metrics and figures.

Run from the repository root (after generate_data.py):
    python src/train.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generate_data import FEATURES, TARGET, noise_sd, yield_strength
from torch_mlp import TorchMLPRegressor

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"

# One colour per model, used in every figure.
COLORS = {
    "Linear regression": "#7b8794",
    "Random forest": "#2a9d8f",
    "Neural network (MLP)": "#e76f51",
}
NICE_NAMES = {
    "grain_size_um": "Grain size (µm)",
    "mg_wt_pct": "Magnesium (wt%)",
    "cold_work_pct": "Cold work (%)",
    "test_temp_C": "Test temperature (°C)",
}


def set_plot_style():
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
        }
    )


def build_models():
    """The three models we compare. Inputs are standardized (mean 0, std 1)
    because neural networks train badly on inputs of very different sizes."""
    linear = make_pipeline(StandardScaler(), LinearRegression())

    forest = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=1
    )

    # The neural network is written in PyTorch (see torch_mlp.py). It standardizes
    # its own inputs and target inside fit().
    mlp = TorchMLPRegressor(
        hidden_dim=64, learning_rate=0.05, num_steps=15000, batch_size=32, seed=SEED
    )
    return {
        "Linear regression": linear,
        "Random forest": forest,
        "Neural network (MLP)": mlp,
    }


def fig_data(df):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, col in zip(axes, FEATURES):
        ax.scatter(df[col], df[TARGET], s=6, alpha=0.35, color="#3d5a98", linewidths=0)
        ax.set_xlabel(NICE_NAMES[col])
        if col == "grain_size_um":
            ax.set_xscale("log")
    axes[0].set_ylabel("Yield strength (MPa)")
    fig.suptitle("The dataset: yield strength against each input", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_data.png", bbox_inches="tight")
    plt.close(fig)


def fig_pred_vs_true(y_test, preds, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    lo, hi = float(y_test.min()) - 5, float(y_test.max()) + 5
    for ax, (name, p) in zip(axes, preds.items()):
        ax.scatter(y_test, p, s=8, alpha=0.5, color=COLORS[name], linewidths=0)
        ax.plot([lo, hi], [lo, hi], color="black", lw=1, ls="--", label="perfect prediction")
        ax.set_title(name)
        ax.set_xlabel("True yield strength (MPa)")
        ax.text(
            0.04, 0.96,
            f"R² = {metrics[name]['test_r2']:.3f}\nRMSE = {metrics[name]['test_rmse']:.1f} MPa",
            transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc"),
        )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted yield strength (MPa)")
    fig.suptitle("Predictions on the 400 held-out test samples", y=1.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pred_vs_true.png", bbox_inches="tight")
    plt.close(fig)


def fig_importance(best_name, imp):
    order = np.argsort(imp["mean"])
    labels = [NICE_NAMES[FEATURES[i]] for i in order]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(labels, np.array(imp["mean"])[order], xerr=np.array(imp["std"])[order],
            color=COLORS[best_name], capsize=3)
    ax.set_xlabel("Drop in test R² when the input is shuffled")
    ax.set_title(f"Which inputs matter most? ({best_name.split(' (')[0]})")
    ax.grid(axis="y", alpha=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_importance.png", bbox_inches="tight")
    plt.close(fig)


def fig_hall_petch(models, X_train):
    """Vary only grain size, hold the other inputs at their medians, and compare
    each model with the true (noise-free) relationship."""
    med = X_train.median()
    grain = np.linspace(5, 200, 300)
    grid = pd.DataFrame({c: np.full_like(grain, med[c]) for c in FEATURES})
    grid["grain_size_um"] = grain
    truth = yield_strength(grid["grain_size_um"], grid["mg_wt_pct"],
                           grid["cold_work_pct"], grid["test_temp_C"])
    x_axis = grain ** -0.5  # Hall-Petch is a straight line against d^(-1/2)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x_axis, truth, color="black", lw=2.2, label="True relationship")
    deviation = {}
    for name, model in models.items():
        pred = model.predict(grid[FEATURES])
        deviation[name] = float(np.mean(np.abs(pred - truth)))
        ax.plot(x_axis, pred, color=COLORS[name], lw=1.6, label=name)
    ax.set_xlabel(r"Grain size$^{-1/2}$  (µm$^{-1/2}$)    ← coarse grains | fine grains →")
    ax.set_ylabel("Yield strength (MPa)")
    ax.set_title("Did the models learn the Hall–Petch effect?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_hall_petch.png", bbox_inches="tight")
    plt.close(fig)
    return deviation, {c: float(med[c]) for c in FEATURES if c != "grain_size_um"}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    df = pd.read_csv(ROOT / "data" / "alloy_strength.csv")
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    print(f"{len(X_train)} training samples, {len(X_test)} test samples")

    models = build_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics, preds = {}, {}

    for name, model in models.items():
        # 5-fold cross-validation on the TRAINING data only.
        cv_r2 = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        preds[name] = p
        metrics[name] = {
            "cv_r2_mean": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std()),
            "test_r2": float(r2_score(y_test, p)),
            "test_rmse": float(root_mean_squared_error(y_test, p)),
            "test_mae": float(mean_absolute_error(y_test, p)),
        }
        m = metrics[name]
        print(f"{name:22s} CV R2 {m['cv_r2_mean']:.3f}+/-{m['cv_r2_std']:.3f} | "
              f"test R2 {m['test_r2']:.3f}  RMSE {m['test_rmse']:.2f}  MAE {m['test_mae']:.2f}")

    # The best any model could do: the random scatter we added is unpredictable,
    # so RMSE cannot go below the typical size of that scatter.
    clean_test = yield_strength(*(X_test[c] for c in FEATURES))
    noise_floor = float(np.sqrt(np.mean(noise_sd(clean_test) ** 2)))
    print(f"Noise floor (best possible test RMSE): {noise_floor:.2f}")

    best = max(metrics, key=lambda n: metrics[n]["cv_r2_mean"])  # pick by CV, not by test
    print("Best by cross-validation:", best)

    pi = permutation_importance(models[best], X_test, y_test, n_repeats=20,
                                random_state=SEED, scoring="r2")
    importance = {"mean": pi.importances_mean.tolist(), "std": pi.importances_std.tolist()}

    fig_data(df)
    fig_pred_vs_true(y_test, preds, metrics)
    fig_importance(best, importance)
    hp_dev, hp_fixed = fig_hall_petch(models, X_train)

    results = {
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "target_mean": float(y.mean()),
        "target_std": float(y.std()),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "features": {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES},
        "noise_floor_rmse": noise_floor,
        "models": metrics,
        "best_model": best,
        "importance": {"features": FEATURES, **importance},
        "hall_petch_mean_abs_error": hp_dev,
        "hall_petch_fixed_inputs": hp_fixed,
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved results/metrics.json and 4 figures in results/figures/")


if __name__ == "__main__":
    main()
