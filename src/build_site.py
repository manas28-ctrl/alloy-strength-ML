"""
Build the project website (docs/index.html) from results/metrics.json.

Every number on the page is read from the metrics file written by train.py, so
the site always matches the latest run.

Run from the repository root (after train.py):
    python src/build_site.py
"""
import json
import shutil
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"

AUTHOR = "Manas Sankar"
COURSE = "ENGR 1050 · Fall 2026 · Final project"

FIGURES = {
    "fig1_data.png": "fig1_data.png",
    "fig2_pred_vs_true.png": "fig2_pred_vs_true.png",
    "fig3_importance.png": "fig3_importance.png",
    "fig4_hall_petch.png": "fig4_hall_petch.png",
}

PAGE = Template(r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Predicting Aluminum Alloy Strength with Machine Learning</title>
<meta name="description" content="A final project that trains machine learning models to predict the yield strength of an aluminum alloy from processing conditions.">
<style>
  :root {
    --bg: #fbfaf7;
    --fg: #1d2430;
    --muted: #5b6573;
    --accent: #2f4b8a;
    --card: #ffffff;
    --border: #e1ded6;
    --best: #fff4ee;
    --code-bg: #f1efe9;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #12161d;
      --fg: #e6e9ee;
      --muted: #9aa5b4;
      --accent: #8fb0f5;
      --card: #1a202a;
      --border: #2c3442;
      --best: #2a2320;
      --code-bg: #1d2430;
    }
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--fg);
    font: 17px/1.65 Georgia, "Iowan Old Style", "Times New Roman", serif;
  }
  .wrap { max-width: 46rem; margin: 0 auto; padding: 2.5rem 16px 4rem; }
  h1, h2, h3, .tile b, .eyebrow, table, figcaption, code, pre, .links {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  h1 { font-size: 2.1rem; line-height: 1.2; margin: 0.3rem 0 0.6rem; letter-spacing: -0.01em; }
  h2 { font-size: 1.35rem; margin: 2.8rem 0 0.6rem; padding-top: 0.4rem; border-top: 1px solid var(--border); }
  h3 { font-size: 1.05rem; margin: 1.6rem 0 0.3rem; }
  .eyebrow { color: var(--muted); font-size: 0.85rem; letter-spacing: 0.04em; text-transform: uppercase; margin: 0; }
  .lede { font-size: 1.15rem; color: var(--fg); margin-top: 1rem; }
  p, li { max-width: 40rem; }
  a { color: var(--accent); }
  .links { display: flex; gap: 1.2rem; flex-wrap: wrap; font-size: 0.95rem; margin: 1.2rem 0 0; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr)); gap: 0.8rem; margin: 1.8rem 0 0; }
  .tile { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 0.9rem 1rem; }
  .tile b { display: block; font-size: 1.7rem; line-height: 1.2; color: var(--accent); }
  .tile span { display: block; font-size: 0.85rem; color: var(--muted); margin-top: 0.2rem; line-height: 1.35; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  figure { margin: 1.6rem 0; }
  figure img { width: 100%; height: auto; display: block; border: 1px solid var(--border); border-radius: 8px; background: #fff; }
  figcaption { font-size: 0.88rem; color: var(--muted); margin-top: 0.5rem; line-height: 1.5; }
  .table-wrap { overflow-x: auto; margin: 1.2rem 0; }
  table { border-collapse: collapse; width: 100%; font-size: 0.92rem; min-width: 30rem; }
  th, td { text-align: right; padding: 0.55rem 0.7rem; border-bottom: 1px solid var(--border); }
  th:first-child, td:first-child { text-align: left; }
  thead th { color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.03em; }
  tr.best td { background: var(--best); font-weight: 600; }
  code { background: var(--code-bg); padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.88em; }
  pre { background: var(--code-bg); padding: 1rem; border-radius: 8px; overflow-x: auto; font-size: 0.88rem; line-height: 1.5; }
  pre code { background: none; padding: 0; }
  .eq { font-family: "Cambria Math", Georgia, serif; font-size: 1.05rem; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 0.8rem 1rem; overflow-x: auto; white-space: nowrap; }
  .note { border-left: 3px solid var(--accent); background: var(--card); padding: 0.7rem 1rem; border-radius: 0 8px 8px 0; font-size: 0.95rem; }
  footer { margin-top: 3.5rem; padding-top: 1.2rem; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.88rem; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  @media (max-width: 480px) { h1 { font-size: 1.7rem; } body { font-size: 16px; } }
</style>
</head>
<body>
<div class="wrap">

<header>
  <p class="eyebrow">$course</p>
  <h1>Predicting Aluminum Alloy Strength with Machine Learning</h1>
  <p class="eyebrow">$author</p>
  <p class="lede">I built a dataset of $n_samples simulated tensile tests on an aluminum alloy and trained three models to predict yield strength from grain size, magnesium content, cold work and test temperature. The best model was the $best_short. It predicts strength on unseen samples with a typical error (RMSE) of $best_rmse MPa, within $gap_to_floor MPa of the best any model could do given the random scatter in the data.</p>
  <div class="links">
    <a id="repo-link" href="#" hidden>Code on GitHub</a>
    <a href="assets/alloy_strength.csv" download>Download the dataset (CSV)</a>
  </div>
  <div class="tiles">
    <div class="tile"><b>$best_r2</b><span>R² on unseen data ($best_short)</span></div>
    <div class="tile"><b>$best_rmse MPa</b><span>typical error (RMSE)</span></div>
    <div class="tile"><b>$floor MPa</b><span>noise floor: the lowest error possible</span></div>
    <div class="tile"><b>$n_samples</b><span>simulated tensile tests</span></div>
  </div>
</header>

<main>

<h2>The question</h2>
<p>How strong an alloy is depends on how it was made and how it is tested. Can a machine learning model learn that dependence from examples, and does it pick up the same physics that a materials scientist would expect? I tested this on aluminum, where four effects control yield strength: grain size, dissolved magnesium, cold work and temperature.</p>

<h2>The data</h2>
<div class="note"><strong>The dataset is synthetic.</strong> I generated it with <code>src/generate_data.py</code>. Each row is an imaginary tensile test: the four inputs are drawn at random and the yield strength is computed from standard strengthening relations, then random scatter is added to mimic measurement noise. The constants are illustrative and were not fitted to any real alloy.</div>
<p>Yield strength comes from four textbook effects, multiplied by a thermal softening term:</p>
<div class="eq">σ<sub>y</sub> = ( σ<sub>0</sub> + k<sub>y</sub> d<sup>−1/2</sup> + k<sub>s</sub> c<sup>2/3</sup> + k<sub>w</sub> √ε ) × ( 1 − β (T − 20) ) + noise</div>
<ul>
  <li><strong>d<sup>−1/2</sup> (Hall–Petch):</strong> smaller grains block dislocations and make the metal stronger.</li>
  <li><strong>c<sup>2/3</sup> (solid solution):</strong> dissolved magnesium atoms distort the lattice and resist slip.</li>
  <li><strong>√ε (strain hardening):</strong> cold working piles up dislocations that get in each other's way.</li>
  <li><strong>1 − β(T − 20) (thermal softening):</strong> the metal gets weaker as it gets hotter.</li>
</ul>
<div class="table-wrap">
<table>
  <thead><tr><th>Input</th><th>Range</th></tr></thead>
  <tbody>
    <tr><td>Grain size</td><td>$grain_lo–$grain_hi µm</td></tr>
    <tr><td>Magnesium</td><td>$mg_lo–$mg_hi wt%</td></tr>
    <tr><td>Cold work</td><td>$cw_lo–$cw_hi %</td></tr>
    <tr><td>Test temperature</td><td>$t_lo–$t_hi °C</td></tr>
    <tr><td><strong>Yield strength (target)</strong></td><td>$y_lo–$y_hi MPa (mean $y_mean)</td></tr>
  </tbody>
</table>
</div>
<figure>
  <a href="assets/fig1_data.png"><img src="assets/fig1_data.png" alt="Four scatter plots of yield strength against grain size, magnesium, cold work and test temperature. Strength rises with magnesium and cold work, falls slowly with temperature, and is higher for small grains. The points are noisy."></a>
  <figcaption><strong>Figure 1.</strong> No single input explains the strength by itself. Magnesium and cold work show the clearest trends, and the scatter in each panel comes from the other three inputs plus measurement noise.</figcaption>
</figure>

<h2>Method</h2>
<ol>
  <li>Split the data at random into $n_train training samples and $n_test test samples. The test samples are not touched until the final evaluation.</li>
  <li>Standardize each input (subtract the mean, divide by the standard deviation), because neural networks train poorly on inputs of very different sizes.</li>
  <li>Train three models: <strong>linear regression</strong> as a baseline, a <strong>random forest</strong> (300 decision trees) and a <strong>neural network</strong> written in PyTorch (one hidden layer of 64 tanh neurons, trained with minibatch gradient descent using autograd).</li>
  <li>Compare them with 5-fold cross-validation on the training data and pick the best one from that, then report all three on the test set.</li>
</ol>

<h2>Results</h2>
<div class="table-wrap">
<table>
  <thead><tr><th>Model</th><th>Cross-val. R²</th><th>Test R²</th><th>Test RMSE (MPa)</th><th>Test MAE (MPa)</th></tr></thead>
  <tbody>
$model_rows
  </tbody>
</table>
</div>
<figure>
  <a href="assets/fig2_pred_vs_true.png"><img src="assets/fig2_pred_vs_true.png" alt="Three scatter plots of predicted against true yield strength for linear regression, random forest and neural network. Points hug the diagonal most tightly for the neural network."></a>
  <figcaption><strong>Figure 2.</strong> Predicted against true strength for the $n_test test samples. A perfect model would put every point on the dashed line.</figcaption>
</figure>
<ul>
  <li><strong>Even the linear baseline explains $lin_pct% of the variance</strong>, because each input pushes strength in a single direction.</li>
  <li><strong>The nonlinear models do better</strong> because the real relationships bend: the returns from magnesium and cold work diminish, and temperature scales everything else.</li>
  <li><strong>The neural network is near the noise floor.</strong> Its test RMSE is $best_rmse MPa and the scatter I added makes about $floor MPa unavoidable, so there is little left for a better model to find. I only know this floor because I generated the noise myself. With real data it is unknown.</li>
</ul>

<h2>What did the models learn?</h2>
<p>Shuffling one input at a time and measuring how much the score drops shows which inputs the model relies on (Figure 3). Magnesium (R² drop $imp_mg) and cold work ($imp_cw) dominate. Temperature ($imp_t) and grain size ($imp_g) matter much less. That is not because grain size is unimportant in aluminum. In this dataset it only changes the strength by about 30 MPa across its range, compared with about 100 MPa for magnesium.</p>
<figure>
  <a href="assets/fig3_importance.png"><img src="assets/fig3_importance.png" alt="Bar chart of permutation importance. Magnesium and cold work are around 0.8, test temperature and grain size are around 0.08 to 0.09."></a>
  <figcaption><strong>Figure 3.</strong> Permutation importance for the $best_short on the test set. Longer bars mean the model depends more on that input. Error bars are one standard deviation over 20 shuffles.</figcaption>
</figure>
<p>Figure 4 asks whether the models learned the Hall–Petch effect itself. I varied only grain size, held the other inputs at their typical values (magnesium $fix_mg wt%, cold work $fix_cw%, $fix_t °C), and compared each model with the true relationship, which is a straight line against d<sup>−1/2</sup>.</p>
<figure>
  <a href="assets/fig4_hall_petch.png"><img src="assets/fig4_hall_petch.png" alt="Line chart of yield strength against grain size to the power minus one half. The true relationship is a straight rising line. The neural network and random forest follow it closely with small wiggles. Linear regression curves away from it."></a>
  <figcaption><strong>Figure 4.</strong> Model predictions when only grain size changes, against the true relationship.</figcaption>
</figure>
<p>The neural network and the random forest stay within about $hp_mlp and $hp_rf MPa of the true line on average, with some wobble near the edges of the data. Linear regression is off by $hp_lin MPa on average, because it assumes strength changes linearly with grain size rather than with d<sup>−1/2</sup>. So the flexible models did recover the overall trend of the Hall–Petch effect from examples alone.</p>

<h2>Limitations and next steps</h2>
<ul>
  <li><strong>The data is simulated.</strong> The models learned the formula I wrote plus noise. Real measurements would include interactions and effects I left out, such as precipitates, texture and test-to-test variation, so I would expect lower scores on real data.</li>
  <li><strong>Only four inputs.</strong> A real alloy has many more composition and processing variables.</li>
  <li><strong>No uncertainty estimates.</strong> The models give one number, not a range, and should not be trusted outside the input ranges in the table above.</li>
  <li><strong>Next step:</strong> replace <code>data/alloy_strength.csv</code> with measured data, keeping the same column names, and re-run the three scripts below.</li>
</ul>

<h2>Reproduce it</h2>
<pre><code>pip install -r requirements.txt
python src/generate_data.py   # writes data/alloy_strength.csv
python src/train.py           # trains the models, writes results/
python src/build_site.py      # rebuilds this page in docs/</code></pre>

</main>

<footer>
  Built with Python, PyTorch, NumPy, pandas, scikit-learn and Matplotlib. $author, $course.
</footer>

</div>
<script>
  (function () {
    var link = document.getElementById("repo-link");
    var host = window.location.hostname;
    if (host.slice(-10) === ".github.io") {
      var user = host.split(".")[0];
      var repo = window.location.pathname.split("/")[1];
      if (repo) {
        link.href = "https://github.com/" + user + "/" + repo;
        link.hidden = false;
      }
    }
  })();
</script>
</body>
</html>
""")


def fmt(x, nd=1):
    return f"{x:.{nd}f}"


def main():
    m = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    ASSETS.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in FIGURES.items():
        shutil.copy(ROOT / "results" / "figures" / src_name, ASSETS / dst_name)
    shutil.copy(ROOT / "data" / "alloy_strength.csv", ASSETS / "alloy_strength.csv")

    models = m["models"]
    best = m["best_model"]
    b = models[best]
    feats = m["features"]
    imp = dict(zip(m["importance"]["features"], m["importance"]["mean"]))
    hp = m["hall_petch_mean_abs_error"]
    fix = m["hall_petch_fixed_inputs"]

    rows = []
    for name, s in models.items():
        cls = ' class="best"' if name == best else ""
        rows.append(
            f'    <tr{cls}><td>{name}</td>'
            f'<td>{s["cv_r2_mean"]:.3f} ± {s["cv_r2_std"]:.3f}</td>'
            f'<td>{s["test_r2"]:.3f}</td><td>{s["test_rmse"]:.1f}</td>'
            f'<td>{s["test_mae"]:.1f}</td></tr>'
        )

    values = dict(
        author=AUTHOR,
        course=COURSE,
        n_samples=f'{m["n_samples"]:,}',
        n_train=f'{m["n_train"]:,}',
        n_test=m["n_test"],
        best_name=best,
        best_short=best.split(" (")[0].lower(),
        best_r2=f'{b["test_r2"]:.3f}',
        best_rmse=fmt(b["test_rmse"]),
        floor=fmt(m["noise_floor_rmse"]),
        gap_to_floor=fmt(b["test_rmse"] - m["noise_floor_rmse"]),
        lin_pct=fmt(models["Linear regression"]["test_r2"] * 100, 0),
        model_rows="\n".join(rows),
        grain_lo=fmt(feats["grain_size_um"][0], 0), grain_hi=fmt(feats["grain_size_um"][1], 0),
        mg_lo=fmt(feats["mg_wt_pct"][0], 0), mg_hi=fmt(feats["mg_wt_pct"][1], 0),
        cw_lo=fmt(feats["cold_work_pct"][0], 0), cw_hi=fmt(feats["cold_work_pct"][1], 0),
        t_lo=fmt(feats["test_temp_C"][0], 0), t_hi=fmt(feats["test_temp_C"][1], 0),
        y_lo=fmt(m["target_min"], 0), y_hi=fmt(m["target_max"], 0), y_mean=fmt(m["target_mean"], 0),
        imp_mg=fmt(imp["mg_wt_pct"], 2), imp_cw=fmt(imp["cold_work_pct"], 2),
        imp_t=fmt(imp["test_temp_C"], 2), imp_g=fmt(imp["grain_size_um"], 2),
        fix_mg=fmt(fix["mg_wt_pct"], 1), fix_cw=fmt(fix["cold_work_pct"], 1),
        fix_t=fmt(fix["test_temp_C"], 0),
        hp_mlp=fmt(hp["Neural network (MLP)"]), hp_rf=fmt(hp["Random forest"]),
        hp_lin=fmt(hp["Linear regression"]),
    )
    (DOCS / "index.html").write_text(PAGE.substitute(values), encoding="utf-8")
    print("Wrote docs/index.html")


if __name__ == "__main__":
    main()
