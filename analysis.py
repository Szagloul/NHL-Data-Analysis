"""Analysis of the scraped hockey team data.

Reads the CSV written by scraper.py, cleans it with pandas, explores it,
saves charts with matplotlib, and fits two simple scikit-learn models:

  A. Explain a team's win % from its goals scored and allowed that season.
  B. Forecast a team's win % next season from its previous season.

Usage:  python analysis.py [path/to/all_hockey_teams.csv]
Output: charts (.png) and summary.md in the results/ folder.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "all_hockey_teams.csv"
OUT = Path("results")
OUT.mkdir(exist_ok=True)
SEED = 42

# Simple, readable chart style
plt.rcParams.update({
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})
BLUE, ORANGE, GRAY = "#2a6fdb", "#e8833a", "#8a8f98"

lines = []  # lines of the markdown summary


def log(text=""):
    print(text)
    lines.append(text)


# ---------------------------------------------------------------------------
# 1. Load and clean
# ---------------------------------------------------------------------------
raw = pd.read_csv(CSV_PATH)
df = raw.rename(columns={
    "Team": "team", "Year": "year", "Wins": "wins", "Losses": "losses",
    "Win %": "win_pct", "Goals For": "gf", "Goals Against": "ga", "+/-": "diff",
})
df["team"] = df["team"].str.strip()
for col in ["year", "wins", "losses", "win_pct", "gf", "ga", "diff"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

n_raw = len(df)
df = df.dropna().drop_duplicates(subset=["team", "year"]).reset_index(drop=True)
df["year"] = df["year"].astype(int)

# Sanity check: the +/- column should equal goals for minus goals against
mismatch = int((df["diff"] != df["gf"] - df["ga"]).sum())

# Scale-free feature: share of all goals in a team's games that it scored
df["gf_share"] = df["gf"] / (df["gf"] + df["ga"])

log("# Hockey team analysis")
log()
log("## Data")
log(f"- {n_raw} rows read, {len(df)} kept after dropping missing values and duplicates")
log(f"- {df['team'].nunique()} teams, seasons {df['year'].min()}-{df['year'].max()}")
log(f"- Rows where +/- differs from goals for minus goals against: {mismatch}")

# ---------------------------------------------------------------------------
# 2. Explore
# ---------------------------------------------------------------------------
corr = df[["win_pct", "gf", "ga", "diff", "gf_share"]].corr()["win_pct"].drop("win_pct")
log()
log("## Correlation with win %")
for name, value in corr.sort_values(ascending=False).items():
    log(f"- {name}: {value:.3f}")

best = df.nlargest(5, "win_pct")[["team", "year", "win_pct", "diff"]]
worst = df.nsmallest(5, "win_pct")[["team", "year", "win_pct", "diff"]]
log()
log("## Best five seasons by win %")
for r in best.itertuples():
    log(f"- {r.team} {r.year}: {r.win_pct:.3f} (goal difference {r.diff:+d})")
log()
log("## Worst five seasons by win %")
for r in worst.itertuples():
    log(f"- {r.team} {r.year}: {r.win_pct:.3f} (goal difference {r.diff:+d})")

# Chart 1: goal difference vs win %
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(df["diff"], df["win_pct"], s=14, alpha=0.6, color=BLUE)
slope, intercept = np.polyfit(df["diff"], df["win_pct"], 1)
xs = np.linspace(df["diff"].min(), df["diff"].max(), 50)
ax.plot(xs, slope * xs + intercept, color=ORANGE, lw=2)
ax.set_xlabel("Goal difference (goals for - goals against)")
ax.set_ylabel("Win %")
ax.set_title("Teams that outscore opponents win more, season by season")
fig.tight_layout()
fig.savefig(OUT / "goal_diff_vs_win_pct.png")
plt.close(fig)

# Chart 2: average goals scored per team over time
by_year = df.groupby("year").agg(gf=("gf", "mean"), teams=("team", "count"))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(by_year.index, by_year["gf"], marker="o", color=BLUE)
ax.set_xlabel("Season")
ax.set_ylabel("Average goals scored per team")
ax.set_title("Average goals scored per team by season")
fig.tight_layout()
fig.savefig(OUT / "goals_by_season.png")
plt.close(fig)

# Chart 3: teams with the highest average win %
team_avg = df.groupby("team").agg(win_pct=("win_pct", "mean"), seasons=("year", "count"))
team_avg = team_avg[team_avg["seasons"] >= 5].sort_values("win_pct")
top = team_avg.tail(10)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(top.index, top["win_pct"], color=BLUE)
ax.set_xlabel("Average win % (teams with at least 5 seasons)")
ax.set_title("Ten highest average win % across all seasons")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "top_teams.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Model A: explain win % from goals scored and allowed
# ---------------------------------------------------------------------------
log()
log("## Model A: explaining win % from goals scored and allowed")
log("Features: goals for, goals against. Target: win %. 5-fold cross-validation (R^2, higher is better).")

X = df[["gf", "ga"]]
y = df["win_pct"]
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
models_a = {
    "Baseline (league average)": DummyRegressor(strategy="mean"),
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
}
scores_a = {}
for name, model in models_a.items():
    r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
    mae = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    scores_a[name] = (r2.mean(), mae.mean())
    log(f"- {name}: R^2 {r2.mean():.3f}, mean absolute error {mae.mean():.4f}")

lin = LinearRegression().fit(X, y)
log(f"- Linear model: each extra goal scored adds {lin.coef_[0]:.5f} to win %, "
    f"each extra goal allowed changes it by {lin.coef_[1]:.5f}")

# Chart 4: predicted vs actual (out-of-fold predictions from the linear model)
from sklearn.model_selection import cross_val_predict
pred = cross_val_predict(LinearRegression(), X, y, cv=cv)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y, pred, s=14, alpha=0.6, color=BLUE)
lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
ax.plot([lo, hi], [lo, hi], color=GRAY, ls="--")
ax.set_xlabel("Actual win %")
ax.set_ylabel("Predicted win %")
ax.set_title("Model A: predicted vs actual win %")
fig.tight_layout()
fig.savefig(OUT / "model_a_predicted_vs_actual.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Model B: forecast next season's win % from the previous season
# ---------------------------------------------------------------------------
log()
log("## Model B: forecasting next season's win %")
df = df.sort_values(["team", "year"]).reset_index(drop=True)
prev = df.groupby("team").shift(1)
consecutive = (df["year"] - prev["year"]) == 1  # only use back-to-back seasons
pairs = pd.DataFrame({
    "year": df["year"],
    "prev_win_pct": prev["win_pct"],
    "prev_gf_share": prev["gf_share"],
    "win_pct": df["win_pct"],
})[consecutive].dropna()

split_year = int(pairs["year"].quantile(0.75))
train = pairs[pairs["year"] <= split_year]
test = pairs[pairs["year"] > split_year]
log(f"{len(pairs)} back-to-back season pairs. Trained on seasons up to {split_year} "
    f"({len(train)} pairs), tested on later seasons ({len(test)} pairs).")

feats = ["prev_win_pct", "prev_gf_share"]
league_mean = train["win_pct"].mean()
results_b = {}
results_b["Baseline (league average)"] = test["win_pct"].sub(league_mean).abs().mean(), \
    r2_score(test["win_pct"], np.full(len(test), league_mean))
results_b["Repeat last season's win %"] = mean_absolute_error(test["win_pct"], test["prev_win_pct"]), \
    r2_score(test["win_pct"], test["prev_win_pct"])
for name, model in {
    "Linear regression": LinearRegression(),
    "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED),
}.items():
    model.fit(train[feats], train["win_pct"])
    p = model.predict(test[feats])
    results_b[name] = mean_absolute_error(test["win_pct"], p), r2_score(test["win_pct"], p)
    if name == "Linear regression":
        log_coefs = dict(zip(feats, model.coef_))

for name, (mae, r2) in results_b.items():
    log(f"- {name}: mean absolute error {mae:.4f}, R^2 {r2:.3f}")
log(f"- Linear model weights: previous win % {log_coefs['prev_win_pct']:.3f}, "
    f"previous goal share {log_coefs['prev_gf_share']:.3f}")

# Chart 5: forecast error by method (lower is better)
names = list(results_b)
maes = [results_b[n][0] for n in names]
fig, ax = plt.subplots(figsize=(7, 4))
colors = [GRAY, GRAY, BLUE, BLUE]
ax.barh(names, maes, color=colors)
ax.invert_yaxis()
ax.set_xlabel("Mean absolute error in win % on held-out later seasons (lower is better)")
ax.set_title("Model B: forecasting next season's win %")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "model_b_forecast_error.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Save the summary
# ---------------------------------------------------------------------------
(OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nSaved charts and summary.md to {OUT.resolve()}")
