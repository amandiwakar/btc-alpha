#!/usr/bin/env python3
"""BTC HMM Regime Validation"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from scipy import stats
import warnings, os
warnings.filterwarnings("ignore")

WDIR = "/Users/amandiwakar/.openclaw/workspace/btc-alpha"
os.chdir(WDIR)

# ── 1. Fetch data ──
print("Fetching BTC daily data...")
df = yf.download("BTC-USD", start="2020-01-01", interval="1d", progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df.dropna()
df.to_parquet("data/btc_ohlcv.parquet")
print(f"Got {len(df)} daily bars: {df.index[0].date()} → {df.index[-1].date()}")

# ── 2. Features ──
close = df["Close"].astype(float)
volume = df["Volume"].astype(float)
log_ret = np.log(close / close.shift(1))

# Realized vol: 14-day rolling std, annualized
real_vol = log_ret.rolling(14).std() * np.sqrt(365)

# Trend strength (efficiency ratio): 6-day window
def efficiency_ratio(s, window=6):
    net = (s - s.shift(window)).abs()
    path = s.diff().abs().rolling(window).sum()
    return net / path.replace(0, np.nan)

trend = efficiency_ratio(close, 6)

# Volume ratio
vol_ratio = volume / volume.rolling(20).mean()

features = pd.DataFrame({"real_vol": real_vol, "trend": trend, "vol_ratio": vol_ratio}, index=df.index).dropna()
print(f"Feature matrix: {len(features)} rows, 3 cols")

# Align close/log_ret with features
close_f = close.loc[features.index]
log_ret_f = log_ret.loc[features.index]

# ── 3. Fit HMM ──
X = features.values
split = int(len(X) * 0.7)
X_train, X_test = X[:split], X[split:]

results = {}
for n in [2, 3, 4]:
    model = GaussianHMM(n_components=n, covariance_type="diag", n_iter=200, random_state=42)
    model.fit(X_train)
    ll_train = model.score(X_train)
    ll_test = model.score(X_test)
    k = n * n + 2 * n * X.shape[1] - 1  # free params
    bic = -2 * ll_train * len(X_train) + k * np.log(len(X_train))
    aic = -2 * ll_train * len(X_train) + 2 * k
    results[n] = {"model": model, "bic": bic, "aic": aic, "ll_test": ll_test}
    print(f"  {n}-state: BIC={bic:.1f}, AIC={aic:.1f}, test_ll={ll_test:.1f}")

best_n = min(results, key=lambda n: results[n]["bic"])
model = results[best_n]["model"]
print(f"\nBest by BIC: {best_n}-state")

# Refit on full data for analysis
model_full = GaussianHMM(n_components=3, covariance_type="diag", n_iter=200, random_state=42)
model_full.fit(X)
states = model_full.predict(X)
posteriors = model_full.predict_proba(X)

# ── Label states by mean forward return ──
fwd_ret = log_ret_f.shift(-1).values  # 1-day forward return
state_mean_ret = {}
for s in range(3):
    mask = states == s
    rets = fwd_ret[mask]
    state_mean_ret[s] = np.nanmean(rets)

sorted_states = sorted(state_mean_ret, key=lambda s: state_mean_ret[s])
label_map = {sorted_states[0]: "bear", sorted_states[1]: "consolidation", sorted_states[2]: "bull"}
labels = [label_map[s] for s in states]
label_arr = np.array(labels)

colors_map = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}
state_colors = [colors_map[l] for l in labels]

# ── 4. Validation metrics ──
# State persistence
def state_runs(states):
    runs = []
    current, count = states[0], 1
    for s in states[1:]:
        if s == current:
            count += 1
        else:
            runs.append((current, count))
            current, count = s, 1
    runs.append((current, count))
    return runs

runs = state_runs(states)
duration_by_label = {"bull": [], "consolidation": [], "bear": []}
for s, c in runs:
    duration_by_label[label_map[s]].append(c)

# Transition latency (bull→bear): count bars between bull exit and bear entry
transitions_bull_bear = []
for i in range(1, len(states)):
    if label_map[states[i]] == "bear" and label_map[states[i-1]] != "bear":
        # look back for last bull
        for j in range(i-1, -1, -1):
            if label_map[states[j]] == "bull":
                transitions_bull_bear.append(i - j)
                break

# Posterior confidence
max_post = posteriors.max(axis=1)
pct_confident = (max_post > 0.8).mean() * 100

# Forward returns by state
fwd_ret_by_state = {}
for name in ["bull", "consolidation", "bear"]:
    mask = label_arr == name
    r = fwd_ret[mask]
    r = r[~np.isnan(r)]
    fwd_ret_by_state[name] = r

# Emission params
print("\n── Emission means (real_vol, trend, vol_ratio) ──")
for s in range(3):
    print(f"  State {s} ({label_map[s]}): means={model_full.means_[s].round(4)}, vars={model_full.covars_[s].round(6)}")

print("\n── Transition matrix ──")
print(np.round(model_full.transmat_, 3))

# ── 5. Plots ──
dates = features.index

# --- Plot 1: btc_regime_structure.png ---
fig = plt.figure(figsize=(18, 16))
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.3)

# (1) Price with regime overlay
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(dates, close_f.values, color="black", linewidth=0.5, alpha=0.8)
for name, color in colors_map.items():
    mask = label_arr == name
    ax1.fill_between(dates, close_f.values.min(), close_f.values.max(), where=mask, alpha=0.15, color=color, label=name)
ax1.set_title("BTC Price with HMM Regime Overlay", fontsize=12)
ax1.set_ylabel("Price (USD)")
ax1.legend(loc="upper left")
ax1.set_yscale("log")

# (2) Feature distributions by state
feat_names = ["real_vol", "trend", "vol_ratio"]
for i, fn in enumerate(feat_names):
    ax = fig.add_subplot(gs[1, i]) if i < 2 else fig.add_subplot(gs[2, 0])
    for name, color in colors_map.items():
        mask = label_arr == name
        vals = features[fn].values[mask]
        ax.hist(vals, bins=40, alpha=0.5, color=color, label=name, density=True)
    ax.set_title(f"{fn} by state")
    ax.legend(fontsize=8)

# (3) Posterior probabilities
ax3 = fig.add_subplot(gs[2, 1])
for s in range(3):
    ax3.plot(dates, posteriors[:, s], alpha=0.7, label=label_map[s], color=colors_map[label_map[s]], linewidth=0.5)
ax3.set_title("Posterior P(state) over time")
ax3.legend(fontsize=8)

# (4) Transition matrix heatmap
ax4 = fig.add_subplot(gs[3, 0])
ordered = [sorted_states[2], sorted_states[1], sorted_states[0]]  # bull, consol, bear
ordered_labels = [label_map[s] for s in ordered]
tm = model_full.transmat_[np.ix_(ordered, ordered)]
im = ax4.imshow(tm, cmap="YlOrRd", vmin=0, vmax=1)
ax4.set_xticks(range(3)); ax4.set_xticklabels(ordered_labels, fontsize=9)
ax4.set_yticks(range(3)); ax4.set_yticklabels(ordered_labels, fontsize=9)
for ii in range(3):
    for jj in range(3):
        ax4.text(jj, ii, f"{tm[ii,jj]:.2f}", ha="center", va="center", fontsize=11)
ax4.set_title("Transition Matrix")
plt.colorbar(im, ax=ax4, fraction=0.046)

# State duration bars
ax5 = fig.add_subplot(gs[3, 1])
for name, color in colors_map.items():
    if duration_by_label[name]:
        ax5.bar(name, np.mean(duration_by_label[name]), color=color, alpha=0.7)
        ax5.errorbar(name, np.mean(duration_by_label[name]), yerr=np.std(duration_by_label[name]), color="black", capsize=5)
ax5.set_ylabel("Mean duration (days)")
ax5.set_title("Mean State Duration")

fig.savefig("outputs/btc_regime_structure.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Plot 2: btc_regime_returns.png ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Return distributions
for name, color in colors_map.items():
    r = fwd_ret_by_state[name]
    axes[0].hist(r, bins=50, alpha=0.5, color=color, label=f"{name} (μ={r.mean()*100:.2f}%)", density=True)
axes[0].set_title("Forward Return Distribution by State")
axes[0].legend()
axes[0].set_xlabel("1-day log return")

# Mean return with CI
names = ["bull", "consolidation", "bear"]
means = [fwd_ret_by_state[n].mean()*252*100 for n in names]
sems = [fwd_ret_by_state[n].std()/np.sqrt(len(fwd_ret_by_state[n]))*252*100 for n in names]
bars = axes[1].bar(names, means, color=[colors_map[n] for n in names], alpha=0.7)
axes[1].errorbar(names, means, yerr=[1.96*s for s in sems], fmt="none", color="black", capsize=5)
axes[1].set_title("Annualized Mean Return by State (±95% CI)")
axes[1].set_ylabel("Annualized return (%)")
axes[1].axhline(0, color="gray", linestyle="--", alpha=0.5)

# Duration histogram
for name, color in colors_map.items():
    if duration_by_label[name]:
        axes[2].hist(duration_by_label[name], bins=20, alpha=0.5, color=color, label=name)
axes[2].set_title("State Duration Histogram")
axes[2].set_xlabel("Duration (days)")
axes[2].legend()

fig.savefig("outputs/btc_regime_returns.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Plot 3: btc_regime_validation.png ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# BIC comparison
ns = [2, 3, 4]
bics = [results[n]["bic"] for n in ns]
axes[0].bar([str(n) for n in ns], bics, color=["#3498db", "#2ecc71", "#9b59b6"])
axes[0].set_title("BIC by Number of States")
axes[0].set_xlabel("States"); axes[0].set_ylabel("BIC")

# Transition latency
if transitions_bull_bear:
    axes[1].hist(transitions_bull_bear, bins=20, color="#e74c3c", alpha=0.7)
    axes[1].axvline(np.mean(transitions_bull_bear), color="black", linestyle="--", label=f"mean={np.mean(transitions_bull_bear):.1f}")
    axes[1].legend()
axes[1].set_title("Bull→Bear Transition Latency (bars)")
axes[1].set_xlabel("Bars between last bull and bear entry")

# Vol by state over time
ax3 = axes[2]
for name, color in colors_map.items():
    mask = label_arr == name
    ax3.scatter(dates[mask], features["real_vol"].values[mask], c=color, alpha=0.3, s=3, label=name)
ax3.set_title("Realized Vol by State Over Time")
ax3.legend(markerscale=5)

fig.savefig("outputs/btc_regime_validation.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Summary ──
# State separation: check overlap via silhouette-like metric
from sklearn.metrics import silhouette_score
try:
    sil = silhouette_score(X, states)
    sep = "CLEAR" if sil > 0.4 else "MODERATE" if sil > 0.2 else "WEAK"
except:
    sil = 0
    sep = "UNKNOWN"

mean_dur = {n: np.mean(d) for n, d in duration_by_label.items()}
trans_mean = np.mean(transitions_bull_bear) if transitions_bull_bear else float("nan")
trans_med = np.median(transitions_bull_bear) if transitions_bull_bear else float("nan")

ann_ret = {n: fwd_ret_by_state[n].mean()*252*100 for n in names}

verdict = "PROCEED" if sep in ["CLEAR", "MODERATE"] and pct_confident > 50 else "CAUTION" if pct_confident > 30 else "ABORT"

print(f"""
REGIME VALIDATION SUMMARY
========================
BIC: 2-state={results[2]['bic']:.0f}, 3-state={results[3]['bic']:.0f}, 4-state={results[4]['bic']:.0f} → Best: {best_n} states
Silhouette score: {sil:.3f}
State separation: {sep}
Mean state duration: bull={mean_dur['bull']:.1f}d, consolidation={mean_dur['consolidation']:.1f}d, bear={mean_dur['bear']:.1f}d
Transition latency (bull→bear): mean={trans_mean:.1f} bars, median={trans_med:.1f} bars
Posterior confidence: {pct_confident:.1f}% of bars have max P(state) > 0.8
Forward returns by state: bull={ann_ret['bull']:+.1f}%, consolidation={ann_ret['consolidation']:+.1f}%, bear={ann_ret['bear']:+.1f}%
VERDICT: {verdict}
""")
print("Plots saved to outputs/")
