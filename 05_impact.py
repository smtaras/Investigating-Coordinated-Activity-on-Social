"""
Run: python 05_impact.py out/
"""
import sys, os, unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT = (sys.argv[1] if len(sys.argv) > 1 else "out").rstrip("/\\")
for f in ["posts_clean.csv", "all_accounts_scored.csv", "posts_labeled.csv"]:
    if not os.path.exists(os.path.join(OUT, f)):
        sys.exit(f"Missing {f} in {OUT}. Run steps 1-4 first.")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
rng = np.random.default_rng(42)
N_BOOT = 2000

# ---------------------------------------------------------------- 1. Load
lab = pd.read_csv(f"{OUT}/posts_labeled.csv", parse_dates=["ts"])[["post_id", "account_name", "tier", "group", "ts", "narrative"]]
eng = pd.read_csv(f"{OUT}/posts_clean.csv")[["post_id", "user_id", "comments", "shares", "reactions", "video_views", "plays"]]
df = lab.merge(eng, on="post_id")
df["core"] = df.tier.isin(["Strong", "Moderate"])        # the stronger part of the flagged set
M = ["reactions", "comments", "shares", "video_views"]
GROUPS = ["Flagged", "Template reuse only", "Other accounts"]
COL = {"Flagged": "#c53030", "Template reuse only": "#dd6b20", "Other accounts": "#a0aec0"}
print("Posts:", len(df), "| accounts:", df.user_id.nunique())

# ---------------------------------------------------------------- 2. Scale: how much of the dataset
print("\n=== 1. SCALE (share of the whole dataset) ===")
tot = df[M].sum()
rows = []
for name, mask in [("Strong+Moderate (core)", df.core), ("All flagged", df.group == "Flagged"),
                   ("Template reuse only", df.group == "Template reuse only"), ("Other accounts", df.group == "Other accounts")]:
    d = df[mask]
    r = dict(group=name, accounts=d.user_id.nunique(), posts=len(d), share_posts=len(d) / len(df))
    for m in M:
        r[f"share_{m}"] = d[m].sum() / tot[m]
    rows.append(r)
scale = pd.DataFrame(rows)
print(scale.round(3).to_string(index=False))

# account-level bootstrap CI for the flagged share (accounts are the unit, not posts)
def share_ci(mask_acc, col):
    acc = df.groupby("user_id")[col].sum()
    flag = df.groupby("user_id").apply(lambda g: mask_acc(g).any())
    ids = acc.index.values; res = []
    for _ in range(N_BOOT):
        s = rng.choice(ids, len(ids))
        a, f = acc.loc[s].values, flag.loc[s].values
        res.append(a[f].sum() / a.sum() if a.sum() else np.nan)
    return np.nanpercentile(res, [2.5, 97.5])

print("\nFlagged share with account-level bootstrap 95% CI:")
for col in ["post_id", "reactions", "video_views"]:
    if col == "post_id":
        df["_one"] = 1; c = "_one"
    else:
        c = col
    lo, hi = share_ci(lambda g: (g.group == "Flagged"), c)
    est = df.loc[df.group == "Flagged", c].sum() / df[c].sum()
    print(f"  {col if col != 'post_id' else 'posts':12s} {est:.1%}  (95% CI {lo:.1%} - {hi:.1%})")

# ---------------------------------------------------------------- 3. Frequency
print("\n=== 2. FREQUENCY ===")
fl = df[df.group == "Flagged"]
days = fl.ts.dt.date.nunique()
print(f"Flagged accounts: {len(fl)} posts on {days} active days, {len(fl) / days:.1f} posts/day "
      f"(peak {fl.ts.dt.date.value_counts().max()} on {fl.ts.dt.date.value_counts().idxmax()})")
march = df[df.ts >= "2026-03-01"]
dshare = march.groupby(march.ts.dt.date).apply(lambda g: (g.group == "Flagged").mean())
print(f"Daily share of flagged posts in March: median {dshare.median():.0%}, range {dshare.min():.0%}-{dshare.max():.0%}")
per_acc = fl.groupby("account_name").agg(posts=("post_id", "size"), days=("ts", lambda s: s.dt.date.nunique()))
per_acc["posts_per_active_day"] = (per_acc.posts / per_acc.days).round(1)
print(per_acc.sort_values("posts_per_active_day", ascending=False).to_string())

# ---------------------------------------------------------------- 4. Concentration
print("\n=== 3. CONCENTRATION OF REACH ===")
acc = (df.groupby(["user_id", "account_name", "tier", "group"])
         .agg(posts=("post_id", "size"), reactions=("reactions", "sum"), comments=("comments", "sum"),
              shares=("shares", "sum"), video_views=("video_views", "sum"),
              median_reactions=("reactions", "median"))
         .reset_index().sort_values("reactions", ascending=False))
acc["share_of_all_reactions"] = acc.reactions / acc.reactions.sum()
acc["reactions_per_view"] = acc.reactions / acc.video_views.replace(0, np.nan)

def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())

print(f"Gini of reactions across accounts: {gini(acc.reactions):.2f}")
print(f"Top 2 accounts = {acc.reactions.head(2).sum() / acc.reactions.sum():.0%} of all reactions "
      f"({', '.join(acc.account_name.head(2))})")
for k in [1, 10, 50]:
    print(f"Top {k} posts = {df.reactions.nlargest(k).sum() / df.reactions.sum():.0%} of all reactions")
facc = acc[acc.group == "Flagged"]
print("\nInside the flagged group:")
print(facc[["account_name", "tier", "posts", "reactions", "share_of_all_reactions"]].round(3).to_string(index=False))
top = facc.iloc[0]
rest = df[(df.group == "Flagged") & (df.user_id != top.user_id)].reactions.sum()
print(f"Without {top.account_name}, flagged accounts hold {rest / (df.reactions.sum() - top.reactions):.0%} "
      f"of the remaining reactions (vs {facc.reactions.sum() / df.reactions.sum():.0%} with it)")
va = acc[acc.account_name == "Viral Army 01"].iloc[0]
print(f"Viral Army 01: {va.posts / len(df):.0%} of posts, {va.share_of_all_reactions:.1%} of reactions")

# ---------------------------------------------------------------- 5. Do flagged accounts get more engagement?
print("\n=== 4. ENGAGEMENT: FLAGGED vs OTHERS (account level) ===")
# posts of one account are not independent, so the account is the unit of comparison
big = acc[acc.posts >= 5].copy()
big["log_med"] = np.log10(big.median_reactions + 1)
a = big[big.group == "Flagged"].log_med; b = big[big.group != "Flagged"].log_med
u = stats.mannwhitneyu(a, b, alternative="two-sided")
obs = a.median() - b.median()
lab_ = (big.group == "Flagged").values; vals = big.log_med.values; perm = []
for _ in range(10000):
    p = rng.permutation(lab_)
    perm.append(np.median(vals[p]) - np.median(vals[~p]))
p_perm = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (len(perm) + 1)
print(f"Accounts with 5+ posts: flagged n={len(a)}, others n={len(b)}")
print(f"Median of account median reactions: flagged {10 ** a.median() - 1:.0f}, others {10 ** b.median() - 1:.0f}")
print(f"Mann-Whitney U={u.statistic:.0f}, p={u.pvalue:.3f} | label permutation p={p_perm:.3f}")
c = big[big.group == "Template reuse only"].log_med; o = big[big.group == "Other accounts"].log_med
print(f"(for context) template-only median {10 ** c.median() - 1:.0f} vs other accounts {10 ** o.median() - 1:.0f}, "
      f"Kruskal-Wallis across 3 groups p={stats.kruskal(a, c, o).pvalue:.3f}")

# within-account: does the protest template get more engagement than the same account's war posts?
w = df[df.narrative.isin(["PROTEST", "WAR"])]
cnt = w.groupby(["user_id", "narrative"]).size().unstack().fillna(0)
ok = cnt[(cnt.min(axis=1) >= 3)].index
med = w[w.user_id.isin(ok)].groupby(["user_id", "narrative"]).reactions.median().unstack()
wt = stats.wilcoxon(np.log1p(med.PROTEST), np.log1p(med.WAR))
print(f"\nWithin-account: protest vs war posts, {len(med)} accounts with 3+ of each, "
      f"protest higher in {(med.PROTEST > med.WAR).sum()}, Wilcoxon p={wt.pvalue:.2f}")

# ---------------------------------------------------------------- 6. Engagement anomaly check
print("\n=== 5. REACTIONS PER VIDEO VIEW (weak anomaly signal) ===")
rpv = acc[(acc.posts >= 5) & (acc.video_views > 1000)]
for g in GROUPS:
    x = rpv[rpv.group == g].reactions_per_view
    print(f"{g:22s} accounts={len(x):2d} median reactions/view={x.median():.2f} (IQR {x.quantile(.25):.2f}-{x.quantile(.75):.2f})")
x1 = rpv[rpv.group != "Other accounts"].reactions_per_view; x2 = rpv[rpv.group == "Other accounts"].reactions_per_view
print(f"Template users (flagged + reuse-only) vs others: Mann-Whitney p={stats.mannwhitneyu(x1, x2).pvalue:.3f}")

# ---------------------------------------------------------------- 7. Contribution to the protest narrative
print("\n=== 6. CONTRIBUTION TO THE PROTEST NARRATIVE ===")
pr = df[df.narrative == "PROTEST"]
for name, mask in [("Strong+Moderate", pr.core), ("All flagged", pr.group == "Flagged"),
                   ("Template reuse only", pr.group == "Template reuse only")]:
    print(f"{name:20s} {mask.mean():.0%} of protest posts, {pr[mask].reactions.sum() / pr.reactions.sum():.0%} of their reactions")

# ---------------------------------------------------------------- 8. Save tables
acc.to_csv(f"{OUT}/impact_by_account.csv", index=False)
scale.to_csv(f"{OUT}/impact_summary.csv", index=False)

# ---------------------------------------------------------------- 9. Figure
fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

# (a) share of posts vs share of reach, by group
labels = ["posts", "reactions", "comments", "shares", "video views"]
cols = ["share_posts", "share_reactions", "share_comments", "share_shares", "share_video_views"]
sub = scale.set_index("group").loc[["All flagged", "Template reuse only", "Other accounts"]]
x = np.arange(len(cols)); wd = 0.27
for i, (g, key) in enumerate(zip(sub.index, GROUPS)):
    bars = ax[0, 0].bar(x + (i - 1) * wd, sub.loc[g, cols] * 100, wd - 0.02, color=COL[key], label=g)
    for xb, v in zip(x + (i - 1) * wd, sub.loc[g, cols] * 100):
        ax[0, 0].text(xb, v + 0.8, f"{v:.0f}", ha="center", fontsize=7, color="#333")
ax[0, 0].set_xticks(x); ax[0, 0].set_xticklabels(labels)
ax[0, 0].set_ylabel("% of dataset total"); ax[0, 0].set_title("Share of posts vs share of engagement")
ax[0, 0].set_ylim(0, 66)
ax[0, 0].legend(fontsize=8, frameon=False, ncol=3, loc="upper center")

# (b) daily posts by group, March
dd = march.copy(); dd["day"] = dd.ts.dt.floor("D")
daily = pd.crosstab(dd.day, dd.group).reindex(columns=GROUPS).fillna(0)
bottom = np.zeros(len(daily))
for g in GROUPS:
    ax[0, 1].bar(daily.index, daily[g], bottom=bottom, color=COL[g], width=0.85, label=g, edgecolor="white", linewidth=0.5)
    bottom += daily[g].values
ax[0, 1].set_title("Posts per day by group (March 2026)"); ax[0, 1].tick_params(axis="x", rotation=30)
ax[0, 1].legend(fontsize=8, frameon=False)

# (c) accounts: posts vs total reactions (log-log)
for g in GROUPS:
    d = acc[acc.group == g]
    ax[1, 0].scatter(d.posts, d.reactions + 1, s=60, color=COL[g], label=g, edgecolor="white", linewidth=1.5)
# label only a few accounts, with hand-set offsets so names do not overlap
OFFS = {"The Human": (6, -10), "Zahra Kashmir": (-60, 5), "Viral Army 01": (-30, 8),
        "Stoic Habits": (-18, -13), "Moh Ismail": (6, -2), "Jet Diva": (6, 2)}
for r in acc.itertuples():
    if r.account_name in OFFS:
        ax[1, 0].annotate(r.account_name, (r.posts, r.reactions + 1), fontsize=7,
                          xytext=OFFS[r.account_name], textcoords="offset points")
ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log")
ax[1, 0].set_xlabel("posts (log)"); ax[1, 0].set_ylabel("total reactions + 1 (log)")
ax[1, 0].set_title("Activity is not reach: posts vs total reactions per account")
ax[1, 0].legend(fontsize=8, frameon=False)

# (d) cumulative share of reactions (Lorenz-style), accounts ranked by reactions
s = acc.sort_values("reactions", ascending=False)
cum = s.reactions.cumsum() / s.reactions.sum()
ax[1, 1].plot(np.arange(1, len(s) + 1), cum * 100, color="#2b6cb0", lw=2)
ax[1, 1].scatter(np.arange(1, len(s) + 1), cum * 100, c=[COL[g] for g in s.group], s=30, zorder=3, edgecolor="white")
ax[1, 1].axhline(50, color="#999", lw=0.8, ls="--")
ax[1, 1].set_xlabel("accounts ranked by total reactions"); ax[1, 1].set_ylabel("cumulative % of all reactions")
ax[1, 1].set_title(f"Reach is concentrated (Gini = {gini(acc.reactions):.2f})")
plt.tight_layout()
plt.savefig(f"{OUT}/impact_overview.png", dpi=130)
print("\nSaved: impact_by_account.csv, impact_summary.csv, impact_overview.png")
