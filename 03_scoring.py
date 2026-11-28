"""
Run: python 03_scoring.py out/
"""
import sys, os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

OUT = (sys.argv[1] if len(sys.argv) > 1 else "out").rstrip("/\\")

# stop early with a clear message if a file from the earlier steps is missing
for f in ["posts_clean.csv", "account_indicators.csv", "pairs_close60.csv"]:
    if not os.path.exists(os.path.join(OUT, f)):
        sys.exit(f"Missing {f} in {OUT}. Run 01_eda.py and then the latest 02_coordination.py first.")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 70)
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(f"{OUT}/posts_clean.csv", parse_dates=["ts"])
df["text_norm"] = df.text_norm.fillna("")
df["t"] = df.ts.values.astype("datetime64[s]").astype("int64")
# words without hashtags, to ignore posts that are only hashtags
df["words"] = df.text_norm.map(lambda s: len([w for w in s.split() if not w.startswith("#")]))
ind = pd.read_csv(f"{OUT}/account_indicators.csv").set_index("user_id")
pairs = pd.read_csv(f"{OUT}/pairs_close60.csv")
lab = ind.account
reactions = df.groupby("user_id").reactions.sum()

# ---------------------------------------------------------------- 2. Fixed (not tuned) base settings
BASE = dict(
    rare_max_acc=3,      # a text is "rare" if 2-3 accounts use it (the generic template has 12)
    rare_min_posts=4,    # and it is used in 4+ posts (one-off matches are too easy by chance)
    cs_min_posts=2,      # own posts in rare texts needed for the lower level (1 post = one-off)
    cs_strong_posts=10,  # own posts in rare texts needed for the higher level
    tpl_min=10,          # posts with the generic template needed for the generic level
    burst_thr=0.35,      # share of posts made <=60 s after the previous post
    burst_n=9,           # and at least this many posts inside one 10 min window
    min_posts_auto=15,   # minimum posts to judge a schedule
    weights=(1, 1, 1, 1),
)
MIN_POSTS_FLAG = 5       # below this we say "insufficient data"

def bh(p):
    # Benjamini-Hochberg q-values
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

# ---------------------------------------------------------------- 3. Timing family (from step 2 pairs)
sub = df[df.text_norm.str.len() >= 15].reset_index(drop=True)
S = cosine_similarity(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(sub.text_norm))
cand = pairs[(pairs.p_shift <= 0.05) & (pairs.close_posts >= 3)].copy()

def neardup_close(a, b):
    # post pairs from a and b that are <=60 s apart AND have near-identical text
    ia = np.where(sub.user_id == a)[0]; ib = np.where(sub.user_id == b)[0]
    n = 0
    for i in ia:
        for j in ib:
            if abs(sub.t[i] - sub.t[j]) <= 60 and S[i, j] >= 0.8:
                n += 1
    return n

cand["neardup_close"] = [neardup_close(r.a, r.b) for r in cand.itertuples()]
# level 2 = identical texts posted seconds apart, level 1 = repeated on 2+ days, else only noted
cand["level"] = np.where(cand.neardup_close >= 2, 2, np.where(cand.days >= 2, 1, 0))
print("=== TIMING PAIRS ===")
print(cand.drop(columns=["a", "b"]).to_string(index=False))
timing, weak_timing = {}, {}
for r in cand.itertuples():
    for me, other in [(r.a, r.acc_b), (r.b, r.acc_a)]:
        if r.level == 0:
            weak_timing.setdefault(me, []).append(f"{other} ({r.close_posts} posts, p={r.p_shift:.2f}, different texts)")
            continue
        d = timing.setdefault(me, dict(level=0, partners=[], close_posts=0, days=0, p=1.0, neardup=0))
        d["level"] = max(d["level"], r.level); d["partners"].append(other)
        d["close_posts"] += r.close_posts; d["days"] = max(d["days"], r.days)
        d["p"] = min(d["p"], r.p_shift); d["neardup"] += r.neardup_close

# ---------------------------------------------------------------- 4. Content-specific family (rare shared texts)
txt = (df[df.words >= 5].groupby(["text_norm", "user_id"]).size().rename("cnt").reset_index())
txt["n_acc"] = txt.groupby("text_norm").user_id.transform("nunique")
txt["n_posts"] = txt.groupby("text_norm").cnt.transform("sum")

def rare_texts(P):
    return txt[(txt.n_acc >= 2) & (txt.n_acc <= P["rare_max_acc"]) & (txt.n_posts >= P["rare_min_posts"])]

# ---------------------------------------------------------------- 5. Levels for every account
def levels(P):
    L = pd.DataFrame(index=ind.index)
    L["timing"] = pd.Series({u: d["level"] for u, d in timing.items()}).reindex(L.index).fillna(0)
    rt = rare_texts(P)
    own = rt.groupby("user_id").cnt.sum().reindex(L.index).fillna(0)
    L["rare_own_posts"] = own
    L["content_specific"] = np.where(own >= P["cs_strong_posts"], 2, np.where(own >= P["cs_min_posts"], 1, 0))
    # automation: minute-of-hour concentration (BH corrected) and burst posting
    mp = ind.minute_p.dropna()
    q = pd.Series(bh(mp.values), index=mp.index).reindex(L.index)
    L["minute_q"] = q
    f_min = (q <= 0.05).fillna(False)
    f_burst = ((ind.n_posts >= P["min_posts_auto"]) & (ind.burst_share_60s >= P["burst_thr"])
               & (ind.max_posts_10min >= P["burst_n"]))
    L["flag_minute"], L["flag_burst"] = f_min, f_burst
    L["automation"] = f_min.astype(int) + f_burst.astype(int)
    L["content_generic"] = (ind.tpl_posts >= P["tpl_min"]).astype(int)
    return L, rt

def tiers(L, P):
    w = P["weights"]
    score = w[0] * L.timing + w[1] * L.content_specific + w[2] * L.automation + w[3] * L.content_generic
    specific = (L.timing > 0) | (L.content_specific > 0) | (L.automation > 0)
    t = pd.Series("Not flagged", index=L.index)
    t[(L.content_generic > 0) & ~specific] = "Not flagged (template reuse only)"
    t[specific & (score >= 1)] = "Weak"
    t[specific & (score >= 3)] = "Moderate"
    t[specific & (score >= 5)] = "Strong"
    t[ind.n_posts < MIN_POSTS_FLAG] = "Insufficient data (<5 posts)"
    return score, t

L, rt = levels(BASE)
score, tier = tiers(L, BASE)

# ---------------------------------------------------------------- 6. Sanity check on accounts with no content link
no_link = (L.content_specific == 0) & (L.content_generic == 0) & (ind.n_posts >= BASE["min_posts_auto"])
print("\n=== SANITY CHECK ===")
print("Accounts with 15+ posts and no content link:", int(no_link.sum()),
      "| of them with an automation flag:", int((L.automation[no_link] > 0).sum()))
print("Timing hits (p<=0.05, 3+ close posts) between two accounts that both have no content link:",
      int(sum(1 for r in cand.itertuples() if not (L.content_specific[r.a] or L.content_generic[r.a]
                                                   or L.content_specific[r.b] or L.content_generic[r.b]))),
      "of", len(cand))

# ---------------------------------------------------------------- 7. Sensitivity analysis
# change every threshold and weight inside a reasonable range and see who stays flagged
N_DRAWS = 1000
names = ["Strong", "Moderate", "Weak"]
res = {n: np.zeros(len(ind)) for n in names + ["ge_moderate"]}
for _ in range(N_DRAWS):
    P = dict(rare_max_acc=int(rng.integers(2, 5)), rare_min_posts=int(rng.integers(3, 6)),
             cs_min_posts=int(rng.integers(1, 4)), cs_strong_posts=int(rng.integers(5, 16)), tpl_min=int(rng.integers(5, 16)),
             burst_thr=float(rng.uniform(0.25, 0.45)), burst_n=int(rng.integers(8, 11)),
             min_posts_auto=15, weights=tuple(rng.uniform(0.5, 1.5, 4)))
    Ld, _ = levels(P)
    _, td = tiers(Ld, P)
    for n in names:
        res[n] += (td == n).values
    res["ge_moderate"] += td.isin(["Strong", "Moderate"]).values
stab = pd.DataFrame({k: v / N_DRAWS for k, v in res.items()}, index=ind.index)
stab["ge_weak"] = stab.Strong + stab.Moderate + stab.Weak

# ---------------------------------------------------------------- 8. Text for the CSV
def partners_via_rare(u):
    texts = rt[rt.user_id == u].text_norm
    others = rt[rt.text_norm.isin(texts) & (rt.user_id != u)].user_id.unique()
    return sorted(lab[o] for o in others)

MANUAL = {
    61586004731389: "Page name is about stoicism, but 89% of its posts are the Iran protest template (possibly repurposed page; page history needed).",
    61576771233174: "Page name is about cricket sarcasm, but 85% of its posts are the Iran protest template (possibly repurposed page; page history needed).",
}

def evidence(u):
    r, l = ind.loc[u], L.loc[u]
    parts = []
    if l.timing > 0:
        d = timing[u]
        parts.append(f"TIMING: posted within 60 s of {', '.join(sorted(set(d['partners'])))} "
                     f"({d['close_posts']} posts on {d['days']} day(s), p={d['p']:.2f}"
                     + (", near-identical texts" if l.timing == 2 else ", different texts") + ")")
    if l.content_specific > 0:
        parts.append(f"RARE SHARED TEXT: {int(l.rare_own_posts)} own post(s) in texts shared only with "
                     f"{', '.join(partners_via_rare(u))}")
    if l.flag_minute:
        parts.append(f"SCHEDULE: {r.top_minute_share:.0%} of posts at minute :{int(r.top_minute):02d} (BH q={l.minute_q:.3f})")
    if l.flag_burst:
        parts.append(f"BURSTS: {r.burst_share_60s:.0%} of posts <=60 s after previous, up to {int(r.max_posts_10min)} in 10 min")
    if r.tpl_posts > 0:
        parts.append(f"TEMPLATE: {int(r.tpl_posts)} posts ({r.tpl_share:.0%} of own), first on {str(r.first_tpl)[:10]}")
    fps = [n for n, c in [("#Freelran typo", "fp_freelran"), ("glued 'Iranpeople'", "fp_glued"),
                          ("'human right' without s", "fp_singular")] if r[c]]
    if fps:
        parts.append("TYPO FINGERPRINTS: " + ", ".join(fps))
    return " | ".join(parts)

def alternatives(u):
    l = L.loc[u]; a = []
    if l.timing > 0:
        a.append("one person may legitimately run both pages or use a cross-posting tool" +
                 (" (only one short episode)" if timing[u]["days"] == 1 else ""))
    if l.content_specific > 0 or l.content_generic > 0:
        a.append("independent pages may copy a viral template for engagement without a shared operator")
    if l.automation > 0:
        a.append("scheduling tools and bulk uploads are normal for page managers")
    return "; ".join(a)

def notes(u):
    n = [MANUAL.get(u, "")]
    if lab[u].startswith("Iran Military ("):
        n.append("Two different account IDs use the name 'Iran Military'.")
    if u in weak_timing:
        n.append("Weak timing hit, not scored: posted within 60 s of " + "; ".join(weak_timing[u]) + ".")
    return " ".join(x for x in n if x)

# ---------------------------------------------------------------- 9. Final tables
out = pd.DataFrame({
    "account_id": ind.index, "account_name": lab.values, "tier": tier.values, "score": score.values,
    "n_posts": ind.n_posts.values, "total_reactions": reactions.reindex(ind.index).values,
    "level_timing": L.timing.values, "level_rare_shared_text": L.content_specific.values,
    "level_automation": L.automation.values, "level_template_reuse": L.content_generic.values,
    "template_posts": ind.tpl_posts.values, "template_share": ind.tpl_share.values,
    "first_template_date": ind.first_tpl.values,
    "rare_text_own_posts": L.rare_own_posts.values,
    "rare_text_partners": [", ".join(partners_via_rare(u)) for u in ind.index],
    "timing_partners": [", ".join(sorted(set(timing[u]["partners"]))) if u in timing else "" for u in ind.index],
    "timing_p": [timing[u]["p"] if u in timing else np.nan for u in ind.index],
    "top_minute": ind.top_minute.values, "top_minute_share": ind.top_minute_share.values,
    "minute_q": L.minute_q.values, "burst_share_60s": ind.burst_share_60s.values,
    "max_posts_10min": ind.max_posts_10min.values,
    "typo_fingerprints": [", ".join(n for n, c in [("freelran", "fp_freelran"), ("glued_iranpeople", "fp_glued"),
                          ("human_right_no_s", "fp_singular")] if ind.loc[u, c]) for u in ind.index],
    "stability_strong": stab.Strong.values, "stability_ge_moderate": stab.ge_moderate.values,
    "stability_flagged": stab.ge_weak.values,
    "evidence": [evidence(u) for u in ind.index],
    "alternative_explanations": [alternatives(u) for u in ind.index],
    "context_notes": [notes(u) for u in ind.index],
})
order = {"Strong": 0, "Moderate": 1, "Weak": 2}
out["_o"] = out.tier.map(order).fillna(9)
out = out.sort_values(["_o", "score", "n_posts"], ascending=[True, False, False]).drop(columns="_o")
# utf-8-sig so Excel on Windows shows names like "Pᴀʀɪsᴀ Fᴀʟᴄᴏɴ" correctly
out.to_csv(f"{OUT}/all_accounts_scored.csv", index=False, encoding="utf-8-sig")
flagged = out[out.tier.isin(order)]

# short version for submission: only the columns a reviewer needs
short = pd.DataFrame({
    "account_id": flagged.account_id.astype(str),
    "account_name": flagged.account_name,
    "tier": flagged.tier,
    "score": flagged.score.round(0).astype(int),
    "posts": flagged.n_posts,
    "total_reactions": flagged.total_reactions,
    "timing_with_other_account": flagged.level_timing.astype(int),        # 0-2
    "rare_shared_text": flagged.level_rare_shared_text.astype(int),       # 0-2
    "automation": flagged.level_automation.astype(int),                   # 0-2
    "template_reuse": flagged.level_template_reuse.astype(int),           # 0-1
    "template_posts": flagged.template_posts.astype(int),
    "timing_partners": flagged.timing_partners,
    "rare_text_partners": flagged.rare_text_partners,
    "stays_flagged_pct": (flagged.stability_flagged * 100).round(0).astype(int),   # share of 1000 threshold variations
    "evidence": flagged.evidence,
    "alternative_explanations": flagged.alternative_explanations,
    "notes": flagged.context_notes,
})
short.to_csv(f"{OUT}/suspicious_accounts.csv", index=False, encoding="utf-8-sig")

print("\n=== RESULT ===")
print(out.tier.value_counts().to_string())
print()
print(flagged[["account_name", "tier", "score", "n_posts", "level_timing", "level_rare_shared_text",
               "level_automation", "level_template_reuse", "stability_strong", "stability_ge_moderate",
               "stability_flagged"]].round(2).to_string(index=False))

# ---------------------------------------------------------------- 10. Evidence matrix figure
show = out[out.tier.isin(list(order) + ["Not flagged (template reuse only)"])].copy()
cols = ["level_timing", "level_rare_shared_text", "level_automation", "level_template_reuse"]
M = show[cols].values.astype(float)
fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(show) + 2))
ax.imshow(M, cmap="Blues", vmin=0, vmax=2.4, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if M[i, j] > 0:
            ax.text(j, i, int(M[i, j]), ha="center", va="center", color="white" if M[i, j] == 2 else "black", fontsize=9)
def plot_name(s):
    if re.search(r"[\u0980-\u09FF]", s):
        return "[Bengali name]"
    return "lran (small L)" if s == "lran" else s[:30]   # this account name starts with a small L
short = lambda t: "reuse only" if "reuse only" in t else t
ylabels = [f"{plot_name(unicodedata.normalize('NFKC', n))}  [{short(t)}]  {sm:.0%}"
           for n, t, sm in zip(show.account_name, show.tier, show.stability_ge_moderate)]
ax.set_yticks(range(len(show))); ax.set_yticklabels(ylabels, fontsize=8)
ax.set_xticks(range(4))
ax.set_xticklabels(["Timing\nwith other account", "Rare shared\ntext", "Automation\nsignature", "Generic template\nreuse"], fontsize=8)
ax.xaxis.tick_top()
ax.set_title("Evidence by family (0-2). Label: tier and % of 1000 threshold variations giving at least Moderate",
             fontsize=9, pad=40)
plt.tight_layout()
plt.savefig(f"{OUT}/evidence_matrix.png", dpi=130)
print("\nSaved: suspicious_accounts.csv, all_accounts_scored.csv, evidence_matrix.png")
