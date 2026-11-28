"""
Run: python 02_coordination.py out/posts_clean.csv out/
"""
import sys, os, re, unicodedata
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = sys.argv[1] if len(sys.argv) > 1 else "out/posts_clean.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)

SIM = 0.8          # cosine threshold for "near-duplicate"
N_PERM = 500       # permutations for null tests
WINDOWS = [60, 300, 900, 3600]   # seconds
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(DATA, parse_dates=["ts"])
df["text_norm"] = df.text_norm.fillna("")
df["name"] = df.user_name.map(lambda s: unicodedata.normalize("NFKC", s))  # plain letters
# two accounts are called "Iran Military", add id tail to tell them apart
dup = df.groupby("name").user_id.nunique()
dup = dup[dup > 1].index
df["label"] = np.where(df.name.isin(dup), df.name + " (" + df.user_id.astype(str).str[-4:] + ")", df.name)
df["t"] = df.ts.values.astype("datetime64[s]").astype("int64")
lab = df.drop_duplicates("user_id").set_index("user_id").label
print("Posts:", len(df), "| accounts:", df.user_id.nunique())

# ---------------------------------------------------------------- 2. Near-duplicate texts
print("\n=== 2. NEAR-DUPLICATE TEXTS (cosine >= %.1f) ===" % SIM)
sub = df[df.text_norm.str.len() >= 15].reset_index(drop=True)   # skip very short texts
X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(sub.text_norm)
S = cosine_similarity(X)
np.fill_diagonal(S, 0)
ii, jj = np.where(np.triu(S >= SIM, 1))
uid, ts = sub.user_id.values, sub.t.values
cross = uid[ii] != uid[jj]
ci, cj = ii[cross], jj[cross]
print("Posts used:", len(sub))
print("Near-dup pairs:", len(ii), "| same account:", (~cross).sum(), "| different accounts:", cross.sum())
gap = np.abs(ts[ci] - ts[cj])
print("Median time gap between cross-account near-dups: %.1f days" % (np.median(gap) / 86400))

# ---------------------------------------------------------------- 3. Are near-dups close in time? (3 null models)
print("\n=== 3. TIMING OF CROSS-ACCOUNT NEAR-DUPS vs NULL MODELS ===")
day_groups = [np.where(sub.ts.dt.date.values == d)[0] for d in sub.ts.dt.date.unique()]
hour_groups = [np.where(sub.ts.dt.floor("h").values == h)[0] for h in sub.ts.dt.floor("h").unique()]
acc_idx = pd.factorize(uid)[0]
n_acc = acc_idx.max() + 1

def shuffle_in_groups(groups):
    # mix timestamps between posts inside the same day (or hour)
    t = ts.copy()
    for g in groups:
        t[g] = ts[rng.permutation(g)]
    return t

def shift_accounts(max_days=3):
    # move each account as a whole by a few days, keeps its bursts and daily schedule
    ks = rng.integers(-max_days, max_days + 1, n_acc)
    return ts + ks[acc_idx] * 86400

def counts(t):
    g = np.abs(t[ci] - t[cj])
    return [(g <= w).sum() for w in WINDOWS]

obs = counts(ts)
null = {}
for name, fn in [("shuffle within day", lambda: shuffle_in_groups(day_groups)),
                 ("shuffle within hour", lambda: shuffle_in_groups(hour_groups)),
                 ("shift accounts +-3 days", shift_accounts)]:
    null[name] = np.array([counts(fn()) for _ in range(N_PERM)])
rows = []
for name, arr in null.items():
    for k, w in enumerate(WINDOWS):
        rows.append(dict(null_model=name, window_min=w // 60, observed=obs[k],
                         null_mean=arr[:, k].mean().round(1), null_p95=np.percentile(arr[:, k], 95),
                         p_more_than_chance=((arr[:, k] >= obs[k]).sum() + 1) / (N_PERM + 1)))
print(pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------- 4. Template spread
print("\n=== 4. TEMPLATE 'People of Iran raise their voices...' ===")
tn = df.text_norm
df["tpl"] = tn.str.contains("people of iran") & tn.str.contains("voice")
tpl = (df.groupby("user_id")
         .agg(n_posts=("post_id", "size"), tpl_posts=("tpl", "sum"),
              first_tpl=("ts", lambda s: s[df.loc[s.index, "tpl"]].min())))
tpl["tpl_share"] = (tpl.tpl_posts / tpl.n_posts).round(2)
tpl["label"] = lab
print("Template posts:", df.tpl.sum(), "| accounts using it:", (tpl.tpl_posts > 0).sum())
print(tpl[tpl.tpl_posts > 0].sort_values("first_tpl")[["label", "n_posts", "tpl_posts", "tpl_share", "first_tpl"]].to_string())

# ---------------------------------------------------------------- 5. Shared fingerprints
print("\n=== 5. SHARED FINGERPRINTS (same typos / same exact text) ===")
df["fp_freelran"] = tn.str.contains("freelran")            # "I" typed as "l" in #FreeIran
df["fp_glued"] = tn.str.startswith("iranpeople")           # "Iran" glued to "People"
df["fp_singular"] = tn.str.contains(r"human right(?!s)")   # "human right" without s
for c in ["fp_freelran", "fp_glued", "fp_singular"]:
    print(c, "-> posts:", df[c].sum(), "| accounts:", df[df[c]].user_id.nunique())
shared = (df[tn != ""].groupby("text_norm")
            .agg(n_posts=("post_id", "size"), n_acc=("user_id", "nunique"),
                 accounts=("label", lambda x: ", ".join(sorted(set(x))[:4]))))
shared = shared[shared.n_acc >= 2].sort_values("n_acc", ascending=False)
shared.index = shared.index.str.slice(0, 70)
print("Exact texts used by 2+ accounts:", len(shared))
print(shared.head(8).to_string())

# ---------------------------------------------------------------- 6. Account schedules and bursts
print("\n=== 6. ACCOUNT SCHEDULES AND BURSTS ===")
sched = []
for uid_, g in df.sort_values("ts").groupby("user_id"):
    n = len(g)
    gaps = np.diff(g.t.values)
    r = dict(user_id=uid_, burst_share_60s=round((gaps <= 60).sum() / n, 2) if n > 1 else np.nan)
    # biggest number of posts inside any 10 min window
    t_ = g.t.values; j = 0; best = 1
    for i in range(n):
        while t_[i] - t_[j] > 600:
            j += 1
        best = max(best, i - j + 1)
    r["max_posts_10min"] = best
    hc = np.bincount(g.ts.dt.hour, minlength=24)
    r["top2_hour_share"] = round(np.sort(hc)[-2:].sum() / n, 2)
    mins = g.ts.dt.minute.values
    r["top_minute"] = int(np.bincount(mins, minlength=60).argmax())
    r["top_minute_share"] = round(np.bincount(mins, minlength=60).max() / n, 2)
    if n >= 15:
        # Monte Carlo: how often does a random clock give a top minute this strong?
        sim = np.array([np.bincount(rng.integers(0, 60, n), minlength=60).max() / n for _ in range(2000)])
        r["minute_p"] = ((sim >= r["top_minute_share"]).sum() + 1) / 2001
    sched.append(r)
sched = pd.DataFrame(sched).set_index("user_id")
sched["label"] = lab
print(sched.sort_values("burst_share_60s", ascending=False).head(6)[["label", "burst_share_60s", "max_posts_10min"]].to_string())
print(sched.dropna(subset=["minute_p"]).sort_values("minute_p").head(4)[["label", "top_minute", "top_minute_share", "minute_p"]].to_string())
va = df[df.name == "Viral Army 01"]
va18 = va[va.ts.dt.minute == 18]
print("Viral Army 01 posts at minute :18 -> hours:", sorted(int(h) for h in va18.ts.dt.hour.unique()))

# ---------------------------------------------------------------- 7. Pair scan: posts within 60 s (any text)
print("\n=== 7. PAIRS OF ACCOUNTS POSTING WITHIN 60 SECONDS ===")
by_acc = {u: np.sort(g.t.values) for u, g in df.groupby("user_id") if len(g) >= 3}
def one_side(a, b, w=60):
    # posts in a that have a post in b within w seconds
    idx = np.searchsorted(b, a)
    left = np.abs(a - b[np.clip(idx - 1, 0, len(b) - 1)])
    right = np.abs(a - b[np.clip(idx, 0, len(b) - 1)])
    return a[np.minimum(left, right) <= w]

def close_events(a, b, w=60):
    # count both directions so the order of a and b does not matter
    return np.concatenate([one_side(a, b, w), one_side(b, a, w)])
shifts = [k for k in range(-25, 26) if k != 0]
pair_rows = []
ids = list(by_acc)
for x in range(len(ids)):
    for y in range(x + 1, len(ids)):
        a, b = by_acc[ids[x]], by_acc[ids[y]]
        ev = close_events(a, b)
        if len(ev) < 3:
            continue
        nulls = np.array([len(close_events(a, b + k * 86400)) for k in shifts])
        ev_sorted = np.sort(ev)
        episodes = 1 + (np.diff(ev_sorted) > 600).sum()   # merge events closer than 10 min
        pair_rows.append(dict(acc_a=lab[ids[x]], acc_b=lab[ids[y]], a=ids[x], b=ids[y],
                              close_posts=len(ev), episodes=episodes,
                              days=len(set(pd.to_datetime(ev_sorted, unit="s").date)),
                              null_mean=nulls.mean().round(2),
                              p_shift=((nulls >= len(ev)).sum() + 1) / (len(shifts) + 1)))
pairs = pd.DataFrame(pair_rows).sort_values("p_shift") if pair_rows else pd.DataFrame()
print("Pairs with >=3 close posts:", len(pairs))
if len(pairs):
    print(pairs.drop(columns=["a", "b"]).head(8).to_string(index=False))

if len(pairs):
    pairs.to_csv(os.path.join(OUT, "pairs_close60.csv"), index=False)   # used in step 3

# ---------------------------------------------------------------- 8. Network of content similarity
print("\n=== 8. NETWORK ===")
n_posts = sub.groupby("user_id").size()
w = pd.Series(list(zip(uid[ci], uid[cj]))).map(lambda p: tuple(sorted(p))).value_counts()
G = nx.Graph()
for (a, b), c in w.items():
    G.add_edge(a, b, weight=c / np.sqrt(n_posts[a] * n_posts[b]), raw=c)
comms = nx.community.louvain_communities(G, weight="weight", seed=42)
comm_of = {u: k for k, cs in enumerate(sorted(comms, key=len, reverse=True)) for u in cs}
print("Accounts in network:", G.number_of_nodes(), "| edges:", G.number_of_edges(), "| communities:", len(comms))
for k in range(len(comms)):
    members = [lab[u] for u, c in comm_of.items() if c == k]
    print("  community", k, "(%d):" % len(members), ", ".join(members[:8]), "..." if len(members) > 8 else "")

# ---------------------------------------------------------------- 9. Figures
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))

# (a) observed vs null, near-dup pairs close in time
arr = null["shift accounts +-3 days"]
xs = np.arange(len(WINDOWS))
ax[0, 0].bar(xs - 0.2, obs, 0.4, label="observed", color="#c53030")
ax[0, 0].bar(xs + 0.2, arr.mean(0), 0.4, label="null mean (account shift)", color="#718096",
             yerr=[arr.mean(0) - np.percentile(arr, 2.5, 0), np.percentile(arr, 97.5, 0) - arr.mean(0)], capsize=3)
ax[0, 0].set_xticks(xs); ax[0, 0].set_xticklabels(["1 min", "5 min", "15 min", "60 min"])
ax[0, 0].set_title("Cross-account near-duplicates posted close in time")
ax[0, 0].set_ylabel("number of post pairs"); ax[0, 0].legend()

# (b) template adoption
ft = tpl[tpl.tpl_posts > 0].first_tpl.sort_values()
ax[0, 1].step(ft.values, np.arange(1, len(ft) + 1), where="post", color="#2b6cb0")
ax[0, 1].set_title("Template: cumulative number of accounts using it")
ax[0, 1].tick_params(axis="x", rotation=30)

# (c) minute of hour, Viral Army 01
mc = np.bincount(va.ts.dt.minute, minlength=60)
ax[1, 0].bar(range(60), mc, color="#2b6cb0")
ax[1, 0].axhline(len(va) / 60, color="k", ls="--", lw=1, label="uniform expectation")
ax[1, 0].set_title("Viral Army 01: posts by minute of the hour")
ax[1, 0].set_xlabel("minute"); ax[1, 0].legend()

# (d) burst share
bs = sched.sort_values("burst_share_60s", ascending=False).head(10).iloc[::-1]
ax[1, 1].barh(bs.label.str.slice(0, 22), bs.burst_share_60s, color="#2b6cb0")
ax[1, 1].set_title("Share of posts made <=60 s after the account's previous post")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "coordination_overview.png"), dpi=130)

# network picture
plt.figure(figsize=(12, 9))
# the biggest community is almost a full clique, so put each community on its own circle
pos = {}
centers = [(0, 0), (4.2, 0.5), (1.5, -3.6), (-3.5, -3), (-4, 2)]
for k in range(len(comms)):
    members = sorted([u for u, c in comm_of.items() if c == k], key=lambda u: -n_posts.get(u, 0))
    r = 1.6 if len(members) > 8 else 0.9
    for m, u in enumerate(members):
        ang = 2 * np.pi * m / len(members)
        pos[u] = (centers[k % len(centers)][0] + r * np.cos(ang), centers[k % len(centers)][1] + r * np.sin(ang))
wts = [d["weight"] for *_, d in G.edges(data=True)]
cut = np.percentile(wts, 40)                                              # draw only the stronger edges
strong = [e for e in G.edges if G.edges[e]["weight"] >= cut]
colors = [comm_of[u] for u in G.nodes]
nx.draw_networkx_edges(G, pos, edgelist=strong, alpha=0.2, width=0.7)
nx.draw_networkx_nodes(G, pos, node_color=colors, cmap="tab10", vmin=0, vmax=9,
                       node_size=[40 + 6 * n_posts[u] for u in G.nodes])
if len(pairs):
    hot = pairs[(pairs.p_shift <= 0.05) & (pairs.close_posts >= 3)]
    nx.draw_networkx_edges(G, pos, edgelist=[(r.a, r.b) for r in hot.itertuples() if G.has_edge(r.a, r.b)],
                           edge_color="red", width=3)
# the plot font has no Bengali letters, so show a placeholder for that one name
plot_name = lambda s: "[Bengali name]" if re.search(r"[\u0980-\u09FF]", s) else s[:18]
nx.draw_networkx_labels(G, pos, {u: plot_name(lab[u]) for u in G.nodes}, font_size=7,
                        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=0.5))
plt.title("Content-similarity network (colour = community, red = posts within 60 s)\n"
          "only accounts with at least one near-duplicate partner are shown")
plt.axis("off"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "network.png"), dpi=130)

# ---------------------------------------------------------------- 10. Save indicators per account
ind = tpl.drop(columns=["label"]).join(sched.drop(columns=["label"]))
ind.insert(0, "account", lab)
ind["id_starts_61"] = ind.index.astype(str).str.startswith("61")
fp = df.groupby("user_id")[["fp_freelran", "fp_glued", "fp_singular"]].any()
ind = ind.join(fp)
ind["n_neardup_partners"] = pd.Series({u: G.degree(u) if u in G else 0 for u in ind.index})
ind["community"] = pd.Series(comm_of).astype("Int64")   # empty for accounts with no near-dup partners
if len(pairs):
    hot = pairs[(pairs.p_shift <= 0.05) & (pairs.close_posts >= 3)]
    partners = {}
    for r in hot.itertuples():
        partners.setdefault(r.a, []).append(r.acc_b); partners.setdefault(r.b, []).append(r.acc_a)
    ind["sync_60s_partners"] = pd.Series({u: "; ".join(v) for u, v in partners.items()})
ind.reset_index().to_csv(os.path.join(OUT, "account_indicators.csv"), index=False)
print("\nSaved: coordination_overview.png, network.png, account_indicators.csv")
