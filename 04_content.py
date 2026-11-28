"""
Run: python 04_content.py out/
"""
import sys, os, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, cohen_kappa_score,
                             accuracy_score, f1_score, classification_report, confusion_matrix)

OUT = (sys.argv[1] if len(sys.argv) > 1 else "out").rstrip("/\\")
for f in ["posts_clean.csv", "all_accounts_scored.csv"]:
    if not os.path.exists(os.path.join(OUT, f)):
        sys.exit(f"Missing {f} in {OUT}. Run steps 1-3 first.")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(f"{OUT}/posts_clean.csv", parse_dates=["ts"])
df["text"] = df.text.fillna("")
sc = pd.read_csv(f"{OUT}/all_accounts_scored.csv")[["account_id", "account_name", "tier"]]
df = df.merge(sc, left_on="user_id", right_on="account_id", how="left")
df["group"] = np.where(df.tier.isin(["Strong", "Moderate", "Weak"]), "Flagged",
              np.where(df.tier == "Not flagged (template reuse only)", "Template reuse only", "Other accounts"))

# ---------------------------------------------------------------- 2. Codebook (rules)
# Narrative = what the post says (one label per post)
# Tactics   = how it is pushed (several flags per post)
PROTEST = r"people of iran.*(voice|freedom|human right|justice)|raise their voices|ईरान के लोग"
SOLICIT = (r"binance|usdt|crypto|donat|contribute|wallet|reached \d+ followers|whatsapp|youtube|subscribe to my|"
          r"follow (?:the |this )?page|follow us|follow me")
WAR = (r"missile|rocket|\bjets?\b|fighter|air ?force|drone|shahed|warship|navy|naval|army|soldier|pilot|military|"
       r"armed forces|irgc|weapon|ballistic|warhead|iron dome|air defen[cs]e|intercept|strike|attack|explo|tel aviv|"
       r"israel|isr4el|\bwar\b|winning|victory|powerful|\bpower\b|aircraft carrier|destroyed|enemy|bomb|launch|"
       r"sejjil|khorramshahr|tentara|rudal|serangan|perang|musuh|prajurit|srikandi|trump|"
       r"defen[cs]e|warrior|battle|\btanks?\b|border|combat|surrender|retaliat")
SOLIDARITY = (r"\beid|ramadan|ramzan|ramazan|mubarak|allah|zindabad|assalam|asalam|takbir|masya|subhan|habibi|"
              r"inshallah|alhamdul|\bpray|\bdua\b|stand with|support|love iran|iran is ready|khalwali|sahur|salam|"
              r"ameen|peace|brave|proud|bismillah|mola ali|ya ali|minal aizin|lebaran|idul fitri|"
              r"welcome to|come to|com tu|chosen nation|persian pride")
PROTEST_TAGS = {"#iranprotests", "#iranprotest", "#freeiran", "#freelran", "#womanlifefreedom", "#womenlifefreedom"}
WAR_TAGS = r"iranmilitary|iranairforce|iranjets|fighterjets|militarynews|iranwar|iranisrael|missile|drone|military|warnews"
SOL_TAGS = r"eidmubarak|ramadan|ramzan|standwithiran|iranzindabad|yaallah|asalamualaikum"
MYSTERY = ["#mystery", "#abandonedship", "#endoftheworld", "#forbiddenzone", "#hiddensecret",
           "#strangephenomena", "#unexplainablehistory", "#secretfiles", "#exploration", "#investigation"]

def split_text(t):
    tags = [h.lower() for h in re.findall(r"#\w+", t)]
    body = re.sub(r"https?://\S+", " ", t)
    body = re.sub(r"#\w+", " ", body)
    return re.sub(r"\s+", " ", body).lower().strip(), tags

def label_narrative(text):
    body, tags = split_text(text)
    low, tagstr = text.lower(), " ".join(tags)
    n_words = len(re.findall(r"[^\W\d_]{2,}", body))   # real words in the body (no emoji, no numbers)
    # order matters: template first, then solicitation, then body keywords, then hashtags
    if re.search(PROTEST, body):
        return "PROTEST"
    if re.search(SOLICIT, low):
        return "SOLICIT"
    if re.search(WAR, body):
        return "WAR"
    if re.search(SOLIDARITY, body):
        return "SOLIDARITY"
    if n_words <= 3:   # body says (almost) nothing, so use the hashtags
        if PROTEST_TAGS & set(tags):
            return "PROTEST"
        if re.search(WAR_TAGS, tagstr):
            return "WAR"
        if re.search(SOL_TAGS, tagstr):
            return "SOLIDARITY"
    return "OTHER"

NAMES = {"PROTEST": "Protest / human rights", "WAR": "War & military", "SOLIDARITY": "Religious / patriotic solidarity",
         "SOLICIT": "Solicitation / self-promo", "OTHER": "Other / no message"}
COLORS = {"PROTEST": "#2b6cb0", "WAR": "#c53030", "SOLIDARITY": "#2f855a", "SOLICIT": "#dd6b20", "OTHER": "#a0aec0"}
ORDER = list(NAMES)

df["narrative"] = df.text.map(label_narrative)

# tactics (flags)
low = df.text.str.lower()
tags_n = df.text.str.count("#")
df["t_cta"] = low.str.contains(r"\b(?:follow|subscribe|just share|share this|tell us|comment|check visibility|link)\b")
df["t_link_or_donation"] = low.str.contains(r"https?://|whatsapp|youtube|binance|usdt|crypto|donat|wallet")
df["t_ai_label"] = low.str.contains(r"#?ai ?(?:video|generated|inaction|art)|#reelsai|cinematic|realisticvideo|documentarystyle")
df["t_unrelated_hashtag_block"] = low.map(lambda s: sum(m in s for m in MYSTERY)) >= 3
df["t_virality_tags"] = low.str.contains(r"#(?:fyp|viral\w*|trending\w*|foryou|reelsviral|explore\w*|tranding|trendchange)")
df["t_hashtag_heavy"] = tags_n >= 8
df["t_tiktok_id_text"] = low.str.contains("tiktok aweme")
tactics = [c for c in df.columns if c.startswith("t_")]

has_text = df.text.str.strip() != ""
print("Posts:", len(df), "| with text:", has_text.sum())
print("\n=== 1. NARRATIVES (all posts) ===")
print(df.narrative.value_counts().rename(index=NAMES).to_string())

# ---------------------------------------------------------------- 3. Unsupervised sanity check
print("\n=== 2. UNSUPERVISED SANITY CHECK ===")
u = df[has_text].drop_duplicates("text_norm").reset_index(drop=True)
X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)#?\b\w\w+\b").fit_transform(u.text_norm.fillna(""))
km = KMeans(7, n_init=10, random_state=0).fit(X)
print("Unique texts:", len(u), "| adjusted Rand vs rules: %.2f | NMI: %.2f" % (
    adjusted_rand_score(u.narrative, km.labels_), normalized_mutual_info_score(u.narrative, km.labels_)))
print(pd.crosstab(km.labels_, u.narrative.rename(NAMES)))

# ---------------------------------------------------------------- 4. Validation
# round 1 = sample used to find gaps in the rules, round 2 = fresh sample used only to measure
print("\n=== 3. VALIDATION OF THE RULES ===")
uniq = df[has_text].groupby("text_norm").agg(text=("text", "first"), n_posts=("post_id", "size")).reset_index()

def make_sample(path, seed, exclude=()):
    pool = uniq[~uniq.text.isin(exclude)]
    smp = pool.sample(100, random_state=seed)[["text", "n_posts"]].reset_index(drop=True)
    smp.insert(0, "sample_id", range(1, len(smp) + 1))
    smp["claude_label"] = ""; smp["human_label"] = ""
    smp.to_csv(path, index=False)
    print("Created", path, "- fill claude_label / human_label with:", ", ".join(ORDER))

def report(a, b, na, nb, w=None):
    # agreement between two label columns, with a bootstrap 95% CI
    acc = accuracy_score(a, b); kap = cohen_kappa_score(a, b)
    f1 = f1_score(a, b, average="macro", labels=ORDER, zero_division=0)
    idx = np.arange(len(a)); bs = []
    for _ in range(1000):
        sm = rng.choice(idx, len(idx))
        bs.append((accuracy_score(a.iloc[sm], b.iloc[sm]), cohen_kappa_score(a.iloc[sm], b.iloc[sm])))
    bs = np.array(bs)
    print(f"{na} vs {nb}: n={len(a)} | accuracy {acc:.2f} (95% CI {np.percentile(bs[:,0],2.5):.2f}-{np.percentile(bs[:,0],97.5):.2f})"
          f" | Cohen kappa {kap:.2f} (95% CI {np.percentile(bs[:,1],2.5):.2f}-{np.percentile(bs[:,1],97.5):.2f}) | macro-F1 {f1:.2f}")
    if w is not None:
        print(f"   post-weighted accuracy (weights = number of posts with that text): {accuracy_score(a, b, sample_weight=w):.2f}")

def validate(path, title):
    v = pd.read_csv(path).fillna("")
    v["rule_label"] = v.text.map(label_narrative)
    print(f"\n--- {title} ---")
    ok = v.claude_label != ""
    if ok.sum():
        report(v.claude_label[ok], v.rule_label[ok], "Claude labels", "rules", v.n_posts[ok])
        print(classification_report(v.claude_label[ok], v.rule_label[ok], labels=ORDER, zero_division=0))
        print("Confusion matrix (rows = Claude, columns = rules):")
        print(pd.DataFrame(confusion_matrix(v.claude_label[ok], v.rule_label[ok], labels=ORDER), index=ORDER, columns=ORDER))
        print("Disagreements:")
        print(v[ok & (v.claude_label != v.rule_label)][["sample_id", "claude_label", "rule_label", "text"]]
              .assign(text=lambda d: d.text.str.slice(0, 110)).to_string(index=False))
    hk = v.human_label != ""
    if hk.sum():
        report(v.human_label[hk], v.rule_label[hk], "Human labels", "rules", v.n_posts[hk])
        if ok.sum():
            both = hk & ok
            report(v.human_label[both], v.claude_label[both], "Human labels", "Claude labels")
    else:
        print("(human_label is empty: add your own labels to get a human check)")

VAL1, VAL2 = f"{OUT}/validation_sample.csv", f"{OUT}/validation_sample_2.csv"
if not os.path.exists(VAL1):
    make_sample(VAL1, 11)
else:
    validate(VAL1, "ROUND 1 (development sample: rules were refined after looking at it)")
if not os.path.exists(VAL2):
    make_sample(VAL2, 22, exclude=set(pd.read_csv(VAL1).text))
else:
    validate(VAL2, "ROUND 2 (fresh sample: honest estimate)")

# ---------------------------------------------------------------- 5. Narratives by tier
print("\n=== 4. NARRATIVES BY TIER ===")
tier_order = ["Strong", "Moderate", "Weak", "Not flagged (template reuse only)", "Not flagged", "Insufficient data (<5 posts)"]
ct = pd.crosstab(df.tier, df.narrative).reindex(tier_order).reindex(columns=ORDER).fillna(0).astype(int)
sh = (ct.div(ct.sum(axis=1), axis=0) * 100).round(0).astype(int)
print(pd.concat([ct.sum(axis=1).rename("posts"), sh.rename(columns=NAMES)], axis=1).to_string())
pd.concat([ct.add_prefix("n_"), sh.add_prefix("pct_")], axis=1).to_csv(f"{OUT}/narrative_by_tier.csv")

def cluster_boot(d, n=1000):
    # resample accounts, not posts, because posts of one account are not independent
    accs = d.user_id.unique(); counts = pd.crosstab(d.user_id, d.narrative).reindex(columns=ORDER).fillna(0)
    res = []
    for _ in range(n):
        pick = counts.loc[rng.choice(accs, len(accs))]
        res.append(pick.sum() / pick.sum().sum())
    res = pd.DataFrame(res)
    return pd.DataFrame({"share": counts.sum() / counts.values.sum(), "lo": res.quantile(0.025), "hi": res.quantile(0.975)})

print("\nShare of posts by narrative, with account-level bootstrap 95% CI:")
for g in ["Flagged", "Template reuse only", "Other accounts"]:
    d = df[df.group == g]
    b = cluster_boot(d)
    print(f"\n{g}: {len(d)} posts, {d.user_id.nunique()} accounts")
    print(((b * 100).round(0).astype(int)).rename(index=NAMES).to_string())

print("\n=== 5. DO FLAGGED ACCOUNTS PUSH CONTRADICTORY LINES? ===")
fl = df[df.group == "Flagged"]
mix = pd.crosstab(fl.account_name, fl.narrative).reindex(columns=ORDER).fillna(0).astype(int)
both = mix[(mix.PROTEST >= 3) & (mix.WAR >= 3)]
print("Flagged accounts:", len(mix), "| with 3+ protest posts AND 3+ war/military posts:", len(both))
print(both.rename(columns=NAMES).to_string())

print("\n=== 6. TACTICS (% of posts) ===")
tt = df.groupby("group")[tactics].mean().mul(100).round(1)
tt["posts"] = df.groupby("group").size()
print(tt.to_string())
print("\nTikTok-ID placeholder posts by account:", df[df.t_tiktok_id_text].groupby("account_name").size().to_dict())
print("Donation / link posts:")
print(df[df.t_link_or_donation].groupby(["account_name", "tier"]).size().to_string())

# ---------------------------------------------------------------- 6. Save and plot
keep = ["post_id", "user_id", "account_name", "tier", "group", "ts", "narrative"] + tactics + ["text"]
df[keep].to_csv(f"{OUT}/posts_labeled.csv", index=False)

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
# (a) narrative mix by tier
pct = ct.div(ct.sum(axis=1), axis=0).dropna()
left = np.zeros(len(pct))
short = {"Not flagged (template reuse only)": "Template reuse only", "Insufficient data (<5 posts)": "Insufficient data"}
for n in ORDER:
    ax[0, 0].barh(range(len(pct)), pct[n], left=left, color=COLORS[n], label=NAMES[n]); left += pct[n].values
ax[0, 0].set_yticks(range(len(pct)))
ax[0, 0].set_yticklabels([f"{short.get(t, t)} (n={ct.loc[t].sum()})" for t in pct.index], fontsize=8)
ax[0, 0].invert_yaxis(); ax[0, 0].set_title("Narrative mix by tier (share of posts)"); ax[0, 0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3)

# (b) tactics by group
lbl = {"t_cta": "call to\nfollow/share", "t_link_or_donation": "link or\ndonation", "t_ai_label": "self-labelled\nAI/cinematic",
       "t_unrelated_hashtag_block": "unrelated\nhashtag block", "t_virality_tags": "virality\nhashtags", "t_hashtag_heavy": "8+\nhashtags"}
cols = list(lbl); w = 0.27
for i, g in enumerate(["Flagged", "Template reuse only", "Other accounts"]):
    ax[0, 1].bar(np.arange(len(cols)) + (i - 1) * w, tt.loc[g, cols], w, label=g,
                 color=["#c53030", "#dd6b20", "#a0aec0"][i])
ax[0, 1].set_xticks(range(len(cols))); ax[0, 1].set_xticklabels([lbl[c] for c in cols], fontsize=8)
ax[0, 1].set_ylabel("% of posts"); ax[0, 1].set_title("Tactics by group"); ax[0, 1].legend(fontsize=8)

# (c) daily posts by narrative (March)
dd = df[df.ts >= "2026-03-01"].copy(); dd["day"] = dd.ts.dt.floor("D")
daily = pd.crosstab(dd.day, dd.narrative).reindex(columns=ORDER).fillna(0)
bottom = np.zeros(len(daily))
for n in ORDER:
    ax[1, 0].bar(daily.index, daily[n], bottom=bottom, color=COLORS[n], width=0.9); bottom += daily[n].values
ax[1, 0].set_title("Posts per day by narrative (March 2026)"); ax[1, 0].tick_params(axis="x", rotation=30)

# (d) narrative mix per flagged account
mp = mix.div(mix.sum(axis=1), axis=0)
mp = mp.loc[mix.sum(axis=1).sort_values().index]
left = np.zeros(len(mp))
for n in ORDER:
    ax[1, 1].barh(range(len(mp)), mp[n], left=left, color=COLORS[n]); left += mp[n].values
ax[1, 1].set_yticks(range(len(mp)))
ax[1, 1].set_yticklabels([unicodedata.normalize("NFKC", a)[:22] + f" (n={mix.loc[a].sum()})" for a in mp.index], fontsize=8)
ax[1, 1].set_title("Narrative mix of each flagged account")
plt.tight_layout()
plt.savefig(f"{OUT}/narratives_overview.png", dpi=130)
print("\nSaved: posts_labeled.csv, narrative_by_tier.csv, narratives_overview.png")
