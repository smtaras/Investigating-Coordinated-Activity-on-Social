import sys, os, json, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else "posts.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 90)

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(DATA)

# short snake_case names are easier to work with
df = df.rename(columns={
    "User ID": "user_id", "User Name": "user_name", "User URL": "user_url",
    "Post ID": "post_id", "Post URL": "post_url", "Text": "text",
    "Post Created Time": "created", "Comments Count": "comments",
    "Share Count": "shares", "Reaction Total Count": "reactions",
    "Reactions": "reactions_json", "Video View Count": "video_views",
    "Play Count": "plays", "Video Post View": "video_post_views",
})
print("=== 1. SHAPE AND TYPES ===")
print(df.shape)
print(df.dtypes, "\n")

# ---------------------------------------------------------------- 2. Data quality
print("=== 2. DATA QUALITY ===")
miss = df.isna().sum()
print("Missing values:\n", miss[miss > 0], "\n")
print("Duplicate post_id:", df.post_id.duplicated().sum(),
      "| duplicate post_url:", df.post_url.duplicated().sum())

# parse timestamps (timezone is not given in the data)
df["ts"] = pd.to_datetime(df["created"], errors="coerce")
print("Unparsed dates:", df.ts.isna().sum())
print("Date range:", df.ts.min(), "->", df.ts.max())
print("Posts with identical timestamp:", df.ts.duplicated().sum())

# one id = one name? one name = one id?
print("\nuser_id with >1 name:", (df.groupby("user_id").user_name.nunique() > 1).sum())
names = df.groupby("user_name").user_id.nunique()
print("Names used by >1 user_id:", list(names[names > 1].index))

# do the metrics add up?
def sum_json(x):
    try:
        return sum(json.loads(x).values())
    except Exception:
        return np.nan
df["react_sum"] = df.reactions_json.map(sum_json)
print("Reactions JSON sum == total:", (df.react_sum == df.reactions).mean().round(3))
print("Plays >= video views:", (df.plays >= df.video_views).mean().round(3))
print("Share of posts with 0 video views:", (df.video_views == 0).mean().round(3))

# ---------------------------------------------------------------- 3. Accounts
print("\n=== 3. ACCOUNTS ===")
acc = (df.groupby(["user_id", "user_name"])
         .agg(n_posts=("post_id", "size"), first=("ts", "min"), last=("ts", "max"),
              reactions=("reactions", "sum"), shares=("shares", "sum"),
              video_views=("video_views", "sum"))
         .reset_index().sort_values("n_posts", ascending=False))
acc["active_days"] = (acc["last"] - acc["first"]).dt.days
print("Unique accounts:", len(acc))
print(acc.n_posts.describe())
print(acc.head(15).to_string(index=False))
print(f"\nTop 3 accounts = {acc.n_posts.head(3).sum() / len(df):.1%} of all posts")

# ---------------------------------------------------------------- 4. Time
print("\n=== 4. TIME PROFILE ===")
daily = df.set_index("ts").resample("D").size()
print("Share of posts in March 2026:", round((df.ts >= "2026-03-01").mean(), 3))
print("Top 5 days:\n", daily.sort_values(ascending=False).head(5))
# expected ~1/60 of posts per minute if times are random
print("Top 5 minutes of the hour:", df.ts.dt.minute.value_counts().head(5).to_dict())

# ---------------------------------------------------------------- 5. Text
print("\n=== 5. TEXT ===")
def norm(t):
    # lowercase, drop links/mentions/punctuation, collapse spaces
    t = str(t).lower() if pd.notna(t) else ""
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"[^\w#\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()

df["text_norm"] = df.text.map(norm)
df["hashtags"] = df.text.fillna("").str.findall(r"#\w+").map(lambda x: [h.lower() for h in x])
print("Empty texts:", (df.text_norm == "").sum())

vc = (df[df.text_norm != ""].groupby("text_norm")
        .agg(n_posts=("post_id", "size"), n_accounts=("user_id", "nunique"))
        .sort_values("n_posts", ascending=False))
print("Unique normalized texts:", len(vc), "out of", (df.text_norm != "").sum())
print("Texts posted by 2+ accounts:", (vc.n_accounts >= 2).sum())
print(vc.head(8))
print("\nTop hashtags:\n", df.hashtags.explode().value_counts().head(15))

# ---------------------------------------------------------------- 6. Engagement
print("\n=== 6. ENGAGEMENT ===")
cols = ["comments", "shares", "reactions", "video_views", "plays"]
print(df[cols].describe().T[["mean", "50%", "max"]])
print(f"Top 10 posts = {df.reactions.nlargest(10).sum() / df.reactions.sum():.1%} of all reactions")

# ---------------------------------------------------------------- 7. Plots
fig, ax = plt.subplots(2, 2, figsize=(13, 8))

daily.plot(ax=ax[0, 0], color="#2b6cb0")
ax[0, 0].set_title("Posts per day")
ax[0, 0].set_xlabel("")

h = df.ts.dt.hour.value_counts().sort_index()
ax[0, 1].bar(h.index, h.values, color="#2b6cb0")
ax[0, 1].set_title("Posts by hour of day (time as in the dataset)")
ax[0, 1].set_xlabel("hour")

# fancy unicode names break plot fonts, NFKC makes them plain
top = acc.head(15).iloc[::-1]
labels = top.user_name.map(lambda s: unicodedata.normalize("NFKC", s)).str.slice(0, 22)
ax[1, 0].barh(labels, top.n_posts, color="#2b6cb0")
ax[1, 0].set_title("Posts per account (top 15)")

ax[1, 1].hist(np.log10(df.reactions + 1), bins=30, color="#2b6cb0")
ax[1, 1].set_title("Reactions per post (log10), heavy tail")
ax[1, 1].set_xlabel("log10(reactions + 1)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "eda_overview.png"), dpi=130)

# ---------------------------------------------------------------- 8. Save clean data
keep = ["post_id", "user_id", "user_name", "ts", "text", "text_norm", "comments", "shares",
        "reactions", "video_views", "plays", "post_url"]
df[keep].to_csv(os.path.join(OUT, "posts_clean.csv"), index=False)
print("\nSaved:", os.path.join(OUT, "eda_overview.png"), "and posts_clean.csv")
