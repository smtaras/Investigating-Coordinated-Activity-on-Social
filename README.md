# Investigating Coordinated Activity on Social Media

*Dataset: 1,132 Facebook posts (mostly Reels) from 38 accounts about Iran, 17 Jan – 21 Mar 2026 (91% of posts in March).*

## 1. Summary

- **There is evidence of a small linked group, not a large network.** Two accounts show strong signs of coordination (Viral Army 01, Stoic Habits), three moderate signs and five only weak signs.
- **The initial lead mostly did not hold up.** Similar posts from different accounts were not published closer in time than we would expect by chance, with one clear exception.
- **The main shared message is one protest template** (“People of Iran raise their voices for freedom, justice, and human rights”), used by 24 accounts. Using the same text is not proof on its own: it spread gradually, like copying.
- **High volume, limited reach.** Flagged accounts wrote half of all posts but do not get more engagement than other accounts. Most reach comes from a few large pages.

## 2. Data and approach

First I checked the data: no duplicate posts, reaction totals add up, and all dates parse. Problems found: the time zone is not given, two different accounts use the name “Iran Military”, and there are no account creation dates or follower counts. I then looked for four kinds of signals, scored each account, analysed the content and measured scale. For every signal I compared the real data with a “random” version (for example, shifting each account’s posting times by a few days, 500 times) to see whether the pattern could appear by chance.

## 3. Is there coordination?

| Signal | What I checked | Result |
|---|---|---|
| **Same text, close in time** | Near-identical posts (text similarity ≥ 0.8) by different accounts, and how far apart in time they were. | Not above chance: 21 pairs within 15 min vs 11 expected (p = 0.13). Typical gap is 9.5 days. |
| **Shared template and typos** | Who used the protest template and when; repeated spelling mistakes. | 483 posts, 24 accounts. First used by one account in January, two more in February; 19 more joined in March. 16 accounts share the typo “#Freelran”. |
| **Rare shared texts** | Exact texts (5+ words) used by only 2–3 accounts, which is unlikely by chance. | Links Viral Army 01, Stoic Habits, Pakistan Cricket Sarcasm and The Human. |
| **Posting schedule** | Favourite minute of the hour; posts made within 60 s of the account’s previous post. | Viral Army 01: 20% of posts at minute :47 (p < 0.001); posts at :18 only at 3, 9, 15 and 21 h; 60% in bursts. Points to automation. |
| **Accounts posting together** | All 496 pairs of accounts: posts within 60 s of each other, compared with shifted times. | One strong episode: on 4 March Viral Army 01 and Stoic Habits posted the same template in turns, 6–30 s apart (9 posts; 0.04 expected). |

So the evidence does not support one big synchronised campaign. It does support a small cluster of pages that share rare texts, and in one case posted together within seconds. Three other “posted together” pairs were weak, and one of them involved two accounts with no shared content, so I treated such single hits as possible chance.

## 4. Suspicious accounts

**Criteria.** Each account gets points from four signal groups: timing with another account (0–2), rare shared text (0–2), automation (0–2) and template use (0–1). Template use alone never flags an account, because 24 accounts use it. Strong = 5+ points, Moderate = 3–4, Weak = 1–2. Accounts with fewer than 5 posts (10 accounts) were not rated. To test robustness I changed all thresholds and weights at random 1,000 times and counted how often each account kept its level.

| Account | Tier | Main evidence | Robustness |
|---|---|---|---|
| **Viral Army 01** | Strong | Posted with Stoic Habits; rare texts; automated schedule; 11 posts with a TikTok placeholder text (likely auto-copied). | Strong in 98% |
| **Stoic Habits** | Strong | Same episode; rare texts. A page named after stoicism, but 89% of posts are the Iran template. | Moderate+ in 84% |
| **Saqi Jan 804 Reaction** | Moderate | Posted within 60 s of Jet Diva on two days; rare text shared with Sara Ali Irani. | Moderate+ in 62% |
| **The Human** | Moderate | 22 posts with texts shared only with Viral Army 01; asks for donations via a Binance ID. | Moderate+ in 49% |
| **Pakistan Cricket Sarcasm** | Moderate | Rare texts shared with Viral Army 01 and Stoic Habits; a cricket page posting the Iran template. | Moderate+ in 30% |
| **loveypenny, Parisa Falcon, Sara Ali Irani, Jet Diva, Fatima Ali Iran** | Weak | One signal each (bursts, a rare text or one timing link). | Unstable |

**Strong vs weak.** Only Viral Army 01 is a solid finding. Stoic Habits is fairly solid. The three Moderate accounts are borderline, and the Weak ones should be read as leads for further checking, not as findings. Full indicators are in suspicious_accounts.csv.

## 5. Content

**Method.** I read samples of posts and built a simple codebook with five narratives: protest / human rights, war and military, religious or patriotic solidarity, solicitation, and other. Posts were labelled with keyword rules. To check the rules, 200 unique texts were labelled separately by an LLM (Claude) without seeing the rule labels, in two rounds of 100. The first round was used to fix gaps in the rules; the second, fresh round gives the honest score: **82% agreement (95% CI 74–89%), Cohen’s kappa 0.73.** Protest (F1 0.98) and war (0.89) are reliable; solidarity is undercounted (0.60).

- **Flagged accounts mainly push the protest template** (60% of their posts, 26% war). Other accounts mostly post military content (55% war, 8% protest).
- **Mixed messages.** 5 of 10 flagged accounts use protest-movement hashtags (#WomanLifeFreedom, #FreeIran) and also pro-Iran “military power” posts, sometimes in the same post. This is not one consistent political line; it looks more like using trending hashtags to get views. This is my interpretation, not a proven fact.
- **Tactics.** Flagged accounts more often ask people to follow or share (9% vs 3% of posts) and add unrelated hashtag blocks such as #Mystery #AbandonedShip (10% vs 3%).

![Figure 1](report_figure.png)

*Figure 1. (a) Points per signal group for each flagged account. (b) Narratives by group. (c) Flagged accounts write half of the posts but get less than half of the reactions.*

## 6. Scale and impact

- **Volume.** The 10 flagged accounts wrote 50% of posts, got 44% of reactions and 47% of video views, about 12.6 posts per day (peak 58 on 7 March). The 95% CI for their share of reactions is wide (10–83%) because it depends on one page.
- **Reach is concentrated (Gini 0.81).** Two pages hold 49% of all reactions: Zahra Kashmir (not flagged) and The Human (Moderate). Without The Human, the flagged share drops to 26%. Viral Army 01 wrote 14% of posts but got only 0.4% of reactions.
- **No extra engagement.** Comparing accounts (not posts, since posts of one account are not independent), flagged accounts do not get more reactions per post than others (Mann-Whitney p = 0.47).
- **Possible warning sign.** Accounts using the template get about 0.2–0.3 reactions per video view, against 0.05 for other accounts (p = 0.004). This could mean boosted reactions, but emotional content could also explain it, so it needs platform data to check.

## 7. Conclusions, limitations and next steps

**Conclusion.** There is moderate evidence that a small cluster of 2–4 pages is run together or with shared tools. There is no evidence of a large synchronised network. Most of the template’s spread fits ordinary copying to gain engagement. Other possible explanations: one person may run several pages legitimately, and scheduling tools are common among page managers.

**Limitations.** The 38 accounts were pre-selected, so there is no normal baseline and “share of the conversation” means share of this dataset only. The time zone is unknown. Only captions were analysed, not the videos. The validation labels come from an LLM, not a human. Samples are small, so some tests have low power, and the smallest possible p-value in the pair test is 0.02.

**What would make the conclusions stronger:** account creation dates and page name history (to confirm repurposed pages such as Stoic Habits), page admin locations, who reacted to the posts (to check for fake engagement), video fingerprints (same video uploaded by several pages), a wider sample of ordinary accounts on the same topic, and human labelling of at least 100 posts.

---

**AI assistance.** This work was done with the help of Claude (Anthropic). Claude wrote the Python scripts, suggested the methods and statistical tests, labelled the validation samples and drafted this report. I ran the scripts, reviewed the results and decided what to submit.
