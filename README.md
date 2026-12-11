# Dopamine-proxy engagement predictor

Give it a video's title, description, transcript and/or a YouTube URL. It returns a 0-100 score for how likely the video is to earn engagement, the features that pushed the score, and what to change before posting.

**It is not a measurement of dopamine, or of anything happening in a viewer's brain.** "Dopamine" here is shorthand for the loop that turns a viewer into a commenter. The score is anchored to real YouTube numbers rather than invented weights, and it prints the anchors, including where they are weak (AUC 0.62).

## The loop this tool is built around

This is the model the features come from, so you can compare it against the one you had in mind:

1. **Arousal.** Emotional intensity is what makes a viewer act rather than watch: anger, outrage, fear, disgust, awe, and the pleasure of being right. Flat, calm content gets watched and forgotten.
2. **A reason to reply.** Arousal alone is not enough; the viewer needs somewhere to put it. A strong claim invites correction, us-vs-them framing turns a comment into taking sides, a callout invites a defence, a question invites an answer. Curiosity gets a click; conflict gets a comment.
3. **The comment.** A comment is the cheapest public action a viewer can take, so it is the first engagement signal a video earns.
4. **The reply and the notification.** Your reply, or someone disagreeing, pulls the commenter back. Reply threads are where arguments happen, and arguments are cheap, self-sustaining engagement.
5. **Velocity.** Early comments and likes tell the platform the video is worth testing on more people. That is the distribution step, and it is why the first hour matters more than the hundredth.
6. **Social proof, then more arousal.** Visible comment counts make the next viewer more likely to comment too, which closes the loop.

The honest part: steps 5 and 6 are the ones that actually decide reach, and they are the ones a public API cannot see (no impressions, no click-through, no retention). So this tool scores the parts it can see, the packaging (step 1-2) and the wording (step 2), and it measures the outcome as likes + comments per view. That is a proxy for the loop, not the loop itself.

```
Score: 45/100
Source: YouTube Data API v3
Blend: metadata only (no transcript given)
  fitted metadata probability: 0.45   transcript rules: n/a

What pushed the fitted score (standardised contribution):
  - video duration: -0.274 (this video: 32s)
  - a link in the description: -0.237 (this video: 0)
  + number of tags: +0.156 (this video: 0)
  + a call to action in the description: +0.107 (this video: 0)
  + description length: +0.087 (this video: 484 chars)
  - curiosity words in the title: -0.072 (this video: 0)

What to change:
  - Add a link in the description: the fitted weight is +0.16, so its absence costs you.
  - Curiosity words in the title: 0 vs a sample average of 0.052, and the fitted weight is positive (+0.09). There is room to add.
  ...
```

## Quick start

Python 3.9+. Standard library only, nothing to install.

```bash
# a video that is already on YouTube (needs a free YouTube Data API key)
export YOUTUBE_API_KEY=...
python dopamine_predictor.py --url "https://www.youtube.com/watch?v=VIDEO_ID"

# a draft, before you post it
python dopamine_predictor.py \
  --title "Why your SIP is losing to inflation" \
  --description "Comment below with your take. Subscribe for weekly data videos." \
  --transcript-file example_transcript.txt \
  --duration 48

# machine-readable
python dopamine_predictor.py --url ... --json
```

Without a key, `--url` still works through YouTube's public oEmbed endpoint, but it only sees the title, so description features are skipped and the output says so.

**Getting a key:** Google Cloud console, create a project, enable **YouTube Data API v3**, Credentials, API key. It is free: 10,000 units a day, and scoring one video costs 1 unit. Keep it in the environment variable; it is never written into the repo.

## What the score is made of

Two parts, kept separate, both printed:

| Part | Weight in the final score | Where the weights come from |
|---|---|---|
| Metadata (title, description, tags, duration) | 70% | **Fitted** by logistic regression on real videos and their real like/comment counts |
| Transcript (hook, pace, questions, open loops, curiosity, payoff, interrupts, CTA, arousal, debate triggers) | 30% | **Rules** written by hand. Not fitted, because there is no free transcript source at this scale |

No transcript given means the score is metadata only, and the output says `metadata only (no transcript given)`. The blend weights sit at the top of the scoring section of `dopamine_predictor.py`.

### Metadata features (fitted)

Packaging and wording, all counted from text: `title_words`, `title_has_number`, `title_has_question`, `title_has_you`, `title_curiosity`, `title_emotion`, `title_caps_word`, `title_colon`, `title_len`, `desc_log_len`, `desc_cta`, `desc_hashtags`, `desc_chapters`, `desc_link`, `tags_count`, `log_duration`, `is_short`, plus the arousal and debate set: `title_outrage`, `title_us_vs_them`, `title_strong_claim`, `title_callout`, `desc_debate_invite`.

Fitted weights, standardised, largest first. Sign is the direction of the association with engagement **in this sample**:

| Feature | Weight | Sample mean |
|---|---|---|
| `desc_log_len` | -0.308 | 6.74 |
| `log_duration` | +0.170 | 6.04 |
| `desc_link` | +0.157 | 0.70 |
| `title_len` | -0.135 | 60.17 |
| `title_words` | -0.134 | 10.27 |
| `tags_count` | -0.130 | 12.66 |
| `desc_cta` | -0.119 | 0.45 |
| `title_has_question` | -0.116 | 0.17 |
| `title_curiosity` | +0.094 | 0.05 |
| `title_emotion` | -0.065 | 0.02 |
| `desc_chapters` | -0.062 | 0.28 |
| `desc_hashtags` | +0.053 | 4.70 |
| `title_has_number` | -0.052 | 0.51 |
| `title_outrage` | **+0.052** | 0.001 |
| `title_callout` | **+0.045** | 0.003 |
| `title_us_vs_them` | **+0.033** | 0.010 |
| `is_short` | -0.026 | 0.17 |
| `title_colon` | -0.023 | 0.42 |
| `title_strong_claim` | **+0.016** | 0.011 |
| `desc_debate_invite` | **+0.014** | 0.04 |
| `title_has_you` | -0.002 | 0.23 |
| `title_caps_word` | +0.001 | 0.30 |

Read those honestly:

- **Every arousal and debate signal has a positive weight**, which is what the loop above predicts: outrage words, callouts, us-vs-them framing, absolute claims and an explicit invitation to reply all point the same way. They are small, and adding them moved cross-validated AUC from 0.620 to 0.617, i.e. not at all. In the titles that rank in this sample they are rare (means of 0.1-1%), so there is not much of them to learn from, and the sample is search results rather than the argument-heavy corners of YouTube.
- A negative weight on `title_has_question` does not mean questions are bad. In this sample, question titles are mostly broad "how to X" tutorials, which pull broad-but-shallow views.
- These are correlations across many channels, confounded by channel size, topic and audience. Nothing here is a causal effect.

### Transcript rules (not fitted)

Each sub-score is 0-1 and prints its reason. Weights are normalised, so they only need to be relatively right:

| Signal | Weight | What it looks for |
|---|---|---|
| `hook` | 0.18 | First sentence: a question, a concrete number, or a short direct line. Penalised for "hey guys, welcome back" filler or a first sentence over 28 words |
| `pace` | 0.10 | Words per second against a target (3.8 for Shorts, 2.9 for long video) |
| `open_loops` | 0.11 | "but here's the thing", "stay till the end", "the catch", "you won't believe" |
| `curiosity` | 0.10 | Curiosity and emotion words per 100 words |
| `payoff` | 0.09 | Where the payoff lands: best around 55-92% through, worse if the answer arrives in the first half |
| `outrage` | 0.08 | Anger, disgust and outrage words per 100 words |
| `questions` | 0.07 | Question marks per 100 words, sweet spot around 1.5-3 |
| `us_vs_them` | 0.06 | In-group / out-group words: they, them, elites, banks, gurus, us, we |
| `interrupts` | 0.06 | "but", "however", "actually", "wait", "suddenly" per minute |
| `cta` | 0.05 | A call to action, and whether it comes late rather than in the first ten seconds |
| `strong_claims` | 0.05 | Absolutes that invite correction: never, always, nobody, guaranteed, impossible |
| `controversy` | 0.04 | Callouts plus contested terms: wrong, overrated, scam, worst, vs, debate |
| `reply_invite` | 0.01 | "comment below", "prove me wrong", "do you agree", "which side" |

When arousal signals run high the output also prints a caution: anger and conflict lift comments, and they also invite hostile replies and can put monetisation at risk. That is a deliberate part of the tool, not a footnote.

The lexicons are in the word-list section of `dopamine_predictor.py`; the rules are in the feature-extraction section. Small enough to read and argue with.

## How it was calibrated

1. **Collected** 4,244 public videos with `collect.py` through the YouTube Data API: 67 videos from the `@100aMonth` channel plus 57 search queries around investing, personal finance and general "how to" topics, 50 results each, keeping views, likes, comments, duration, title, description and tag count.
2. **Filtered** to videos with at least 500 views, 30 to 730 days old, a known like count and a known duration: **1,893 usable videos**. The age window stops engagement rate from depending mostly on how long a video has been collecting.
3. **Labelled** each video 1 if `(likes + comments) / views` beat the median of videos of the same format, else 0. Sample medians: **1.85% for Shorts (65s or less)**, **2.67% for long videos**. Format is split because the two have different baselines and mixing them would teach the model that duration is the whole story.
4. **Fitted** a ridge-penalised logistic regression on the standardised metadata features, in plain Python (IRLS, no numpy, no scikit-learn).
5. **Cross-validated** with 5 folds: **AUC 0.617** (folds 0.625, 0.589, 0.600, 0.626, 0.642). Base rate 0.50 by construction. In-sample AUC 0.643, so it is not badly overfit, and it is not strong either.

`model.json` records the row count, fold AUCs, base rate, training time and the SHA-256 prefix of the dataset it was fitted on, so any score traces back to the data behind it.

Reproduce:

```bash
export YOUTUBE_API_KEY=...
python collect.py --channel @100aMonth --out videos_dataset.csv
python collect.py --channel "" --queries queries_extra.txt --append --out videos_dataset.csv
python collect.py --channel "" --queries queries_extra2.txt --append --out videos_dataset.csv
python train.py --data videos_dataset.csv --out model.json
python -m unittest tests
```

`videos_dataset.csv` (4,244 rows of public metadata) ships with the repo, so training can be re-run without spending quota.

## Honest limits

- **The signal is weak.** AUC 0.617 means the model tells a high-engagement video from a low one about 62 times in 100; a coin flip gets 50. It is a checklist with a number attached, not a forecast.
- **It cannot see retention.** Watch time and average view duration are the real measures, and YouTube exposes them only to the channel owner through YouTube Analytics. Likes plus comments per view is the closest public stand-in and it is not the same thing.
- **The arousal findings are thin.** The weights point the way the loop predicts, but the sample is search-ranked titles where outrage wording is rare, so this is a hint, not a measurement.
- **Correlation, not causation.** Every weight is "videos that look like this did better in this sample", not "do this and you will".
- **The sample is search results**: English, finance and general how-to, skewing to videos that rank.
- **Channel size and audience are not features.** Two channels are compared on packaging alone, which makes it usable for a draft and blind to the audience you already have.
- **The transcript layer is not calibrated.** Documented rules with hand-picked weights. Arguable, not validated.
- **No audio, no visuals, no thumbnail, no retention curve.** Those matter and are simply absent.
- **One snapshot in time.** Engagement rates drift, so retrain periodically; `model.json` carries its date.

What would make it materially better, in order: your own YouTube Analytics retention curves (only you can export them), transcripts for a few hundred videos so the transcript weights can be fitted instead of assumed, and a loop that records the score before posting and the real numbers after, so it retrains on your own channel.

## Files

```
dopamine_predictor.py   the tool: features, model, scoring, advice, CLI
model.json              the fitted weights
collect.py              pull real video stats with the YouTube Data API
train.py                build the dataset, fit, cross-validate, write model.json
tests.py                unit tests for features, transcript rules and scoring
videos_dataset.csv      the calibration dataset (public metadata)
queries_extra.txt       the search queries used for the sample
queries_extra2.txt      more of the same
example_transcript.txt  a made-up transcript that exercises the transcript rules
```

## Notes

- The API key is read from `YOUTUBE_API_KEY` and never stored in the repo; `.env` is git-ignored.
- Scoring one video costs 1 unit of the free 10,000-a-day quota; collecting a fresh sample this size costs roughly 6,000 units.
- The `--url` path only reads public metadata. It never posts, edits or deletes anything on YouTube.
