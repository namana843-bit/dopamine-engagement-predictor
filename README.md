# Dopamine-proxy engagement predictor

Give it a video's title, description, transcript and/or a YouTube URL. It returns a 0-100 score for how likely the video is to beat its own channel's usual engagement, the features that pushed the score, and what to change before posting.

It is a proxy for engagement (likes, comments, and by extension retention). It does not measure dopamine or anything happening in a viewer's brain, and the README says exactly how weak the signal is further down.

```
python dopamine_predictor.py --url https://youtu.be/VIDEO_ID
python dopamine_predictor.py --title "..." --description "..." --transcript-file script.txt --duration 48
python dopamine_predictor.py --title "..." --json
```

Python 3.8+, standard library only. Nothing to install.

## What the score means

The model predicts one thing: **does this video beat the median engagement of its own channel** (engagement = (likes + comments) / views). That is the question a creator actually has. Absolute numbers mostly measure audience size: 40,000 views is a hit for a small channel and a flop for MrBeast.

So `Score: 63` means: the model puts this video at roughly a 63% chance of beating what this channel usually gets. 50 is a coin flip. The useful range in practice is about 25-80; treat the score as a checklist with a number attached, not a forecast.

## The loop the model is trying to capture

Dopamine is the anticipation signal, not the reward: the feeling of *almost* getting the answer. Video that keeps that anticipation alive gets watched; video that resolves it early loses the viewer. Four things keep it alive, and all four are measurable in the title, the description and the first minute of speech:

1. **Open loops.** A promise made early ("the third one is why you are still broke") and paid off late. Measured as open-loop phrases per 100 words and where the payoff lands.
2. **Arousal.** Anger, outrage and disgust are the highest-arousal emotions available, and high arousal is what turns a passive viewer into a commenter. Measured as outrage-word density, callouts, and absolute claims.
3. **Tribal framing.** "They" against "us" makes commenting an act of taking sides. Measured as in-group/out-group word density.
4. **An explicit invitation.** Arousal plus a question the viewer can answer in one line is what produces replies, and replies are what the algorithm reads as a live conversation. Measured as whether the video asks for a reply, and where.

The honest caveat: arousal also buys hostility and moderation problems, and the measured effect of each of these is small. The score ranks videos against each other; it does not tell you a video will go viral.

## How it is calibrated

Nothing in the score is a hand-picked weight. Two models are fitted by `train.py` on real YouTube data, and both live in `model.json`.

**Data.** `collect.py` pulls public stats through the YouTube Data API v3 (free quota, no billing): 200 recent videos each from 15 channels across finance, Indian finance, AI/tech, business, health/fitness, education and entertainment, plus the owner's own channel. 2,866 videos collected; 1,966 usable after filters (500+ views, 30-730 days old, known likes, known duration, channel has 20+ usable videos). `fetch_transcripts.py` then reads captions for 12 recent videos per channel: 161 transcripts captured, 150 usable.

**Label.** 1 when a video's (likes + comments) / views beats the median of *its own channel*, 0 otherwise. Judging each video against its own channel is what stops the model from learning "which channel is this" instead of "which video is good".

**Models.**

- `metadata`: 22 features from title, description, tags and duration (length, numbers, questions, curiosity and emotion wording, caps, hashtags, chapters, links, outrage/us-vs-them/absolute-claim density, callout phrases, reply invitation, Shorts flag).
- `combined`: the same 22 plus 19 transcript measures (hook type, speaking pace, questions per 100 words, open loops, curiosity/emotion/outrage/us-vs-them/absolute-claim density, callout and contested-term density, reply invitation, CTA position, payoff position, pattern interrupts per minute, second-person density, length).

Both are ridge-penalised logistic regressions fitted with IRLS in plain Python. The ridge strength is picked by cross-validation inside the training run.

**Cross-validation.** 5-fold, twice: random folds, and folds that keep every video of a channel together. The second is the honest number, because it asks whether the model works on a creator it has never seen.

## Results (v2, December 2026)

| model | rows | CV AUC (random folds) | CV AUC (unseen channels) |
|---|---|---|---|
| metadata only | 1,966 | 0.558 | 0.506 |
| transcript only (fitted) | 150 | 0.695 | 0.691 |
| metadata + transcript (fitted) | 150 | **0.738** | **0.716** |

Baselines and comparisons on the same rows:

| comparison | AUC | reading |
|---|---|---|
| v1 hand-written transcript rules, same 150 rows | 0.523 | barely better than a coin flip |
| v1 shipped model (metadata, applied unchanged to the new rows) | 0.547 | no better than the refit on unseen channels |
| metadata refit, same 150 rows | 0.708 | |
| metadata + transcript vs metadata, paired bootstrap 95% CI | -0.03 to +0.10 | the transcript layer's edge is **not** distinguishable from noise |

Per sector (channel-grouped predictions, so no channel is scored by a model that saw it):

| sector | videos | metadata AUC | transcript+metadata AUC |
|---|---|---|---|
| finance | 239 / 22 | 0.492 | 0.778 |
| finance-india | 327 / 13 | 0.452 | 0.000 |
| ai-tech | 329 / 23 | 0.509 | 0.500 |
| business | 279 / 24 | 0.503 | 0.692 |
| health-fitness | 287 / 24 | 0.509 | 0.524 |
| education | 266 / 22 | 0.570 | 0.714 |
| entertainment | 239 / 22 | 0.484 | 0.790 |

Read that table with both hands on the wheel. The metadata model has no per-sector signal at all. The transcript model looks positive in four of seven sectors, but each sector has about 20 transcript rows from two channels, so a single channel can move a cell; `finance-india` at 0.000 is a degenerate cell (13 rows, one channel in the held-out fold) and is not evidence of anything.

### What changed from v1, and what did not

- **The transcript layer is now fitted, and it is better.** v1 scored transcripts with hand-picked weights on hand-made sub-scores: 0.523 on these rows. The fitted version scores 0.695 on the same rows. That is the one clear win.
- **The metadata model did not get better.** v1 reported 0.617 CV AUC. That number came from a label that split videos by *format* (Short vs long) rather than by channel, so it partly rewarded "being a long video on a big channel". With the same rows and the v1 label, the refit scores 0.662; with the honest within-channel label it drops to 0.558 random and 0.506 on unseen channels. The bigger dataset did not rescue it. On unseen channels the metadata model is a coin flip.
- **Transcripts carry the signal that metadata does not.** Fitted transcript measures alone reach 0.691 on unseen channels, where metadata reaches 0.506.
- **The combined model's lead over metadata is not significant.** The paired bootstrap interval on the difference straddles zero. With 150 transcripts and 41 features that is expected; it is reported as it is rather than dressed up.

### Checks against the obvious confounds

- **Recency.** The transcript sample is the 12 most recent eligible videos per channel, not a random draw. If recent videos simply performed better, the transcript model would be picking up recency. They do not: recency rank within a channel scores 0.372 against the label on all rows (0.417 on the transcript rows), i.e. older videos are more likely to be above the channel median. The sample bias works against the model, not for it.
- **Views are never a feature.** Views are the denominator of the label and are not known before publishing, so they are excluded from both models.
- **Heavy ridge.** The cross-validation keeps choosing strong regularisation (l2 = 0.3-1.0) for the transcript model. That is what a weak, diffuse signal looks like: with more data it should be able to take sharper weights.

## Limits, stated plainly

- The transcript model rests on 150 videos. Every transcript number above has a wide confidence interval; the honest summary is "promising, not established".
- Only two channels per sector. Cross-sector claims are indicative at best.
- Transcripts come from YouTube's own caption tracks, and only for videos that have them (150 of 167 attempted). Talking-head content is over-represented relative to silent or music-led video.
- The model cannot see the two things that matter most and are not public: your own retention curve and click-through rate. Those live in YouTube Analytics, and a model tuned on them will beat this one.
- The model says nothing about whether a video is *good*. It ranks videos by how much engagement they are likely to pull relative to their channel.

## Files

| file | what it does |
|---|---|
| `dopamine_predictor.py` | the tool: features, model, scoring, advice, CLI |
| `model.json` | the fitted models (v2) |
| `model_v1.json` | the v1 model, kept so `train.py --compare` can score it on the same rows |
| `collect.py` | pulls video stats for the channels in `channels.csv` |
| `fetch_transcripts.py` | reads caption tracks with `yt-dlp` (needs a network YouTube does not block) |
| `split_transcripts.py` | turns a raw caption capture into one text file per video |
| `train.py` | fits both models, runs the cross-validation, writes `model.json` |
| `tests.py` | unit tests: `python3 -m unittest tests` |
| `channels.csv` | the channels the models are fitted on, with sector |

To refit from scratch:

```
export YOUTUBE_API_KEY=...            # free key, YouTube Data API v3
python collect.py --channels channels.csv --per-channel 200 --out data/videos.csv
python fetch_transcripts.py --data data/videos.csv --per-channel 12 --out data/transcripts
python train.py --data data/videos.csv --transcripts data/transcripts --out model.json
```

Note on captions: `fetch_transcripts.py` shells out to `yt-dlp`, which YouTube rate-limits hard from datacenter IPs ("Sign in to confirm you're not a bot"). When that happens the transcripts for this run were captured through a real browser session instead, then flattened with `split_transcripts.py`; the data that produced `model.json` is the same either way.

## Using it before you post

```
python dopamine_predictor.py --title "Why your SIP is losing to inflation" \
    --description "We compare 20 years of SIP returns with inflation." \
    --transcript-file script.txt --duration 48
```

The output lists the measures that pushed the score, with this video's value next to the sample average, then a short list of changes tied to the fitted weights. Advice follows the sign of the weight, so it stays honest when the model is retrained: if a signal flips in the data, the advice flips with it.

`--json` gives the same thing as machine-readable output, including every feature contribution and every transcript measure.
