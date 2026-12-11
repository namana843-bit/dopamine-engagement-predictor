"""Dopamine-proxy engagement predictor: one file, standard library only.

Scores how likely a video is to earn likes and comments (a proxy for
engagement, not a measurement of dopamine), explains which features fired, and
says what to change before posting.

    python dopamine_predictor.py --url https://youtu.be/VIDEO_ID
    python dopamine_predictor.py --title "..." --transcript-file script.txt --duration 45

Two fitted layers live in model.json, next to this file:

  metadata  - title, description, tags, duration. Fitted on thousands of real
              videos across many channels.
  combined  - the same metadata features plus transcript measures, fitted on
              the subset of those videos where a transcript could be read.

Both sets of weights come from real numbers. Nothing in the score is a
hand-picked weight. train.py rebuilds the models; collect.py and
fetch_transcripts.py pull the data they are fitted on.
"""

import argparse
import json
import math
import os
import random
import re
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "model.json")


# --------------------------------------------------------------------------
# Word lists
#
# These are measuring instruments, not weights: they decide how often a
# transcript or title uses a kind of word. How much each measure matters is
# fitted from data by train.py.
# --------------------------------------------------------------------------

CURIOSITY_WORDS = {
    "secret", "secrets", "why", "how", "what", "nobody", "hidden", "truth",
    "mistake", "mistakes", "actually", "really", "surprising", "unexpected",
    "never", "revealed", "finally", "turns", "shocking", "insane", "crazy",
    "weird", "strange", "unknown", "forgotten", "myth", "wrong", "lie", "lies",
    "exposed", "banned", "warning", "stop",
}

EMOTION_WORDS = {
    "amazing", "incredible", "terrible", "disaster", "huge", "massive",
    "painful", "brutal", "love", "hate", "fear", "panic", "greed", "regret",
    "proud", "shocked", "devastating", "life-changing", "powerful", "dangerous",
    "safe", "risky", "free", "rich", "poor", "broke", "millionaire", "loss",
    "profit", "win", "lose", "crash", "boom", "bonus", "best", "worst",
}

GREETING_FILLERS = [
    "hey guys", "hi guys", "hello guys", "what's up guys", "welcome back",
    "in this video", "in today's video", "before we start", "hope you are doing well",
    "my name is", "this is my first video", "so basically",
]

OPEN_LOOP_MARKERS = [
    "at the end", "stay till the end", "stay until the end", "wait till the end",
    "wait until the end", "but here's", "but here is", "here's the thing",
    "here is the thing", "keep watching", "you'll see", "you will see",
    "i'll show you", "i will show you", "the catch", "plot twist", "but there's a catch",
    "let me explain", "watch what happens", "and then it hit me", "little did",
    "the reason will surprise", "you won't believe", "nobody tells you",
]

PAYOFF_MARKERS = [
    "here's the result", "here is the result", "the answer is", "so the answer",
    "in the end", "what happened was", "the result", "it turns out",
    "here's what happened", "so here's the number", "the bottom line",
    "which means", "that's why", "the point is",
]

INTERRUPT_MARKERS = [
    "but", "however", "actually", "wait", "look", "now", "suddenly", "instead",
    "except", "until", "then", "boom", "here's the problem", "and that's when",
]

OUTRAGE_WORDS = {
    "angry", "anger", "outrage", "outrageous", "disgrace", "disgraceful", "shameful",
    "scandal", "corrupt", "corruption", "scam", "scams", "scamming", "scammer", "scammers",
    "fraud", "fraudster", "frauds",
    "disgusting", "pathetic", "liar", "liars", "betrayed", "betrayal", "unfair",
    "steal", "stolen", "stealing", "cheating", "cheat", "evil", "greedy", "greed",
    "hypocrite", "hypocrisy", "nonsense", "absurd", "insulting", "furious", "rage",
    "hate", "disgust", "clown", "stupid", "idiot", "dumb", "ruined", "destroyed",
}

US_VS_THEM_WORDS = {
    "they", "them", "their", "elites", "media", "government", "banks", "corporates",
    "billionaires", "insiders", "outsiders", "us", "we", "our", "everyone", "rich",
    "poor", "public", "system", "establishment", "gurus", "experts", "finfluencers",
}

STRONG_CLAIM_WORDS = {
    "never", "always", "nobody", "everyone", "guaranteed", "guarantee", "impossible",
    "must", "every", "none", "absolutely", "definitely", "proves", "destroys",
    "exposes", "everything", "nothing", "all", "will", "won't",
}

CALLOUT_PHRASES = [
    "you're wrong", "you are wrong", "stop doing", "wake up", "they don't want",
    "nobody tells you", "you've been lied", "you are being lied", "if you think",
    "listen to me", "watch this", "prove me wrong", "think again",
]

DEBATE_INVITE_PHRASES = [
    "comment below", "tell me in the comments", "what do you think", "do you agree",
    "agree or disagree", "prove me wrong", "which side", "your take", "am i wrong",
    "comment your", "let me know in the comments", "drop your", "argue with me",
]

CTA_MARKERS = [
    "subscribe", "like this video", "hit the like", "comment below", "let me know",
    "follow me", "share this", "link in the description", "check the description",
    "comment", "smash that", "tell me in the comments",
]


# --------------------------------------------------------------------------
# Metadata features
# --------------------------------------------------------------------------

METADATA_FEATURES = [
    "title_words",
    "title_has_number",
    "title_has_question",
    "title_has_you",
    "title_curiosity",
    "title_emotion",
    "title_caps_word",
    "title_colon",
    "title_len",
    "desc_log_len",
    "desc_cta",
    "desc_hashtags",
    "desc_chapters",
    "desc_link",
    "tags_count",
    "log_duration",
    "is_short",
    "title_outrage",
    "title_us_vs_them",
    "title_strong_claim",
    "title_callout",
    "desc_debate_invite",
]

WORD_RE = re.compile(r"[a-z0-9']+")


def words(text):
    return WORD_RE.findall((text or "").lower())


def _density(word_list, vocab):
    if not word_list:
        return 0.0
    hits = sum(1 for w in word_list if w in vocab)
    return hits / len(word_list)


def metadata_features(title, description="", tags_count=0, duration_sec=0):
    """Raw (unstandardised) metadata features for one video."""
    t_words = words(title)
    d = description or ""
    d_low = d.lower()
    hashtags = len(re.findall(r"#\w+", d))
    chapters = 1 if re.search(r"(^|\n)\s*0?0:00", d) else 0
    has_link = 1 if re.search(r"https?://", d) else 0
    desc_cta = 1 if any(m in d_low for m in CTA_MARKERS) else 0
    caps_words = sum(1 for w in (title or "").split() if len(w) > 2 and w.isupper())
    return {
        "title_words": float(len(t_words)),
        "title_has_number": 1.0 if re.search(r"\d", title or "") else 0.0,
        "title_has_question": 1.0 if "?" in (title or "") else 0.0,
        "title_has_you": 1.0 if re.search(r"\byou\b|\byour\b", (title or "").lower()) else 0.0,
        "title_curiosity": _density(t_words, CURIOSITY_WORDS),
        "title_emotion": _density(t_words, EMOTION_WORDS),
        "title_caps_word": 1.0 if caps_words else 0.0,
        "title_colon": 1.0 if re.search(r"[:\-|]", title or "") else 0.0,
        "title_len": float(len(title or "")),
        "desc_log_len": math.log1p(len(d)),
        "desc_cta": float(desc_cta),
        "desc_hashtags": float(hashtags),
        "desc_chapters": float(chapters),
        "desc_link": float(has_link),
        "tags_count": float(tags_count),
        "log_duration": math.log1p(max(0, duration_sec)),
        "is_short": 1.0 if 0 < duration_sec <= 65 else 0.0,
        # Emotional-arousal and debate-trigger signals: the part of the loop
        # that turns a viewer into a commenter (and a comment thread into an
        # argument). Counted in the title and the description, which is what
        # the metadata model can see.
        "title_outrage": _density(t_words, OUTRAGE_WORDS),
        "title_us_vs_them": _density(t_words, US_VS_THEM_WORDS),
        "title_strong_claim": _density(t_words, STRONG_CLAIM_WORDS),
        "title_callout": 1.0 if any(c in (title or "").lower() for c in CALLOUT_PHRASES) else 0.0,
        "desc_debate_invite": 1.0 if any(c in d_low for c in DEBATE_INVITE_PHRASES) else 0.0,
    }


# --------------------------------------------------------------------------
# Transcript measures
#
# Each is a plain count or rate read off the transcript. The old version of
# this file turned these into hand-weighted sub-scores (0..1) with weights
# picked by hand. Those weights are gone: the measures below are the inputs to
# a logistic regression that train.py fits on real transcripts, and the fitted
# weights live in model.json.
# --------------------------------------------------------------------------

TRANSCRIPT_FEATURES = [
    "t_hook_question",
    "t_hook_number",
    "t_hook_words",
    "t_hook_filler",
    "t_wps",
    "t_questions_per_100",
    "t_open_loops_per_100",
    "t_curiosity_per_100",
    "t_emotion_per_100",
    "t_outrage_per_100",
    "t_us_vs_them_per_100",
    "t_strong_claims_per_100",
    "t_controversy_per_100",
    "t_reply_invite",
    "t_cta_pos",
    "t_payoff_pos",
    "t_interrupts_per_min",
    "t_you_per_100",
    "t_log_words",
]

TRANSCRIPT_LABELS = {
    "t_hook_question": "the first sentence is a question",
    "t_hook_number": "the first sentence has a number",
    "t_hook_words": "words in the first sentence",
    "t_hook_filler": "opens with a greeting or filler",
    "t_wps": "speaking pace (words per second)",
    "t_questions_per_100": "questions per 100 words",
    "t_open_loops_per_100": "open loops per 100 words",
    "t_curiosity_per_100": "curiosity words per 100",
    "t_emotion_per_100": "emotion words per 100",
    "t_outrage_per_100": "outrage words per 100",
    "t_us_vs_them_per_100": "us-vs-them words per 100",
    "t_strong_claims_per_100": "absolute claims per 100",
    "t_controversy_per_100": "callouts and contested terms per 100",
    "t_reply_invite": "asks for a reply at all",
    "t_cta_pos": "how late the call to action lands",
    "t_payoff_pos": "how late the payoff lands",
    "t_interrupts_per_min": "pattern interrupts per minute",
    "t_you_per_100": "second-person 'you' per 100 words",
    "t_log_words": "transcript length",
}


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _first_sentence(text):
    m = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)
    return m[0] if m else ""


def _rel_pos(low, markers):
    """Mean relative position (0..1) of the first hit of each marker."""
    pos = [low.find(m) for m in markers if low.find(m) >= 0]
    if not pos:
        return 0.0, 0
    return (sum(pos) / len(pos)) / max(1, len(low)), len(pos)


def transcript_measures(text, duration_sec=None):
    """Raw transcript measures for one video, plus plain-language notes.

    Returns (measures dict, notes dict). Empty dict when there is no text.
    """
    text = (text or "").strip()
    toks = words(text)
    if len(toks) < 40:
        return {}, {"empty": "no transcript (or fewer than 40 words)"}
    n = len(toks)
    low = " " + text.lower() + " "
    notes = {}

    first = _first_sentence(text)
    f_words = words(first)
    wps = (n / duration_sec) if duration_sec else 0.0
    hook_window = " ".join(toks[: int(12 * wps)]) if wps else " ".join(toks[:35])
    filler = [g for g in GREETING_FILLERS if g in hook_window]

    q = text.count("?") / n * 100
    loops = sum(low.count(m) for m in OPEN_LOOP_MARKERS)
    cur = _density(toks, CURIOSITY_WORDS) * 100
    emo = _density(toks, EMOTION_WORDS) * 100
    out = _density(toks, OUTRAGE_WORDS) * 100
    uvt = _density(toks, US_VS_THEM_WORDS) * 100
    claims = _density(toks, STRONG_CLAIM_WORDS) * 100
    callouts = sum(low.count(c) for c in CALLOUT_PHRASES)
    contested = sum(
        low.count(w) for w in ("wrong", "overrated", "scam", "worst", "never", "vs", "versus", "debate")
    )
    contr = (callouts + contested) / n * 100
    interrupts = sum(1 for w in toks if w in set(INTERRUPT_MARKERS))
    per_min = (interrupts / (duration_sec / 60.0)) if duration_sec else interrupts / n * 150
    you = toks.count("you") + toks.count("your") + toks.count("you're")
    cta_pos, cta_hits = _rel_pos(low, CTA_MARKERS)
    payoff_pos, payoff_hits = _rel_pos(low, PAYOFF_MARKERS)
    invite_hits = [low.find(m) for m in DEBATE_INVITE_PHRASES if low.find(m) >= 0]

    m = {
        "t_hook_question": 1.0 if "?" in first else 0.0,
        "t_hook_number": 1.0 if re.search(r"\d", first) else 0.0,
        "t_hook_words": float(len(f_words)),
        "t_hook_filler": 1.0 if filler else 0.0,
        "t_wps": min(wps, 10.0),
        "t_questions_per_100": q,
        "t_open_loops_per_100": loops / n * 100,
        "t_curiosity_per_100": cur,
        "t_emotion_per_100": emo,
        "t_outrage_per_100": out,
        "t_us_vs_them_per_100": uvt,
        "t_strong_claims_per_100": claims,
        "t_controversy_per_100": contr,
        "t_reply_invite": 1.0 if invite_hits else 0.0,
        "t_cta_pos": cta_pos,
        "t_payoff_pos": payoff_pos,
        "t_interrupts_per_min": per_min,
        "t_you_per_100": you / n * 100,
        "t_log_words": math.log1p(n),
    }

    notes["hook"] = (
        "opens with a question" if m["t_hook_question"]
        else "opens with a number" if m["t_hook_number"]
        else "opens with a greeting or filler ('%s')" % filler[0] if filler
        else "opens with a %d-word statement" % len(f_words)
    )
    notes["pace"] = ("%.2f words/sec" % wps) if wps else "duration unknown, pace not measured"
    notes["questions"] = "%.1f questions per 100 words" % q
    notes["open_loops"] = "%d open-loop phrases" % loops
    notes["curiosity"] = "%.1f curiosity + %.1f emotion words per 100" % (cur, emo)
    notes["outrage"] = "%.1f outrage words per 100" % out
    notes["us_vs_them"] = "%.1f in-group/out-group words per 100" % uvt
    notes["strong_claims"] = "%.1f absolute-claim words per 100" % claims
    notes["controversy"] = "%d callouts, %d contested terms" % (callouts, contested)
    notes["reply_invite"] = (
        "asks for a reply at %d%% of the video" % int(100 * (sum(invite_hits) / len(invite_hits)) / max(1, len(low)))
        if invite_hits else "never asks for a reply"
    )
    notes["cta"] = ("call to action at %d%% of the video" % int(100 * cta_pos)) if cta_hits else "no call to action"
    notes["payoff"] = ("payoff lands at %d%% of the video" % int(100 * payoff_pos)) if payoff_hits else "no payoff marker"
    notes["interrupts"] = "%.1f interrupt words per minute" % per_min
    notes["you"] = "%.1f second-person words per 100" % m["t_you_per_100"]
    return m, notes


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def _sigmoid(z):
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _solve(A, b):
    """Gaussian elimination with partial pivoting for a small dense system."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            continue
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            factor = M[r][col] / pv
            if factor:
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        if abs(M[r][r]) < 1e-12:
            x[r] = 0.0
            continue
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def fit_logistic(X, y, l2=1e-2, iters=30, tol=1e-8):
    """Ridge-penalised logistic regression, fitted by IRLS (Newton steps).

    Converges in a handful of iterations, which keeps training quick in plain
    Python. l2 is the ridge strength on the standardised features; the bias is
    not penalised.
    """
    if not X:
        raise ValueError("no training rows")
    n, d = len(X), len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(iters):
        p = [_sigmoid(b + sum(wi * xij for wi, xij in zip(w, xi))) for xi in X]
        grad = [0.0] * d
        gb = 0.0
        H = [[0.0] * d for _ in range(d)]
        for xi, pi, yi in zip(X, p, y):
            r = pi - yi
            s = pi * (1.0 - pi)
            for j in range(d):
                grad[j] += r * xi[j]
                if xi[j]:
                    sxj = s * xi[j]
                    for k in range(j, d):
                        H[j][k] += sxj * xi[k]
            gb += r
        for j in range(d):
            for k in range(j):
                H[j][k] = H[k][j]
            H[j][j] += l2 * n
            grad[j] += l2 * n * w[j]
        step = _solve(H, grad)
        denom = sum(pi * (1 - pi) for pi in p) or 1.0
        b -= gb / denom
        w = [wi - si for wi, si in zip(w, step)]
        if max(abs(s) for s in step) < tol:
            break
    return w, b


def predict_proba(weights, bias, x):
    return _sigmoid(bias + sum(wi * xij for wi, xij in zip(weights, x)))


def auc(scores, labels):
    """Rank-based AUC; ties get average ranks."""
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    pos = [r for r, (_, lab) in zip(ranks, pairs) if lab == 1]
    neg = [r for r, (_, lab) in zip(ranks, pairs) if lab == 0]
    if not pos or not neg:
        return 0.5
    return (sum(pos) / len(pos) - (len(pos) + 1) / 2.0) / len(neg)


class Standardizer:
    def __init__(self, names, means, stds):
        self.names = names
        self.means = means
        self.stds = stds

    @classmethod
    def fit(cls, names, rows):
        means, stds = [], []
        for name in names:
            vals = [r[name] for r in rows]
            m = sum(vals) / len(vals)
            var = sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)
            means.append(m)
            stds.append(math.sqrt(var) or 1.0)
        return cls(names, means, stds)

    def transform_one(self, raw):
        return [(raw[n] - m) / s for n, m, s in zip(self.names, self.means, self.stds)]

    def transform(self, rows):
        return [self.transform_one(r) for r in rows]


def save_model(path, model):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2, sort_keys=True)
        f.write("\n")


def load_model(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def kfold_indices(n, k=5, seed=7):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    folds = [[] for _ in range(k)]
    for pos, i in enumerate(idx):
        folds[pos % k].append(i)
    return folds


def group_folds(groups, k=5, seed=7):
    """Folds that keep every video of a channel in the same fold."""
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    folds = [[] for _ in range(k)]
    for i, g in enumerate(groups):
        folds[fold_of[g]].append(i)
    return folds


# --------------------------------------------------------------------------
# Scoring and advice
# --------------------------------------------------------------------------

DISCLAIMER = (
    "This is a proxy for engagement (likes, comments and retention), not a "
    "measurement of dopamine or of anything happening in a viewer's brain. "
    "Both layers of the score are fitted to real YouTube numbers; the model "
    "predicts one thing only: whether a video beats the median engagement of "
    "its own channel. Treat it as a checklist with a number attached."
)

FEATURE_LABELS = {
    "title_words": "title length in words",
    "title_has_number": "a number in the title",
    "title_has_question": "a question in the title",
    "title_has_you": "'you' / 'your' in the title",
    "title_curiosity": "curiosity words in the title",
    "title_emotion": "emotional words in the title",
    "title_caps_word": "a capitalised word in the title",
    "title_colon": "a colon, dash or pipe in the title",
    "title_len": "title length in characters",
    "desc_log_len": "description length",
    "desc_cta": "a call to action in the description",
    "desc_hashtags": "hashtags in the description",
    "desc_chapters": "chapters in the description",
    "desc_link": "a link in the description",
    "tags_count": "number of tags",
    "log_duration": "video duration",
    "is_short": "short-form (65s or less)",
    "title_outrage": "outrage words in the title",
    "title_us_vs_them": "us-vs-them wording in the title",
    "title_strong_claim": "absolute claims in the title",
    "title_callout": "a callout in the title",
    "desc_debate_invite": "a reply invitation in the description",
}
FEATURE_LABELS.update(TRANSCRIPT_LABELS)

BINARY_FEATURES = [
    "title_has_number", "title_has_question", "title_has_you", "title_caps_word",
    "title_colon", "desc_cta", "desc_chapters", "desc_link", "is_short",
    "title_callout", "desc_debate_invite",
]

TRANSCRIPT_TIPS = {
    "t_hook_filler": "Open on the claim, question or number itself, not on a greeting.",
    "t_open_loops_per_100": "Plant one promise early and pay it off late.",
    "t_payoff_pos": "Put the reveal around three-quarters in, not in the first minute.",
    "t_reply_invite": "Ask the viewer a question they can answer in one line.",
    "t_you_per_100": "Talk to the viewer ('you'), not about 'people'.",
    "t_questions_per_100": "Ask a real question every hundred words or so.",
    "t_wps": "Pace: cut dead air if you are slow, add a beat if you are racing.",
    "t_interrupts_per_min": "Add a turn every minute or so: 'but', 'however', 'and then'.",
}


def score(model, title, description="", tags_count=0, duration_sec=0, transcript="", stats=None):
    raw = metadata_features(title, description, tags_count, duration_sec)
    measures, notes = transcript_measures(transcript, duration_sec or None)
    use_combined = bool(measures) and "combined" in model
    layer = model["combined"] if use_combined else model["metadata"]
    if use_combined:
        raw.update(measures)

    names = layer["features"]
    x = [(raw[n] - m) / s for n, m, s in zip(names, layer["means"], layer["stds"])]
    p = predict_proba(layer["weights"], layer["bias"], x)

    meta_layer = model["metadata"]
    xm = [(raw[n] - m) / s for n, m, s in zip(meta_layer["features"], meta_layer["means"], meta_layer["stds"])]
    p_meta = predict_proba(meta_layer["weights"], meta_layer["bias"], xm)

    human = {
        "log_duration": f"{duration_sec}s" if duration_sec else "unknown",
        "desc_log_len": f"{len(description or '')} chars",
        "title_len": f"{len(title or '')} chars",
        "title_words": f"{len((title or '').split())} words",
    }

    contribs = []
    for name, w, xi, m in zip(names, layer["weights"], x, layer["means"]):
        contribs.append(
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "contribution": w * xi,
                "value": raw[name],
                "display": human.get(name, f"{raw[name]:.3g}"),
                "sample_average": round(math.expm1(m), 2) if name in ("desc_log_len", "log_duration") else round(m, 3),
            }
        )
    contribs.sort(key=lambda c: -abs(c["contribution"]))

    blend = (
        f"metadata + transcript, both fitted (transcript layer fitted on "
        f"{model['combined'].get('n_rows')} videos with transcripts)"
        if use_combined
        else f"metadata only (no transcript given), fitted on {meta_layer.get('n_rows')} videos"
    )

    result = {
        "score": int(round(100 * p)),
        "probability": round(p, 4),
        "metadata_probability": round(p_meta, 4),
        "blend": blend,
        "fired_features": contribs[:6],
        "all_contributions": contribs,
        "transcript_measures": {k: round(v, 3) for k, v in measures.items()},
        "transcript_notes": notes,
        "model": {
            "version": model.get("version"),
            "n_rows_metadata": meta_layer.get("n_rows"),
            "n_rows_combined": model.get("combined", {}).get("n_rows"),
            "cv_auc_metadata": meta_layer.get("cv_auc_mean"),
            "cv_auc_combined": model.get("combined", {}).get("cv_auc_mean"),
            "trained_at": model.get("trained_at"),
            "label": model.get("label"),
        },
        "disclaimer": DISCLAIMER,
    }
    if stats:
        result["actual_stats"] = stats
    result["advice"] = advice(raw, measures, notes, layer, stats)
    return result


def advice(raw, measures, notes, layer, stats=None):
    """Concrete changes, each tied to a weight the fit actually produced."""
    weights = dict(zip(layer["features"], layer["weights"]))
    means = dict(zip(layer["features"], layer["means"]))
    tips = []

    for name in BINARY_FEATURES:
        w = weights.get(name, 0.0)
        if raw[name] == 0 and w > 0.05:
            tips.append(f"Add {FEATURE_LABELS[name]}: the fitted weight is {w:+.2f}, so its absence costs you.")
        elif raw[name] == 1 and w < -0.05:
            tips.append(f"Drop {FEATURE_LABELS[name]}: in this sample it correlates with lower engagement (weight {w:+.2f}).")

    for name in ("title_words", "title_len", "desc_log_len", "tags_count",
                 "title_outrage", "title_us_vs_them", "title_strong_claim"):
        w = weights.get(name, 0.0)
        if abs(w) < 0.05:
            continue
        above = raw[name] > means.get(name, 0.0)
        if w < 0 and above:
            tips.append(
                f"{FEATURE_LABELS[name].capitalize()}: {raw[name]:.3g} vs a sample average of "
                f"{means[name]:.3g}, and the fitted weight is negative ({w:+.2f}). Trim it."
            )
        elif w > 0 and not above:
            tips.append(
                f"{FEATURE_LABELS[name].capitalize()}: {raw[name]:.3g} vs a sample average of "
                f"{means[name]:.3g}, and the fitted weight is positive ({w:+.2f}). There is room to add."
            )

    for name, tip in TRANSCRIPT_TIPS.items():
        w = weights.get(name, 0.0)
        if not measures or abs(w) < 0.05:
            continue
        value, avg = measures.get(name, 0.0), means.get(name, 0.0)
        wrong_side = (w > 0 and value < avg) or (w < 0 and value > avg)
        if wrong_side:
            tips.append(f"{tip} (fitted weight {w:+.2f}; yours {value:.3g} vs average {avg:.3g})")

    arousal = 0.0
    if measures:
        arousal = max(
            measures.get("t_outrage_per_100", 0) / 1.5,
            measures.get("t_controversy_per_100", 0) / 2.0,
            measures.get("t_us_vs_them_per_100", 0) / 2.0,
        )
    if arousal > 0.6:
        tips.append(
            "Arousal check: anger, us-vs-them framing and callouts lift comments and also invite hostile replies, "
            "and they can put monetisation at risk. Use them only where you would defend the claim out loud."
        )

    if stats and stats.get("views"):
        er = ((stats.get("likes") or 0) + (stats.get("comments") or 0)) / max(1, stats["views"])
        tips.append(
            f"For reference, this video's own engagement rate is {er*100:.3f}% "
            f"(likes + comments per view: {stats.get('likes')} + {stats.get('comments')} on {stats['views']} views)."
        )
    if not tips:
        tips.append("Nothing in the fitted feature set flags a clear problem. The score is still a weak signal (see the AUC).")
    return tips


# --------------------------------------------------------------------------
# YouTube lookup
# --------------------------------------------------------------------------


ID_PATTERNS = [
    r"(?:v=|/v/|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})",
]


def video_id_from_url(url):
    for pat in ID_PATTERNS:
        m = re.search(pat, url or "")
        if m:
            return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", (url or "").strip()):
        return url.strip()
    return None


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "dopamine-predictor/2.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _iso_seconds(text):
    if not text or not text.startswith("PT"):
        return 0
    total, num = 0, ""
    for ch in text[2:]:
        if ch.isdigit():
            num += ch
        else:
            total += {"H": 3600, "M": 60, "S": 1}.get(ch, 0) * int(num or 0)
            num = ""
    return total


def fetch_video(url, api_key=None):
    """Return dict(title, description, tags_count, duration_sec, stats, source)."""
    vid = video_id_from_url(url)
    if not vid:
        raise ValueError(f"could not find a YouTube video id in {url!r}")
    api_key = api_key or os.environ.get("YOUTUBE_API_KEY", "").strip()
    if api_key:
        q = urllib.parse.urlencode(
            {"part": "snippet,statistics,contentDetails", "id": vid, "key": api_key}
        )
        data = _get_json(f"https://www.googleapis.com/youtube/v3/videos?{q}")
        items = data.get("items") or []
        if not items:
            raise ValueError(f"YouTube returned no video for id {vid} (private, deleted, or wrong id)")
        it = items[0]
        sn, st, cd = it["snippet"], it.get("statistics", {}), it.get("contentDetails", {})
        return {
            "video_id": vid,
            "title": sn.get("title", ""),
            "description": sn.get("description", ""),
            "tags_count": len(sn.get("tags") or []),
            "duration_sec": _iso_seconds(cd.get("duration", "")),
            "stats": {
                "views": int(st["viewCount"]) if "viewCount" in st else None,
                "likes": int(st["likeCount"]) if "likeCount" in st else None,
                "comments": int(st["commentCount"]) if "commentCount" in st else None,
                "published_at": sn.get("publishedAt"),
            },
            "source": "YouTube Data API v3",
        }
    q = urllib.parse.urlencode({"url": f"https://www.youtube.com/watch?v={vid}", "format": "json"})
    data = _get_json(f"https://www.youtube.com/oembed?{q}")
    return {
        "video_id": vid,
        "title": data.get("title", ""),
        "description": "",
        "tags_count": 0,
        "duration_sec": 0,
        "stats": None,
        "source": "YouTube oEmbed (no API key: description and duration unavailable)",
    }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def render(res, source_note=""):
    lines = []
    lines.append(f"Score: {res['score']}/100")
    if source_note:
        lines.append(f"Source: {source_note}")
    lines.append(f"Model: {res['blend']}")
    lines.append(
        f"  probability: {res['probability']:.2f}   "
        f"(metadata layer alone: {res['metadata_probability']:.2f})"
    )
    lines.append("")
    lines.append("What pushed the score (standardised contribution):")
    for c in res["fired_features"]:
        arrow = "+" if c["contribution"] >= 0 else "-"
        lines.append(
            f"  {arrow} {c['label']}: {c['contribution']:+.3f} "
            f"(this video: {c.get('display', c['value'])}, sample average {c['sample_average']})"
        )
    if res["transcript_measures"]:
        lines.append("")
        lines.append("Transcript measures (raw numbers the fitted layer reads):")
        for k, v in res["transcript_measures"].items():
            lines.append(f"  {TRANSCRIPT_LABELS.get(k, k):42s} {v:8.3f}")
    if res["advice"]:
        lines.append("")
        lines.append("What to change:")
        for t in res["advice"]:
            lines.append(f"  - {t}")
    lines.append("")
    lines.append(res["disclaimer"])
    lines.append(
        f"Model: metadata fitted on {res['model']['n_rows_metadata']} real videos "
        f"(CV AUC {res['model']['cv_auc_metadata']}), transcript layer on "
        f"{res['model']['n_rows_combined']} (CV AUC {res['model']['cv_auc_combined']}). 0.5 = coin flip."
    )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="dopamine-predictor",
        description="Score how likely a video is to earn engagement, from its metadata and transcript.",
    )
    src = ap.add_argument_group("what to score")
    src.add_argument("--url", help="YouTube URL or video id")
    src.add_argument("--title", help="video title")
    src.add_argument("--description", help="video description")
    src.add_argument("--description-file", help="file holding the description")
    src.add_argument("--transcript", help="transcript text")
    src.add_argument("--transcript-file", help="file holding the transcript")
    src.add_argument("--duration", type=int, default=0, help="duration in seconds (needed for pace and Shorts detection)")
    src.add_argument("--tags", type=int, default=0, help="number of tags on the video")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    if not (args.url or args.title):
        ap.error("give --url, or --title (with optional description/transcript)")

    model = load_model(args.model)
    title, description, duration, tags, stats, source = args.title or "", args.description or "", args.duration, args.tags, None, ""

    if args.url:
        info = fetch_video(args.url)
        title = info["title"]
        description = info["description"]
        duration = info["duration_sec"] or duration
        tags = info["tags_count"]
        stats = info["stats"]
        source = info["source"]

    if args.description_file:
        description = _read(args.description_file)
    transcript = args.transcript or ""
    if args.transcript_file:
        transcript = _read(args.transcript_file)

    res = score(
        model,
        title=title,
        description=description,
        tags_count=tags,
        duration_sec=duration,
        transcript=transcript,
        stats=stats,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(render(res, source))
    return 0


if __name__ == "__main__":
    sys.exit(main())
