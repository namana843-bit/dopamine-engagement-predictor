"""Split the raw transcript capture into one text file per video.

    python split_transcripts.py --in transcripts.jsonl --out data/transcripts

The capture is one JSON object per video: {id, segs, words, text}. YouTube's
transcript panel prefixes every segment with its timestamp and a spoken
duration ("0:12 3 seconds ..."), so that prefix is stripped here.
"""

import argparse
import json
import os
import re
import sys

TS = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s+\d+\s+seconds?\s+")


def clean(text):
    text = TS.sub(" ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="/tmp/transcripts.jsonl")
    ap.add_argument("--out", default="data/transcripts")
    ap.add_argument("--min-words", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ok = bad = 0
    words = []
    seen = set()
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            vid = d.get("id", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) or vid in seen:
                bad += 1
                continue
            text = clean(d.get("text", ""))
            n = len(text.split())
            if n < args.min_words:
                bad += 1
                continue
            seen.add(vid)
            with open(os.path.join(args.out, vid + ".txt"), "w", encoding="utf-8") as out:
                out.write(text)
            ok += 1
            words.append(n)
    print(f"wrote {ok} transcripts ({bad} skipped), mean {sum(words)/max(1,len(words)):.0f} words", file=sys.stderr)


if __name__ == "__main__":
    main()
