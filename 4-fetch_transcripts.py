"""Fetch transcripts (captions) for collected videos, one text file per video.

    python fetch_transcripts.py --data data/videos.csv --per-channel 45 --out data/transcripts

Uses yt-dlp's metadata dump to find the caption track, then downloads the
track and flattens it to plain text. No API quota is used; nothing is
downloaded except the caption file. Prefers a human-written English track and
falls back to YouTube's automatic captions.

Resumable: a video whose .txt already exists is skipped, so a rerun after a
rate limit only fetches what is missing.
"""

import argparse
import csv
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

MIN_VIEWS = 500
MIN_AGE_DAYS = 30
MAX_AGE_DAYS = 730


def pick_track(info):
    """Choose the best English caption track: (url, kind)."""
    subs = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}

    def best(tracks, langs):
        for lang in langs:
            for t in tracks.get(lang, []) or []:
                if t.get("ext") in ("json3", "srv3", "vtt", "srv1"):
                    return t
        return None

    t = best(subs, ["en", "en-US", "en-GB", "en-orig"])
    if t:
        return t["url"], "manual"
    t = best(auto, ["en-orig", "en", "en-US", "en-GB"])
    if t:
        return t["url"], "auto"
    return None, None


def flatten(payload, ext):
    """Turn a caption track into one plain-text string."""
    if ext == "json3":
        data = json.loads(payload)
        out = []
        for ev in data.get("events", []) or []:
            segs = ev.get("segs") or []
            line = "".join(s.get("utf8", "") for s in segs).strip()
            if line:
                out.append(line)
        return join_lines(out)
    text = payload.decode("utf-8", "replace")
    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.splitlines()]
        keep = []
        for ln in lines:
            if not ln or ln == "WEBVTT" or "-->" in ln or ln.isdigit() or ln.startswith(("Kind:", "Language:", "NOTE")):
                continue
            keep.append(ln)
        if keep:
            out.append(" ".join(keep))
    return join_lines(out)


def join_lines(lines):
    """Auto captions repeat the previous line as they scroll; drop the repeats."""
    out = []
    for ln in lines:
        ln = re.sub(r"<[^>]+>", "", ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        if not ln:
            continue
        if out and (ln == out[-1] or ln in out[-1] or out[-1] in ln):
            if len(ln) > len(out[-1]):
                out[-1] = ln
            continue
        out.append(ln)
    return " ".join(out).strip()


def one(video_id, outdir):
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        p = subprocess.run(
            ["yt-dlp", "--dump-json", "--skip-download", "--no-warnings", url],
            capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        return video_id, "timeout", 0
    if p.returncode != 0:
        err = (p.stderr or "").strip().splitlines()
        msg = err[-1][:80] if err else "yt-dlp failed"
        return video_id, "error:" + msg, 0
    try:
        info = json.loads(p.stdout)
    except json.JSONDecodeError:
        return video_id, "bad json", 0
    track, kind = pick_track(info)
    if not track:
        return video_id, "no captions", 0
    try:
        with urllib.request.urlopen(track, timeout=60) as r:
            payload = r.read()
    except Exception as e:  # noqa: BLE001 - one bad track should not stop the run
        return video_id, "track error:" + str(e)[:60], 0
    ext = track.rsplit("fmt=", 1)[-1].split("&")[0] if "fmt=" in track else ("json3" if track.endswith("json3") else "vtt")
    try:
        text = flatten(payload, ext)
    except Exception as e:  # noqa: BLE001
        return video_id, "parse error:" + str(e)[:60], 0
    if len(text.split()) < 40:
        return video_id, "too short", len(text.split())
    with open(os.path.join(outdir, video_id + ".txt"), "w", encoding="utf-8") as f:
        f.write(text)
    return video_id, kind, len(text.split())


def select_rows(path, per_channel):
    now = dt.datetime.now(dt.timezone.utc)
    by_channel = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("likes") or not r.get("views"):
                continue
            if int(r["views"]) < MIN_VIEWS or int(r["duration_sec"] or 0) <= 0:
                continue
            try:
                pub = dt.datetime.fromisoformat(r["published_at"].replace("Z", "+00:00"))
            except ValueError:
                continue
            if not (MIN_AGE_DAYS <= (now - pub).days <= MAX_AGE_DAYS):
                continue
            by_channel.setdefault(r["channel_id"], []).append(r)
    picked = []
    for rows in by_channel.values():
        rows.sort(key=lambda r: r["published_at"], reverse=True)
        picked += rows[:per_channel]
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/videos.csv")
    ap.add_argument("--per-channel", type=int, default=45)
    ap.add_argument("--out", default="data/transcripts")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-total", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = select_rows(args.data, args.per_channel)
    todo = [r["video_id"] for r in rows if not os.path.exists(os.path.join(args.out, r["video_id"] + ".txt"))]
    if args.max_total:
        todo = todo[: args.max_total]
    print(f"{len(rows)} candidate videos, {len(todo)} transcripts to fetch", file=sys.stderr)

    ok = failed = 0
    counts = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one, vid, args.out): vid for vid in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            vid, status, words = fut.result()
            counts[status] = counts.get(status, 0) + 1
            if status in ("manual", "auto"):
                ok += 1
            else:
                failed += 1
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  ok={ok} failed={failed}", file=sys.stderr)
    print("status counts:", json.dumps(counts, indent=2)[:800], file=sys.stderr)
    print(f"wrote {ok} transcripts to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
