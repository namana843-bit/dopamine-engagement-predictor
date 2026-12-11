"""Pull real YouTube video stats to calibrate the engagement model.

Uses the YouTube Data API v3 with your own key (free quota, no billing):
    export YOUTUBE_API_KEY=...
    python collect.py --channels channels.csv --per-channel 200 --out data/videos.csv

Quota notes: playlistItems and videos.list cost 1 unit per call of up to 50
items, so ~200 videos per channel costs about 8 units. search.list costs 100
units per call and has its own separate 100-calls-per-day limit, which is why
this script resolves channels from channels.csv by id or handle and never
searches.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/youtube/v3"


def api_get(path, params, key):
    params = dict(params)
    params["key"] = key
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code in (500, 503) and attempt < 2:
                time.sleep(2)
                continue
            raise SystemExit(f"API error {e.code} on {path}: {body[:400]}")
    raise SystemExit("unreachable")


def resolve_channel(row, key):
    """Return (channel_id, title, uploads_playlist) for one channels.csv row."""
    cid = (row.get("channel_id") or "").strip()
    handle = (row.get("handle") or "").strip()
    part = "snippet,statistics,contentDetails"
    if cid:
        data = api_get("channels", {"part": part, "id": cid}, key)
    elif handle:
        data = api_get("channels", {"part": part, "forHandle": handle.lstrip("@")}, key)
    else:
        return None
    items = data.get("items") or []
    if not items:
        return None
    it = items[0]
    return {
        "channel_id": it["id"],
        "title": it["snippet"]["title"],
        "subs": int(it["statistics"].get("subscriberCount", 0) or 0),
        "uploads": it["contentDetails"]["relatedPlaylists"]["uploads"],
        "sector": row.get("sector", ""),
        "handle": handle,
    }


def channel_video_ids(uploads_playlist, key, limit=200):
    ids, token = [], None
    while len(ids) < limit:
        params = {"part": "contentDetails", "playlistId": uploads_playlist, "maxResults": 50}
        if token:
            params["pageToken"] = token
        data = api_get("playlistItems", params, key)
        for it in data.get("items", []):
            vid = it.get("contentDetails", {}).get("videoId")
            if vid:
                ids.append(vid)
        token = data.get("nextPageToken")
        if not token:
            break
    return ids[:limit]


def iso8601_duration_seconds(text):
    # PT1H2M3S / PT45S / PT12M
    if not text or not text.startswith("PT"):
        return 0
    text = text[2:]
    total, num = 0, ""
    for ch in text:
        if ch.isdigit():
            num += ch
        else:
            n = int(num or 0)
            total += {"H": 3600, "M": 60, "S": 1}.get(ch, 0) * n
            num = ""
    return total


def fetch_videos(ids, key):
    rows = []
    for i in range(0, len(ids), 50):
        batch = ids[i : i + 50]
        data = api_get(
            "videos",
            {"part": "snippet,statistics,contentDetails", "id": ",".join(batch), "maxResults": 50},
            key,
        )
        for it in data.get("items", []):
            sn, st, cd = it.get("snippet", {}), it.get("statistics", {}), it.get("contentDetails", {})
            if sn.get("liveBroadcastContent") in ("live", "upcoming"):
                continue
            if "viewCount" not in st:
                continue
            rows.append(
                {
                    "video_id": it["id"],
                    "channel_id": sn.get("channelId", ""),
                    "channel_title": sn.get("channelTitle", ""),
                    "title": sn.get("title", ""),
                    "description": sn.get("description", ""),
                    "tags": "|".join(sn.get("tags", []) or []),
                    "published_at": sn.get("publishedAt", ""),
                    "duration_sec": iso8601_duration_seconds(cd.get("duration", "")),
                    "views": int(st.get("viewCount", 0)),
                    "likes": int(st["likeCount"]) if "likeCount" in st else "",
                    "comments": int(st["commentCount"]) if "commentCount" in st else "",
                    "has_captions": cd.get("caption", "false"),
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="channels.csv", help="csv with channel_id/handle + sector")
    ap.add_argument("--per-channel", type=int, default=200)
    ap.add_argument("--out", default="data/videos.csv")
    args = ap.parse_args()

    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        sys.exit("Set YOUTUBE_API_KEY first (free key from Google Cloud console, YouTube Data API v3).")

    with open(args.channels, newline="", encoding="utf-8") as f:
        chans = list(csv.DictReader(f))

    meta, rows = [], []
    for row in chans:
        ch = resolve_channel(row, key)
        label = row.get("name") or row.get("handle") or row.get("channel_id")
        if not ch:
            print(f"  !! could not resolve {label}", file=sys.stderr)
            continue
        ids = channel_video_ids(ch["uploads"], key, args.per_channel)
        got = fetch_videos(ids, key)
        for r in got:
            r["sector"] = ch["sector"]
        rows += got
        meta.append({**ch, "videos": len(got)})
        print(f"  {ch['title'][:34]:34s} {ch['sector']:14s} subs={ch['subs']:>10} videos={len(got)}", file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if rows:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(os.path.dirname(args.out) or ".", "channels.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {len(rows)} rows from {len(meta)} channels to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
