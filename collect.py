"""Pull real YouTube video stats to calibrate the engagement model.

Uses the YouTube Data API v3 with your own key (free quota, no billing):
    export YOUTUBE_API_KEY=...
    python collect.py --channel @100aMonth --out data/videos.csv

Quota notes: search.list costs 100 units per call, videos.list costs 1 unit per
call for up to 50 ids, playlistItems costs 1 unit per 50 items. The free daily
quota is 10,000 units.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/youtube/v3"

# Search queries chosen to span the finance/investing niche this user's channel
# lives in, plus a few broader ones so the sample is not one creator's style.
DEFAULT_QUERIES = [
    "how to invest 100 dollars a month",
    "index fund investing for beginners",
    "stock market explained simply",
    "sip investment explained",
    "how to save money fast",
    "dividend investing for beginners",
    "etf investing 2026",
    "compound interest explained",
    "personal finance tips",
    "why you are broke",
    "how i made money in stocks",
    "investing mistakes beginners make",
    "nifty 50 investing",
    "bitcoin explained",
    "nvidia stock analysis",
    "how to read a stock chart",
    "budgeting for beginners",
    "financial freedom plan",
    "money habits that changed my life",
    "how to start investing with 500 rupees",
]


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


def resolve_channel(handle, key):
    data = api_get("channels", {"part": "contentDetails,snippet", "forHandle": handle.lstrip("@")}, key)
    items = data.get("items") or []
    if not items:
        return None
    return {
        "id": items[0]["id"],
        "title": items[0]["snippet"]["title"],
        "uploads": items[0]["contentDetails"]["relatedPlaylists"]["uploads"],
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


def search_ids(query, key, per_query=50):
    data = api_get(
        "search",
        {
            "part": "id",
            "q": query,
            "type": "video",
            "maxResults": min(50, per_query),
            "order": "relevance",
            "relevanceLanguage": "en",
        },
        key,
    )
    return [it["id"]["videoId"] for it in data.get("items", []) if it.get("id", {}).get("videoId")]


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
    ap.add_argument("--channel", default="@100aMonth")
    ap.add_argument("--out", default="data/videos.csv")
    ap.add_argument("--queries", default="", help="file with one search query per line")
    ap.add_argument("--per-query", type=int, default=50)
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--append", action="store_true", help="merge into an existing --out file instead of overwriting")
    args = ap.parse_args()

    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        sys.exit("Set YOUTUBE_API_KEY first (free key from Google Cloud console, YouTube Data API v3).")

    ids = []
    if args.channel:
        ch = resolve_channel(args.channel, key)
        if ch:
            print(f"channel: {ch['title']} ({ch['id']})", file=sys.stderr)
            ids += channel_video_ids(ch["uploads"], key)
            print(f"  {len(ids)} videos from the channel", file=sys.stderr)

    if not args.skip_search:
        if args.queries:
            with open(args.queries, encoding="utf-8") as f:
                queries = [q.strip() for q in f if q.strip()]
        else:
            queries = DEFAULT_QUERIES
        for q in queries:
            try:
                got = search_ids(q, key, args.per_query)
            except SystemExit as e:
                print(f"  search failed for {q!r}: {e}", file=sys.stderr)
                break
            ids += got
            print(f"  search {q!r}: {len(got)} ids", file=sys.stderr)
            time.sleep(0.3)

    seen, unique = set(), []
    for vid in ids:
        if vid not in seen:
            seen.add(vid)
            unique.append(vid)
    print(f"fetching stats for {len(unique)} unique videos", file=sys.stderr)
    if args.append and os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
        have = {r["video_id"] for r in old}
        unique = [v for v in unique if v not in have]
        print(f"  {len(have)} already collected, fetching {len(unique)} new", file=sys.stderr)
    else:
        old = []
    rows = fetch_videos(unique, key)
    if old:
        rows = old + rows

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
