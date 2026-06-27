#!/usr/bin/env python3
"""Build the canonical paper corpus (the "DB") once, so every run analyzes the
exact same papers in the same order — required for a reproducible, GPU-vs-Furiosa
same-path comparison.

Usage:
    python build_db.py                          # default topic, 50 papers
    python build_db.py --topic "..." --max 50   # custom
    python build_db.py --offline                # deterministic synthetic corpus (no network)

Writes data/papers.json. On the FuriosaAI box (with network), this fetches real
arXiv metadata; offline it falls back to a deterministic synthetic corpus so the
demo still has a fixed DB.
"""

import argparse
import datetime as dt
import json
import os
import re
import xml.etree.ElementTree as ET

import mock

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOPIC = "efficient LLM inference on NPUs"
ARXIV_API = os.environ.get("ARXIV_API", "https://export.arxiv.org/api/query")


def build_text(title: str, authors: list[str], abstract: str) -> str:
    return "\n\n".join([
        f"Title: {title}",
        f"Authors: {', '.join(authors)}",
        f"Abstract: {abstract}",
    ])


def parse_arxiv_atom(xml_text: str) -> list[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    root = ET.fromstring(xml_text)
    for idx, e in enumerate(root.findall("a:entry", ns), start=1):
        title = re.sub(r"\s+", " ", (e.findtext("a:title", "", ns) or "").strip())
        authors = [(a.findtext("a:name", "", ns) or "").strip() for a in e.findall("a:author", ns)][:6]
        abstract = re.sub(r"\s+", " ", (e.findtext("a:summary", "", ns) or "").strip())
        out.append({
            "id": idx,
            "title": title,
            "authors": authors,
            "year": (e.findtext("a:published", "", ns) or "")[:4],
            "abstract": abstract,
            "text": build_text(title, authors, abstract),
            "text_source": "arxiv_abstract",
            "url": (e.findtext("a:id", "", ns) or "").strip(),
        })
    return out


def fetch_arxiv(topic: str, n: int) -> list[dict]:
    import httpx  # local import so --offline works without httpx quirks
    params = {"search_query": f"all:{topic}", "start": 0, "max_results": n,
              "sortBy": "relevance", "sortOrder": "descending"}
    with httpx.Client(timeout=60, trust_env=False) as client:
        r = client.get(ARXIV_API, params=params)
        r.raise_for_status()
        papers = parse_arxiv_atom(r.text)
    # stable order: by arxiv id ascending, then re-number
    papers.sort(key=lambda p: p["url"])
    for i, p in enumerate(papers, start=1):
        p["id"] = i
    return papers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default=DEFAULT_TOPIC)
    ap.add_argument("--max", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "data", "papers.json"))
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    source = "arxiv"
    papers: list[dict] = []
    if not args.offline:
        try:
            papers = fetch_arxiv(args.topic, args.max)
        except Exception as exc:
            print(f"[build_db] arXiv fetch failed ({exc}); using deterministic synthetic corpus")
    if not papers:
        papers = mock.generate_mock_papers(args.topic, args.max)
        for p in papers:
            p.setdefault("text", build_text(p.get("title", ""), p.get("authors", []), p.get("abstract", "")))
            p.setdefault("text_source", "synthetic_abstract")
        source = "synthetic"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "topic": args.topic,
        "source": source,
        "generated": dt.datetime.utcnow().isoformat() + "Z",
        "count": len(papers),
        "papers": papers,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[build_db] wrote {len(papers)} papers (source={source}) -> {args.out}")


if __name__ == "__main__":
    main()
