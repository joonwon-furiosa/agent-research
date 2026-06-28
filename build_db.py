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


# On-topic gate: a paper must look like an LLM/language-model *inference* paper.
TOPIC_REQUIRE_ANY = ("llm", "large language model", "language model", "transformer", "gpt", "llama")
INFERENCE_REQUIRE_ANY = ("inference", "decoding", "serving", "latency", "throughput",
                         "quantiz", "kv cache", "kv-cache", "speculative", "prefill")
# Off-topic domains that keep contaminating an "LLM inference" corpus.
TOPIC_EXCLUDE = ("nerf", "super-resolution", "super resolution", "image super",
                 "object detection", "semantic segmentation", "image classification",
                 "point cloud", "speech recognition", "text-to-image", "text to image",
                 "diffusion model", "video generation", "medical imaging", "recommendation",
                 "autonomous driving", "robot")


def is_on_topic(p: dict) -> bool:
    hay = f"{p.get('title','')} {p.get('abstract','')}".lower()
    if any(bad in hay for bad in TOPIC_EXCLUDE):
        return False
    if not any(t in hay for t in TOPIC_REQUIRE_ANY):
        return False
    if not any(t in hay for t in INFERENCE_REQUIRE_ANY):
        return False
    return True


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def fetch_arxiv(topic: str, n: int) -> list[dict]:
    import httpx  # local import so --offline works without httpx quirks
    # Category-restricted, topic-forced query (cs.CL/cs.LG/cs.AR), then locally
    # filter to on-topic LLM-inference papers and dedupe. Over-fetch so the on-topic
    # survivors still reach n.
    query = ('(cat:cs.CL OR cat:cs.LG OR cat:cs.AR) AND '
             '(abs:"large language model" OR abs:"language model" OR abs:LLM OR ti:LLM) AND '
             '(abs:inference OR abs:decoding OR abs:serving OR abs:quantization OR ti:inference)')
    import time
    # On-topic survival is ~99%, so a modest over-fetch is enough; large max_results
    # makes arXiv slow/time out (which would silently fall back to the synthetic corpus).
    params = {"search_query": query, "start": 0, "max_results": min(max(n * 2, 80), 400),
              "sortBy": "relevance", "sortOrder": "descending"}
    fetched: list[dict] = []
    last_exc: Exception | None = None
    with httpx.Client(timeout=120, trust_env=False) as client:
        for attempt in range(5):  # arXiv rate-limits (429); back off and retry
            try:
                r = client.get(ARXIV_API, params=params)
                r.raise_for_status()
                fetched = parse_arxiv_atom(r.text)
                if fetched:
                    break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                print(f"[build_db] arXiv attempt {attempt + 1}/5 failed: {exc}")
            time.sleep(20 * (attempt + 1))
    if not fetched and last_exc:
        raise last_exc

    on_topic = [p for p in fetched if is_on_topic(p)]
    # dedupe by normalized title, keep first occurrence
    seen: set[str] = set()
    deduped: list[dict] = []
    for p in on_topic:
        key = _norm_title(p["title"])
        if key and key not in seen:
            seen.add(key)
            deduped.append(p)
    print(f"[build_db] arXiv returned {len(fetched)}, on-topic {len(on_topic)}, deduped {len(deduped)}")

    papers = deduped[:n]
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
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="permit synthetic fallback when arXiv fetch fails (default: abort)")
    args = ap.parse_args()

    source = "arxiv"
    papers: list[dict] = []
    if not args.offline:
        try:
            papers = fetch_arxiv(args.topic, args.max)
        except Exception as exc:
            print(f"[build_db] arXiv fetch failed ({exc}).")
            if not args.allow_synthetic:
                print("[build_db] keeping existing data/papers.json (use --offline or "
                      "--allow-synthetic to write a synthetic corpus). Aborting.")
                raise SystemExit(1)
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
