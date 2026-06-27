"""Mock dataset + synthetic streaming for offline / no-hardware demos.

Lets the Research Swarm demo run end-to-end without live model endpoints or
network: a bundled 50-paper dataset, role-aware fake token streaming, and a
synthetic power trace.
"""

import asyncio
import hashlib
import json
import random
from typing import Any, AsyncIterator

TECHNIQUES = [
    "Quantization", "KV-cache compression", "Speculative decoding",
    "Mixture-of-Experts routing", "FlashAttention", "Structured pruning",
    "Low-rank adaptation", "Paged attention", "Continuous batching",
    "Knowledge distillation", "INT8 inference", "FP8 quantization",
    "Sparse attention", "Token merging", "Early-exit inference",
    "Weight streaming", "Tensor parallelism", "Activation recomputation",
    "Rotary cache reuse", "Dynamic batching",
]
TARGETS = [
    "for LLM inference", "on NPUs", "on edge accelerators",
    "for long-context models", "under memory constraints",
    "for high-throughput serving", "on custom silicon", "for energy efficiency",
]
VENUES = ["arXiv", "NeurIPS", "ICML", "MLSys", "ICLR", "ASPLOS"]


def generate_mock_papers(topic: str, n: int = 50) -> list[dict[str, Any]]:
    seed = int(hashlib.md5(topic.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    papers, seen = [], set()
    idx = 1
    while len(papers) < n:
        tech = rng.choice(TECHNIQUES)
        tgt = rng.choice(TARGETS)
        title = f"{tech} {tgt}"
        if title in seen:
            title = f"{title}: a {rng.choice(['scalable','practical','hardware-aware','efficient'])} study"
        seen.add(title)
        year = str(rng.choice([2022, 2023, 2023, 2024, 2024, 2025]))
        speedup = round(rng.uniform(1.3, 4.8), 1)
        mem = rng.choice([20, 30, 40, 50, 60, 75])
        papers.append({
            "id": idx,
            "title": title,
            "authors": [f"Author {chr(65 + rng.randint(0, 25))}.", f"Author {chr(65 + rng.randint(0, 25))}."],
            "year": year,
            "abstract": (
                f"We study {tech.lower()} {tgt}. Our method reduces latency by {speedup}x and "
                f"memory by {mem}% versus a strong baseline, evaluated on common benchmarks. "
                f"We analyze trade-offs in accuracy, throughput, and hardware utilization, and "
                f"discuss limitations for deployment {tgt}."
            ),
            "url": f"https://arxiv.org/abs/24{idx:02d}.{rng.randint(10000, 99999)}",
            "_speedup": speedup, "_mem": mem,
        })
        idx += 1
    return papers


def mock_card(paper: dict[str, Any]) -> str:
    return json.dumps({
        "problem": f"Efficient inference: {paper['title']}",
        "method": paper["title"],
        "datasets": "WikiText-103, MMLU, LongBench",
        "metrics": "latency, throughput, memory, accuracy",
        "results": f"{paper.get('_speedup', 2.0)}x speedup, {paper.get('_mem', 40)}% memory cut",
        "limitations": "accuracy drop on long-context; calibration sensitive",
        "hardware": "NPU / GPU A100 / edge",
    }, ensure_ascii=False)


def mock_text(kind: str, ctx: str = "") -> str:
    if kind == "plan":
        return ("Plan: (1) ingest 50 papers on efficient LLM inference, (2) extract structured "
                "cards per paper, (3) cluster into themes, (4) run 8 analyst angles plus per-cluster "
                "deep-dives, (5) synthesize a grounded report. Workers: Llama 3.1 8B + Qwen3 8B; "
                "master: Qwen3 32B.")
    if kind == "analyst":
        return (f"{ctx}: Across the corpus, methods converge on quantization and KV-cache "
                "compression [#3][#11]; speculative decoding shows the largest latency gains [#7]. "
                "Trade-offs center on accuracy under aggressive compression. Hardware-aware variants "
                "report the best throughput-per-watt [#21].")
    if kind == "report":
        return ("# Efficient LLM Inference — Synthesized Review\n\n## Executive summary\n"
                "The field clusters into quantization, KV-cache compression, speculative decoding, "
                "and MoE routing. Reported speedups range 1.3–4.8x [#3][#7][#21].\n\n"
                "## Trends\nFP8 and hardware-aware kernels dominate 2024–2025.\n\n"
                "## Gaps\nLong-context accuracy under compression remains open.\n")
    return f"{ctx} analysis complete."


async def mock_stream(text: str, chunk: int = 4, delay: float = 0.02) -> AsyncIterator[str]:
    words = text.split(" ")
    for i in range(0, len(words), chunk):
        await asyncio.sleep(delay)
        yield " ".join(words[i:i + chunk]) + " "


def mock_usage(prompt: str, output: str) -> dict[str, int]:
    return {"promptTokens": max(1, len(prompt) // 4), "completionTokens": max(1, len(output) // 4)}


def mock_power(active_agents: int, base: int = 140, cap: int = 1200) -> float:
    load = min(active_agents, 60) / 60.0
    jitter = random.uniform(-15, 15)
    return min(cap, base + load * (cap - base) + jitter)
