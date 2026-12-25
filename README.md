# TEPD Disaggregation Simulator

A tiny, dependency-free Python simulator for the serving architecture in
Cloudflare's article
[**Beyond prefill-decode: scaling open-weight multimodal LLMs with TEPD
disaggregation**](https://blog.cloudflare.com/tepd-disaggregation)
(published 2026-12-23; found via my
[ai-learning-daily](https://github.com/Shaktiprasadram22/ai-learning-daily)
reading list).

## The idea from the article

Serving a multimodal LLM is not just prefill and decode. Before prefill, a
request must be **tokenized** (CPU work) and its images run through a
**vision encoder** (GPU work). When those stages live on the prefill pod:

- one tokenizer worker can queue every request behind a single large one,
  leaving GPUs idle;
- the vision encoder's GPU memory is mostly idle, yet it shrinks the memory
  available for KV cache;
- an encoder failure can take a whole prefill pod down;
- scaling any stage means scaling the expensive prefill GPUs too.

Cloudflare split all four stages into independently scalable pools —
**tokenize, encode, prefill, decode (TEPD)** — orchestrated by their load
balancer. Two details make it more than "more pools":

1. **KV-cache-aware routing.** With the exact token sequence known up front,
   the balancer can estimate each prefill GPU's cached prefix and route to
   minimise time to first token (TTFT), with no session-affinity hints.
2. **Skipping redundant encoding.** Images fully covered by a reusable
   cached prefix are never re-encoded.

They report production results of **51.9% lower p95 TTFT** while serving
**24.2% more prompt tokens per second**, with the tokenizer on CPUs and
only four single-GPU encoder replicas for the whole deployment.

## What this project does

It models the same pipeline as queues of workers and runs one synthetic
workload through three architectures:

| Architecture | Tokenizer | Vision encoder | Prefill | Decode |
|---|---|---|---|---|
| `monolithic` | 1 worker in front of the pod | on the prefill GPU | 2 workers | 8 workers |
| `pd` | 2 workers | on the prefill GPU | 2 workers | 8 workers |
| `tepd` | 8 cheap CPU workers | own pool, cached images skipped | 2 workers, cache credited | 8 workers |

```text
                 ┌────────────┐   ┌────────────┐   ┌────────────┐   ┌────────────┐
  request ─────▶ │ tokenize   │─▶ │ encode     │─▶ │ prefill    │─▶ │ decode     │─▶ tokens
                 │ (CPU pool) │   │ (GPU pool) │   │ (GPU pool) │   │ (GPU pool) │
                 └────────────┘   └────────────┘   └────────────┘   └────────────┘
                        exact tokens ──▶ KV-cache-aware routing + skip cached images
```

## Run it

Requires Python 3.10+. No dependencies, no API keys.

```sh
python3 -m tepd_sim
python3 -m tepd_sim --image-share 0.8 --cache-hit-share 0.5 --arrival-gap-ms 8
python3 -m tepd_sim --json
python3 -m unittest discover -s tests -v
```

Sample output (default workload, seed 7):

```text
Workload: 300 requests, 45% with images, 35% cache-hit follow-ups, seed 7

architecture   TTFT p50   TTFT p95  total p95  prompt tok/s   cost  skipped encodes
-----------------------------------------------------------------------------------
monolithic     5444.7ms  11093.3ms  13640.4ms        53,626   10.1                0
pd             4387.8ms   8733.4ms  13557.1ms        53,861   10.2                0
tepd           1375.7ms   2888.6ms  13522.5ms        53,982   12.0              135
```

Things to try: raise `--image-share` and watch the monolithic prefill pool
queue behind encoding; raise `--cache-hit-share` and watch TEPD's skipped
encodes grow; lower `--arrival-gap-ms` until tokenization becomes the
bottleneck the article describes.

## Honest limitations

- Service-time constants are invented for teaching. The numbers show
  *where* queueing and redundant work appear, not what any real system
  achieves — Cloudflare's measured results are in the article.
- Requests are scheduled stage-by-stage in arrival order; there is no
  continuous batching, chunked prefill, or network transfer cost.
- TEPD costs more "cost units" here because it runs extra pools. The
  article's point is that those pools are cheap (CPUs, a handful of encoder
  GPUs) compared with the prefill capacity they unblock.

## Layout

- `tepd_sim/simulator.py` — request/workload model, stage pools, the three
  architectures, metrics.
- `tepd_sim/__main__.py` — the CLI.
- `tests/test_simulator.py` — determinism, cache-skip, and architecture
  comparison tests.

## Attribution

Independent learning project, not affiliated with Cloudflare. The article,
its title, and the production figures quoted above belong to Cloudflare;
read the original:
<https://blog.cloudflare.com/tepd-disaggregation>

Code is MIT-licensed (see `LICENSE`).
