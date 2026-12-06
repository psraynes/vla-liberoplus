# Spatial-repaired SmolVLA latency on NVIDIA A30

Job `2642412` profiled training run `2540524`, step `020000`. The protocol used
the same [fixed observation and timing boundary](../shared_speed_combined_v3/PROTOCOL.md)
as the released and Combined-v3 checkpoints. Batch size was one, with 50 warmup
queries and 300 synchronized fresh queries.

| Metric | Result |
|---|---:|
| End-to-end median per query | 201.19 ms |
| End-to-end p95 per query | 202.12 ms |
| Model forward median | 195.15 ms |
| Amortized median per executed action | 20.12 ms |
| Peak PyTorch allocation | 0.899 GiB |

The amortized rate divides query time by the ten executed actions. End-to-end
timing excludes simulation. `benchmark.json` preserves the numeric samples and
hashes with local account paths and the internal DNS suffix redacted.
