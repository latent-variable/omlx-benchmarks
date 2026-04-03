# Dense + Medium MoE Comparison on MLX MacBook M5 128GB

## Headline
- Qwen 3.5 122B A10B 4-bit is the overall speed leader. It wins 6/6 prompt sizes in single-request generation TPS and 4/4 batch sizes in continuous-batching generation TPS.
- Qwen 3.5 27B 4-bit is the memory-efficiency leader, averaging 19.9 GB peak memory versus 69.4 GB for Qwen 3.5 122B A10B 4-bit.
- At 64K prompt length, Qwen 3.5 122B A10B 4-bit leads generation throughput at 23.8 tok/s; next is Qwen 3.5 27B 4-bit at 16.4 tok/s.
- At 8x continuous batching, Qwen 3.5 122B A10B 4-bit reaches 114.3 tok/s with 1.85x speedup and 20.6s end-to-end latency.

## Single-Request Leader Counts
| Metric | Model | Wins |
| --- | --- | --- |
| TTFT | Qwen 3.5 122B A10B 4-bit | 6 |
| TTFT | Qwen 3.5 27B 4-bit | 0 |
| TTFT | Gemma 4 31B IT 4-bit | 0 |
| Generation TPS | Qwen 3.5 122B A10B 4-bit | 6 |
| Generation TPS | Qwen 3.5 27B 4-bit | 0 |
| Generation TPS | Gemma 4 31B IT 4-bit | 0 |
| Overall Throughput | Qwen 3.5 122B A10B 4-bit | 6 |
| Overall Throughput | Qwen 3.5 27B 4-bit | 0 |
| Overall Throughput | Gemma 4 31B IT 4-bit | 0 |
| Peak Memory | Qwen 3.5 27B 4-bit | 6 |
| Peak Memory | Gemma 4 31B IT 4-bit | 0 |
| Peak Memory | Qwen 3.5 122B A10B 4-bit | 0 |

## Continuous-Batching Leader Counts
| Metric | Model | Wins |
| --- | --- | --- |
| Generation TPS | Qwen 3.5 122B A10B 4-bit | 4 |
| Generation TPS | Qwen 3.5 27B 4-bit | 0 |
| Generation TPS | Gemma 4 31B IT 4-bit | 0 |
| Batching Speedup (>1x only) | Qwen 3.5 27B 4-bit | 3 |
| Batching Speedup (>1x only) | Gemma 4 31B IT 4-bit | 0 |
| Batching Speedup (>1x only) | Qwen 3.5 122B A10B 4-bit | 0 |

## Average Single-Request Metrics
| model_label | Avg TTFT (ms) | Avg tg TPS | Avg Throughput | Avg Peak Mem (GB) |
| --- | --- | --- | --- | --- |
| Gemma 4 31B IT 4-bit | 59547.6 | 13.2 | 284.0 | 22.3 |
| Qwen 3.5 122B A10B 4-bit | 27480.6 | 47.7 | 813.3 | 69.4 |
| Qwen 3.5 27B 4-bit | 41920.2 | 24.4 | 410.1 | 19.9 |

## 1K Prompt Snapshot
| Model | TTFT (ms) | tg TPS | Throughput | Peak Mem (GB) |
| --- | --- | --- | --- | --- |
| Qwen 3.5 27B 4-bit | 2284.0 | 27.3 | 165.3 | 15.8 |
| Gemma 4 31B IT 4-bit | 2743.9 | 18.8 | 120.8 | 18.9 |
| Qwen 3.5 122B A10B 4-bit | 1002.2 | 61.7 | 374.4 | 65.6 |

## 64K Prompt Snapshot
| Model | TTFT (ms) | tg TPS | Throughput | Peak Mem (GB) |
| --- | --- | --- | --- | --- |
| Qwen 3.5 27B 4-bit | 144520.7 | 16.4 | 431.0 | 26.9 |
| Gemma 4 31B IT 4-bit | 212604.7 | 5.5 | 278.2 | 28.6 |
| Qwen 3.5 122B A10B 4-bit | 111873.7 | 23.8 | 560.0 | 76.1 |

## 8x Continuous-Batching Snapshot
| Model | tg TPS | Speedup | TTFT (ms) | E2E (s) |
| --- | --- | --- | --- | --- |
| Qwen 3.5 27B 4-bit | 58.3 | 2.1 | 15395.1 | 33.0 |
| Gemma 4 31B IT 4-bit | 32.6 | 1.7 | 20334.4 | 51.7 |
| Qwen 3.5 122B A10B 4-bit | 114.3 | 1.9 | 11658.0 | 20.6 |

## Peak Continuous-Batching Metrics
| model_label | Best Batch tg TPS | Best Speedup | Worst Batch TTFT (ms) |
| --- | --- | --- | --- |
| Gemma 4 31B IT 4-bit | 32.6 | 1.7 | 20334.4 |
| Qwen 3.5 122B A10B 4-bit | 114.3 | 1.8 | 11658.0 |
| Qwen 3.5 27B 4-bit | 58.3 | 2.1 | 15395.1 |

Charts:
- `charts/dense_and_medium_moe_single_request_comparison.png`
- `charts/dense_and_medium_moe_continuous_batching_comparison.png`
