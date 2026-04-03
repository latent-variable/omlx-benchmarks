# Small MoE Comparison on MLX MacBook M5 128GB

## Headline
- Qwen 3.5 35B A3B 4-bit is the overall speed leader. It wins 6/6 prompt sizes in single-request generation TPS and 4/4 batch sizes in continuous-batching generation TPS.
- Gemma 4 26B A4B IT 4-bit is the memory-efficiency leader, averaging 16.3 GB peak memory versus 21.5 GB for Qwen 3.5 35B A3B 4-bit.
- At 64K prompt length, Qwen 3.5 35B A3B 4-bit leads generation throughput at 68.0 tok/s; next is Gemma 4 26B A4B IT 4-bit at 31.7 tok/s.
- At 8x continuous batching, Qwen 3.5 35B A3B 4-bit reaches 424.5 tok/s with 3.31x speedup and 6.3s end-to-end latency.

## Single-Request Leader Counts
| Metric | Model | Wins |
| --- | --- | --- |
| TTFT | Gemma 4 26B A4B IT 4-bit | 5 |
| TTFT | Qwen 3.5 35B A3B 4-bit | 1 |
| Generation TPS | Qwen 3.5 35B A3B 4-bit | 6 |
| Generation TPS | Gemma 4 26B A4B IT 4-bit | 0 |
| Overall Throughput | Qwen 3.5 35B A3B 4-bit | 6 |
| Overall Throughput | Gemma 4 26B A4B IT 4-bit | 0 |
| Peak Memory | Gemma 4 26B A4B IT 4-bit | 6 |
| Peak Memory | Qwen 3.5 35B A3B 4-bit | 0 |

## Continuous-Batching Leader Counts
| Metric | Model | Wins |
| --- | --- | --- |
| Generation TPS | Qwen 3.5 35B A3B 4-bit | 4 |
| Generation TPS | Gemma 4 26B A4B IT 4-bit | 0 |
| Batching Speedup (>1x only) | Qwen 3.5 35B A3B 4-bit | 3 |
| Batching Speedup (>1x only) | Gemma 4 26B A4B IT 4-bit | 0 |

## Average Single-Request Metrics
| model_label | Avg TTFT (ms) | Avg tg TPS | Avg Throughput | Avg Peak Mem (GB) |
| --- | --- | --- | --- | --- |
| Gemma 4 26B A4B IT 4-bit | 7294.0 | 61.8 | 1958.9 | 16.3 |
| Qwen 3.5 35B A3B 4-bit | 7633.5 | 105.9 | 2257.6 | 21.5 |

## 1K Prompt Snapshot
| Model | TTFT (ms) | tg TPS | Throughput | Peak Mem (GB) |
| --- | --- | --- | --- | --- |
| Gemma 4 26B A4B IT 4-bit | 289.1 | 80.9 | 615.4 | 15.1 |
| Qwen 3.5 35B A3B 4-bit | 454.0 | 128.2 | 793.2 | 19.2 |

## 64K Prompt Snapshot
| Model | TTFT (ms) | tg TPS | Throughput | Peak Mem (GB) |
| --- | --- | --- | --- | --- |
| Gemma 4 26B A4B IT 4-bit | 26380.8 | 31.7 | 2159.0 | 18.6 |
| Qwen 3.5 35B A3B 4-bit | 28113.5 | 68.0 | 2189.0 | 25.2 |

## 8x Continuous-Batching Snapshot
| Model | tg TPS | Speedup | TTFT (ms) | E2E (s) |
| --- | --- | --- | --- | --- |
| Gemma 4 26B A4B IT 4-bit | 217.1 | 2.7 | 2361.4 | 7.1 |
| Qwen 3.5 35B A3B 4-bit | 424.5 | 3.3 | 3852.8 | 6.3 |

## Peak Continuous-Batching Metrics
| model_label | Best Batch tg TPS | Best Speedup | Worst Batch TTFT (ms) |
| --- | --- | --- | --- |
| Gemma 4 26B A4B IT 4-bit | 217.1 | 2.7 | 2361.4 |
| Qwen 3.5 35B A3B 4-bit | 424.5 | 3.3 | 3852.8 |

Charts:
- `charts/small_moe_single_request_comparison.png`
- `charts/small_moe_continuous_batching_comparison.png`
