# Model Complexity & Latency

Input 224×224, FP32, device **NVIDIA GeForce RTX 3050 Laptop GPU**. Latency = 10 warm-up iterations, then the mean over 50 iterations (batch=1) / 12 iterations (batch=32), CUDA-synced. Random weights (they do not affect params/FLOPs/latency).

| Model | Params (M) | FLOPs (G) | GMACs | Latency b1 (ms/img) | Latency b32 (ms/img) | Throughput b32 (img/s) |
| ----- | :--------: | :-------: | :---: | :-----------------: | :------------------: | :--------------------: |
| ConvNeXtV2-Tiny (Ours, no MHA) | 27.9 | 8.91 | 4.45 | 13.80 | 5.17 | 193 |
| CoAtNet-0 (baseline) | 26.7 | 8.81 | 4.41 | 15.89 | 4.30 | 233 |

> FLOPs via `torch.utils.flop_counter.FlopCounterMode` (1 multiply-add = 2 FLOPs). GMACs = FLOPs/2. Latency is hardware-specific; use it only for relative comparisons between models on the same device, not as an absolute figure.