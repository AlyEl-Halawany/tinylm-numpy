# Run summary

- Hardware: one CPU core (1 vCPU), 1 GB of RAM, no GPU
- Profile: cpu, autocast off
- Measured throughput at the probe: 5,876.6 tokens/s
- Main run: 8,003,584 tokens, 1,954 steps, 22.7 minutes
- Held-out loss 3.0666, perplexity 21.47, cloze 0.828

## Ablations

| Axis | Variant | Params | Val loss | Bits/char | Cloze top-1 | Tokens |
|---|---|---|---|---|---|---|
| depth_width | l2_d136 | 761,056 | 4.3915 | 1.7068 | 0.690 | 501,760 |
| depth_width | l2_d136 | 761,056 | 4.3829 | 1.7035 | 0.690 | 501,760 |
| depth_width | l4_d96 | 668,736 | 4.5765 | 1.7787 | 0.660 | 501,760 |
| depth_width | l4_d96 | 668,736 | 4.5597 | 1.7722 | 0.665 | 501,760 |
| depth_width | l6_d80 | 651,520 | 4.7103 | 1.8308 | 0.630 | 501,760 |
| depth_width | l6_d80 | 651,520 | 4.7080 | 1.8299 | 0.640 | 501,760 |
| schedule | cosine | 668,736 | 4.5765 | 1.7787 | 0.660 | 501,760 |
| schedule | linear | 668,736 | 4.5790 | 1.7797 | 0.670 | 501,760 |
| schedule | constant | 668,736 | 4.4858 | 1.7435 | 0.665 | 501,760 |
| vocab | v1024 | 570,432 | 4.3604 | 2.0048 | 0.655 | 501,760 |
| vocab | v2048 | 668,736 | 4.5765 | 1.7787 | 0.660 | 501,760 |
| vocab | v4096 | 865,344 | 4.5750 | 1.6255 | 0.675 | 501,760 |
