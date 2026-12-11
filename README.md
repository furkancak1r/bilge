# Bilge-9B on Apple Silicon

Running and speeding up [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base)
(TÜBİTAK BİLGEM, Turkish-first 9B base model, Qwen3 architecture) on a 32 GB
Apple Silicon Mac **without freezing other projects** — quantized inference,
RAM/swap-aware scheduling, and reproducible benchmarks.

Model weights are **not** in this repo (BF16 ≈ 18 GB, under the Bilge
Community License) and must fit the 32 GB unified memory alongside other work.

## RAM/swap preflight guard

`scripts/guard.py` checks `vm.swapusage` + `vm_stat` before bench/serve.
If swap used > 2048 MB or available RAM < 8192 MB, bf16/8bit requests are
downgraded to 4bit and the process is launched niced (default 10), with the
decision exported as `BILGE_EFFECTIVE_QUANT`.

```bash
python3 scripts/guard.py --quant bf16                  # report only
python3 scripts/guard.py --quant bf16 --run -- python3 bench.py
python3 scripts/guard.py --quant bf16 --strict         # exit 2, no downgrade
python3 scripts/guard.py --quant bf16 --bypass         # conscious short test only
python3 scripts/test_guard.py                          # unit tests
```

Status: guard implemented and verified live (swap ≈ 4.1 GB at test time →
bf16 downgraded to 4bit). Quantization/bench candidates follow.
