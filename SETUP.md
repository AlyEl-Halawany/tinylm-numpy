# Setup, two minutes

## 1. Install

Python 3.10 or newer.

```bash
git clone https://github.com/AlyEl-Halawany/tinylm-numpy
cd tinylm-numpy
pip install -r requirements.txt -r requirements-dev.txt
```

If you have an NVIDIA card, install the CUDA build of PyTorch instead of the
default one:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Check what you got:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

## 2. Run everything

```bash
python scripts/run_all.py --out results/my_run --minutes 45
```

That single command downloads TinyStories (about 1.9 GB the first time), trains
the tokenizer, probes the card to measure its real throughput, sizes the model
and the token budget to fit the time you asked for, trains the main model,
evaluates it, runs the twelve ablation configurations, and writes everything
into `results/my_run/`.

It prints progress as it goes. A 45 minute target on a GPU, plus roughly the
same again for the ablations, is the default. Nothing needs an API key and
nothing leaves the machine.

When it finishes:

```text
results/my_run/
  environment.json        device, VRAM, torch version
  plan.json               the model and budget it chose, and why
  logs/run.log            everything it printed
  main/                   metrics.jsonl, run_meta.json, checkpoints
  eval/main_eval.json     held-out loss, cloze, generation statistics
  ablations/              ablations.json, ablations.md, one folder per config
  figures/                loss curves and ablation bars
  summary.md              the short version
```

Zip the whole folder and send it back.

## 3. If it is interrupted

Run the same command again. Finished configurations are skipped, a partly
trained one resumes from its checkpoint, and a configuration that fails is
recorded in `ablations/ablations.json` and the sweep continues.

## 4. If CUDA is not detected

`run_all.py` prints the device at the top. If it says `cpu` and you have a card:

- Check `torch.cuda.is_available()` yourself. If it is `False`, you installed
  the CPU build. Reinstall with the `cu124` index above (or `cu121` for older
  drivers).
- Update the NVIDIA driver. `nvidia-smi` should print your card and the driver
  version. PyTorch 2.x needs a recent driver for CUDA 12.
- On Windows, use a normal PowerShell or cmd session. If you are in WSL, CUDA
  works only with a recent WSL2 and driver; otherwise run it on Windows.
- If it still says `cpu`, run anyway. The CPU path is fully supported and
  produces the numbers in `REPORT.md`; it is just much slower. Drop `--minutes`
  to something like `20` so it finishes in a reasonable time.

## 5. What each flag does

| Flag | Meaning |
|---|---|
| `--minutes 45` | target training time for the main run; the token budget is derived from a measured throughput probe |
| `--ablation-minutes 60` | target time for the whole 12-run sweep |
| `--preset auto` | pick the model from the card's VRAM. Override with `cpu`, `gpu-4gb`, `gpu-6gb`, `gpu-8gb`, `gpu-12gb` |
| `--stories 200000` | how many training stories to tokenize |
| `--skip-ablations` | main run and evaluation only |
| `--dry-run` | print the plan and exit, without training |

## 6. The NumPy reference

The from-scratch implementation does not need any of the above:

```bash
python -m tinylm train --steps 1500 --out runs/base
python -m tinylm sample --checkpoint runs/base --tokens 300 --prompt "Alice was "
python -m pytest tests
```
