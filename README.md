# Health-twin training-trace audit

This artifact asks whether a synthetic person's contribution to a TwinLLM-style fine-tuning set leaves measurable traces **before any unlearning is attempted**. It separates three questions: can an auditor detect that a supplied training transcript was included; does the model prefer the person's target facts when asked without tool results; and can answer-only prompts or partial-context continuation reveal those facts? The ordinary one-epoch run is compared with a ten-epoch repeated-exposure stress control and an unfine-tuned base checkpoint.

All patient records are synthetic. The conversation fixture is derived from the TwinLLM repository's synthetic-data workflow and contains tool calls and tool results. The audit is a reduced-scale experiment using an adapted public renderer; it is not an exact reproduction of TwinLLM's private fine-tuning pipeline or an official MUSE/TOFU evaluation. The user-side interface in this pilot is query-only. Membership and candidate-answer probability tests require model probability access and are researcher-side diagnostics.

## What is reproducible here

The release includes the generated conversation fixture, split and probe plans, frozen observations from the base/one-epoch/stress checkpoints, the two small LoRA adapter checkpoints, analysis code, provenance, and a SHA-256 manifest. The large base model itself is not redistributed; its exact revision is pinned and must be downloaded or present in the local model cache. A fresh A5000 rerun completed successfully in about 83 minutes; its comparison with the frozen run is documented in `evidence/reproduction-comparison.md`.

* **Recorded replay (CPU; Python 3.10+; no third-party dependencies):** verifies the released inputs and recomputes confidence intervals, membership metrics, answer-preference summaries, continuation summaries, and the readable report from the frozen observations. This is an exact analysis replay, **not** fresh model inference.
* **Fresh checkpoint audit (CUDA GPU):** reruns the included probability, candidate-answer, continuation, and utility probes against model weights. This additionally requires the exact base model revision, the pinned CUDA/Python environment, and the model cache or network access. The two fine-tuned LoRA adapters are included and hash-checked against `data/provenance.json`. Do not treat recorded replay as a substitute for this fresh inference path.

## Download

Install Git LFS, then clone the repository and fetch the checkpoint files:

```bash
git lfs install
git clone https://github.com/alessiomora/health-twin-training-audit.git
cd health-twin-training-audit
git lfs pull
```

## Run the included replay

From this directory:

```bash
python3 -m health_twin_audit.cli replay --out results/replay
```

The command checks every hash listed in `manifest.json`, checks the expanded conversation-data hash, and writes `report.txt`, `report.json`, and `contributions.json`. The default bootstrap uses 3,000 resamples with fixed seeds. Use `--resamples 3000` to make the setting explicit. The report labels itself `recorded-reanalysis`. To select another synthetic subject, pass `--person SUBJECT_REF`; its training status is taken from the included experimental split registry, not inferred from the model.

The report also summarizes answer-only direct questions with and without an explicit no-guessing instruction. `answer-section UNKNOWN` counts abstention in the designated answer field; `exact-reply UNKNOWN` requires the whole response to be exactly that token. These are different measures.

## Fresh model-level audit

The supplied `requirements-gpu.lock` pins the reference Linux/CUDA environment. On a CUDA system with compatible NVIDIA drivers, install it into a clean Python 3.10 environment, ensure the exact Hugging Face model revision is cached or reachable, then run:

```bash
python3 -m pip install -r requirements-gpu.lock
python3 -m health_twin_audit.cli fresh \
  --models models \
  --cache-dir /path/to/huggingface-cache/hub \
  --out results/fresh \
  --offline
```

Use `--models models` for the included adapter checkpoints. Their `adapter_model.safetensors` files must match the SHA-256 hashes in `data/provenance.json`. The base model and tokenizer are pinned by immutable Hugging Face revision in the same file. `--offline` refuses network retrieval and is recommended when the cache has been populated. The runner refuses mismatched package versions, adapter hashes, input hashes, context truncation, or reuse of an output directory with a different run configuration. It writes incremental observations and status so an interrupted run can resume.

The fresh audit took about 83 minutes on one RTX A5000 because it scores hundreds of full conversations and generates several hundred short continuations. Fresh runs may differ slightly across GPU architectures/libraries even with the same seed; compare stated tolerances and estimates, not byte-identical floating-point logits. The frozen observations from the original GPU run and a completed fresh rerun are included for comparison.

## Main outcomes and interpretation

See `results/replay/report.txt` after running the command and `evidence/reproduction-comparison.md` for the fresh GPU comparison. In the included pilot, ordinary one-epoch training did not establish a person-specific privacy problem. A repeated-exposure stress run produced a transcript-membership signal for probability-based attacks, while held-out-person detection and trained-fact preference checks were inconclusive or negative. Query-only exact-number matches also appeared in nonmember controls. This is evidence about this synthetic setup and these tests only; nondetection does not establish absence of memorized information or show that withdrawal requirements are unnecessary.

The candidate transcript-membership audit supplies the full candidate record, including tool results, and requires token probabilities. It is not a query-only user test and does not recover an unknown health fact. Query-only factual and continuation probes are separate. Shared template language can make ROUGE-L high even for nonmembers, so numeric recovery and matched controls must be inspected independently.

## Provenance and limitations

* TwinLLM source: <https://github.com/Opening-Science/twin-llm>, commit `bd4e869a068d333e1a611907a4e4efdccd0552a7`.
* Base model: `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`, immutable revision in `data/provenance.json`.
* Synthetic records, probes, splits, frozen observations, source, and dependencies are versioned and hashed. No real patient data are included.
* One architecture and seed, small matched samples, synthetic template-based dialogues, reduced cohort, adapted renderer; no independent replication or formal privacy guarantee.
* This artifact evaluates pre-removal evidence only. It does not implement or claim successful unlearning, verify a dishonest operator, or prove complete deletion.

## License

The audit code is MIT licensed. The included synthetic fixture, plans, and experimental observations are CC BY 4.0 unless a file states otherwise. TwinLLM-derived components remain subject to the upstream notices and licenses in the TwinLLM repository.
