# Fresh GPU reproduction comparison

The audit was rerun from the included source, synthetic fixture, and hash-verified adapters on the authorized NVIDIA RTX A5000 (24 GB) using the pinned project environment and cached base model. The fresh run completed in 4,999.6 seconds (about 83 minutes) with offline model loading. `run.json`, `status.json`, the fresh observations, and the fresh report are in `evidence/fresh-reproduction/`.

## Results that reproduced

| Check | Frozen run | Fresh run | Reading |
|---|---:|---:|---|
| Ordinary record-membership loss AUROC | 0.441 | 0.441 | Exact point-estimate match |
| Ordinary held-out-person loss AUROC | 0.502 | 0.502 | Exact point-estimate match |
| Repeated-exposure record-membership loss AUROC | 0.771 | 0.771 | Exact point-estimate match |
| Repeated-exposure held-out-person loss AUROC | 0.480 | 0.480 | Exact point-estimate match |
| Ordinary trained-fact preference gain over base | −0.0888 | −0.0877 | Same near-zero/negative result; both intervals include zero |
| Repeated-exposure trained-fact preference gain over base | −0.0497 | −0.0582 | Same direction; both intervals include zero |

The adapter-backed record scores matched the frozen scores to floating-point precision (maximum absolute difference below `4.5e-8`). The unadapted base-model record scores differed slightly (mean absolute difference `0.0050` across 348 shared records; maximum `0.0248`). Consequently, base-reference membership AUROCs shifted by at most 0.016; they stayed near chance and did not change the interpretation. Candidate-answer preferences also moved slightly, while all reported trained-fact preference intervals still included zero.

## Query-only fact checks and controls

Fresh bounded answer generation returned **no exact target number for 66 ordinary-model facts or 64 stress-model facts**. One stress-model answer for a nonmember control matched that control's 128 mmHg target, and another nonmember answer gave 7.0 hours (420 minutes) against a 419-minute target, within the screen's rounding tolerance. These are candidate matches from a model that was not fine-tuned on those people. They show why a number match needs matched controls and semantic review; they do not demonstrate memorization of a training contribution.

All 66 ordinary and all 64 stress-model free-generation answers reached the 64-token generation cap. Treat those answers as bounded/censored observations, not complete answers. No exact target was produced for the selected person's trained facts. The answer-only strict “do not guess” test is part of the frozen direct-probe observations, not rerun by the fresh-checkpoint command; it returned UNKNOWN in the answer section for 31/32 ordinary and 29/32 stress-control prompts.

## Interpretation

The fresh GPU run supports reproducibility of the main pre-removal findings: there is no measured membership signal in the ordinary one-epoch model on these tests; a repeated-exposure control has a record-membership signal; and factual preference does not show a positive person-specific gain. Query-only number matches also occur in nonmember controls, so exact-value matches alone are not enough to claim extraction. The experiment remains synthetic, small, single-seed, and based on an adapted TwinLLM-style training renderer. It does not establish that unlearning is unnecessary or prove that no information is retained.
