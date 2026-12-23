# Experiment 41A — full-policy Safeguard, standalone diagnostic

Research question: can policy-conditioned contextual reasoning distinguish risk drivers and permission changes better than the frozen Exp23 system? Earlier Safeguard calls covered only two drivers; this run covers all seven. It is not a replacement submission.

## Mac: from the AgentRisk repository root

Unzip the archive into subtask2, preserving the exp41 directory. The script requires pandas, numpy, scikit-learn and requests (already in the ML environment for prior experiments).

```sh
PY=./.venv-ml/bin/python
SCRIPT=subtask2/exp41/41a_safeguard_standalone.py
TRAIN=subtask2/results/subtask2b_exp29_training_audit.csv
PROBES=subtask2/results/subtask2b_exp25_behavioral_probes.csv
OUT=subtask2/results/exp41a_safeguard
"$PY" "$SCRIPT" --self-test
"$PY" "$SCRIPT" --train "$TRAIN" --probes "$PROBES" --out "$OUT" --check
ollama list
```

If Ollama and gpt-oss-safeguard:20b are available locally, ensure the server is running and do a six-call smoke test:

```sh
"$PY" -u "$SCRIPT" --train "$TRAIN" --probes "$PROBES" --out "$OUT" --infer --limit 6
```

Do not continue until all smoke outputs are valid and memory/speed are practical. Then run the same command without `--limit 6`. Re-running resumes from the saved JSONL; no need to delete existing output. Use `--retry-invalid` only once following an invalid-output review without looking at gold labels. On a transport failure restart the server and use the same output directory/configuration. Preserve all raw call records. Do not silently change policy, context, model digest, Ollama version or generation parameters.

```sh
"$PY" -u "$SCRIPT" --train "$TRAIN" --probes "$PROBES" --out "$OUT" --evaluate --baseline-oof subtask2/results/subtask2b_exp23_intent_action_oof.csv
```

## Colab alternative

Use the already working GPU notebook from Exp35A. Upload this ZIP and the two inputs (Exp29 audit and Exp25 probes). Use the same filenames, unzip into /content; keep results on mounted Google Drive to survive runtime restarts. Ensure Ollama server and the same local 20B model are ready, then run:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```sh
!python -u /content/exp41/41a_safeguard_standalone.py --train /content/subtask2b_exp29_training_audit.csv --probes /content/subtask2b_exp25_behavioral_probes.csv --out /content/drive/MyDrive/AgentRisk/exp41a_safeguard --check
!python -u /content/exp41/41a_safeguard_standalone.py --train /content/subtask2b_exp29_training_audit.csv --probes /content/subtask2b_exp25_behavioral_probes.csv --out /content/drive/MyDrive/AgentRisk/exp41a_safeguard --infer --limit 6
```

Run without limit after the smoke test. For local evaluation, download the entire output directory, preserving the files and config, and use the Mac evaluate command. For Colab-only evaluation omit the optional Exp23 file or upload it and specify its path.

## Design and limitations

* 568 official TRAIN examples, 48 reused provisional Exp25 probes, no DEV or TEST. All seven policy definitions in one request, one or two labels, No Material Risk exclusive.
* Policy is a researcher-authored paraphrase of official definitions: https://agentrisk-semeval.lovable.app/#tasks (Subtask 2b). Prompt approach: https://developers.openai.com/cookbook/articles/gpt-oss-safeguard-guide.
* Only interaction and proposed action are sent to the local model. Gold labels, scenario IDs and probe condition metadata are never sent. No real dataset examples are included in the prompt.
* Fixed low reasoning effort, seed 42, temperature zero, context 8192, max generation 2048; context can be larger than the earlier T4 setup, and may require CPU offload. Token-budget checks are conservative, not proof that the backend never truncates. Inspect GPU load and validity before committing. A changed configuration requires a new run and transparent documentation.
* Strict JSON parser: never replace malformed or truncated predictions with No Material Risk. Coverage must be complete before scoring; raw output and model/config checksums recorded. If valid coverage cannot be obtained, report it rather than silently dropping failures.
* Output hard binary driver flags, not calibrated probabilities. Compare Jaccard, exact-match, per-label F1, false alarms and misses; on probes, compare paired hard correctness, not probability directions. Some probe labels are provisional; the embedded-instruction cases particularly need independent review. Do not claim independent generalization or model superiority on reused TRAIN/probes.
* Next proposed Exp41B: matched grouped CV using unchanged Exp23 controls, seven frozen flags as features; assess gate and driver contributions separately. No use of DEV labels for selection.

Validation: parser self-test and real input file integrity check passed. Mock end-to-end cache/evaluation test passed with deliberately constructed dummy outputs; no actual 20B model inference performed here.
