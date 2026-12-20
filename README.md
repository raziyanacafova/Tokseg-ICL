# Evaluating Tokenization Sensitivity in Few-Shot Exemplars for In-Context Learning

Code, data and results for the paper of the same name by Raziya Najafova and Narmin Aliyeva (MSc Artificial Intelligence and Data Science, UFAZ). The paper is in [`paper/main.pdf`](paper/main.pdf).

The study asks whether LLMs learn a task worse in context when the **demonstrations** are tokenized non-canonically. The query and labels stay canonical, and the prompt text stays byte-for-byte identical. We re-segment a fraction α of the demonstration tokens into smaller vocabulary tokens and compare against a length-matched filler control and a query-perturbation control. This is done on Llama-3.1-8B, Qwen2.5-7B and Gemma-2-9B over SST-2, AG-News, antonym and country-capital.

**Main findings**
- Re-segmenting the demonstrations does not change accuracy. In 42 of 48 model–task–α settings, accuracy is equivalent to the canonical prompt within ±2 percentage points.
- It does slightly lower the probability of the correct label (by about 6% at α = 1.0), and more than a length-matched filler does.
- Re-segmenting the **query** hurts more (up to 4.0 points), although it adds fewer tokens.
- Task vectors from re-segmented demonstrations stay closer to the canonical ones than vectors from a different set of demonstrations, and work equally well when injected.

## Repository structure

```
tokseg/                 the Python package (PyTorch + Hugging Face transformers)
  adapters.py           byte-level view of BPE and SentencePiece tokenizers
  perturb.py            string-preserving re-segmentation engine
  conditions.py         builds the prompt conditions C0, C1, C2, C3, CL
  tasks.py              datasets, demonstration sampling, prompt templates
  modeling.py           model loading (bf16 or 4-bit), batched scoring, hidden states, activation patching
  behavioral.py         behavioral experiment (RQ1, RQ2)
  task_vectors.py       task-vector experiment (RQ3)
  analysis.py           statistics, tables and figures
tests/                  unit tests (pytest), e.g. every perturbed prompt decodes to the identical text
notebooks/              the five Colab notebooks used to run the study (clean, without outputs)
Dockerfile, docker/     CPU image that runs the tests and reproduces all results from runs/
scripts/                pre-study, command-line run of everything, smoke test, merge of split result files
runs/                   raw outputs: one JSON line per scored prompt
results/                tables (CSV), report.md and figures produced by notebook 05
paper/                  LaTeX source, bibliography, figures and PDF of the paper; scripts to rebuild its figures/tables
data/                   small local copies of the datasets, used only by the offline smoke test
```

## Experimental setup (as in the paper)

| Setting | Value |
|---|---|
| Models | meta-llama/Llama-3.1-8B, Qwen/Qwen2.5-7B, google/gemma-2-9b (base) |
| Hardware | one Google Colab T4 GPU; 4-bit NF4 weights, float16 compute |
| Tasks | SST-2, AG-News, antonym, country-capital |
| Demonstrations | k = 8 (task vectors: k = 5), 3 demonstration sets (seeds) |
| Queries | 300 per task (country-capital: all 60 available) |
| Split rates α | 0.10, 0.25, 0.50, 1.0 |
| Statistics | paired cluster bootstrap (5,000), McNemar, TOST with ±2 pp margin, GEE dose-response, Holm correction |

## How to reproduce

**1. Check the tables and figures of the paper (no GPU, about 5 minutes).** This needs the raw files in `runs/`.
```bash
pip install -r requirements.txt
python -m tokseg.analysis --behavioral runs/behavioral_*.jsonl --task_vectors runs/taskvec_*.jsonl --out results/main
python -m tokseg.analysis --behavioral runs/ablation_nospace_*.jsonl --out results/ablation_nospace
python paper/scripts/make_tables.py
python paper/scripts/make_figures.py
```

**2. Run the tests (no GPU).**
```bash
python -m pytest -q tests                 # engine and patching tests
python scripts/smoke_test.py              # whole pipeline on a tiny random model (a few minutes)
```

**Or do steps 1 and 2 with Docker** (no Python setup needed; CPU only; the first build takes about 10–20 minutes):
```bash
docker build -t tokseg-icl .
docker run --rm tokseg-icl                                   # tests + full reproduction
docker run --rm -v "$PWD/output:/app/output" tokseg-icl      # same, and save the recomputed tables and figures to ./output
```
The container runs the unit tests and the smoke test, recomputes every statistic from `runs/`, checks that the numbers match the published files in `results/`, and rebuilds the paper's tables and figures. Single steps: `docker run --rm tokseg-icl test`, `... reproduce`, `... bash` (opens a shell inside the container). The GPU experiments (step 3) are not part of the image: they need an NVIDIA GPU and gated model downloads, and were run on Google Colab.

**3. Re-run the experiments (GPU).** Open the notebooks in `notebooks/` in Google Colab and run them in order:

| Notebook | What it does |
|---|---|
| 01_setup_and_prestudy | unit tests, look at the perturbation, tokenizer pre-study |
| 02_baseline | canonical prompts only, k = 0 / 4 / 8 |
| 03_behavioral_grid | all conditions at all α, plus the space-split ablation |
| 04_task_vectors | task-vector extraction, cosine similarity, injection |
| 05_analysis | statistics, tables and figures |

Each notebook expects the zipped repository at `MyDrive/tokseg/tokseg-icl.zip` and a Hugging Face token in the Colab secret `HF_TOKEN` (Llama-3.1 and Gemma-2 are gated). Runs are resumable. On a T4, one model takes about 5 hours for notebook 03 (including the ablation) and roughly 0.5–1.5 hours for notebook 04. Without Colab, `scripts/run_all.sh` runs the same steps from the command line.

## Notes on the runs

- The Gemma-2-9B behavioral grid was run from two Colab accounts sharing one Drive folder, and its results were saved in two files with the same name. They were merged with `scripts/merge_runs.py`; there were no duplicate rows (48,960 rows before and after).
- Country-capital has only about 200 pairs, so its test pool has 60 queries, and only 10 queries remain for the task-vector injection test after 50 development queries. The paper therefore reports injection accuracy for the antonym task only.

## AI use

An AI assistant (Claude, Anthropic) was used to implement this pipeline and its tests, to write the execution notebooks and to help draft the paper. The authors ran all experiments, checked all outputs and verified the reported numbers.

## License

MIT. See [LICENSE](LICENSE). The datasets and models are subject to their own licences.
