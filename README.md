# Logic-TGRPO

Research code for **From Expert Knowledge to Optimization Modeling: Prototype-Based Data Synthesis and Logical Reinforcement Learning**, by Bo Hu, Qingcan Kang, Qian Liu, and Mingxuan Yuan. [NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/153007) · [Citation](CITATION.cff)

Logic-TGRPO trains language models to turn operations research problems into mathematical formulations and executable solver code. Seventeen prototypes guide problem and solution synthesis. The resulting examples support supervised fine-tuning (SFT) and training of a Logical Reward Model (LRM). At test time, the policy learns from unlabeled problem statements using group voting, logic, and prototype rewards.

![Figure 1. The full SFT and Logic-TGRPO pipeline, prototype-guided synthesis, and Logical Reward Model training on Synthetic Problems.](docs/assets/pipeline.png)

*Figure 1 from the paper. Panel (a) shows policy training, (b) shows how the prototypes guide synthesis, and (c) shows how reasoning on synthetic problems supplies the LRM training targets.* [View full size](docs/assets/pipeline.png)

## What is included

The package includes the [17 original OR prototypes](src/logic_tgrpo/prototypes.json) for the families in Appendix A. Each entry contains the problem statement, source, Connection Graph (CG) model, solver code, and recorded objective value. Synthesis uses the reference models and code. The RL judge uses the family names and [structural criteria](src/logic_tgrpo/synthesis/prototypes.py) from Appendix A. To use another library, pass `--prototypes PATH` to each of those commands.

The [input guide](docs/inputs.md#prototype-library) explains the reference code and how the loader keeps stored answers out of prompts. Some prototype statements also occur in benchmarks. See the [reproduction notes](docs/reproduction.md#prototype-and-evaluation-overlap) when interpreting results.

Supply your own seed statements, OR-Instruct subset, benchmark files, and model weights. The repository excludes the training and evaluation datasets, generated runs, and model checkpoints. The commands below reproduce the workflow. Exact scores depend on the inputs, training runs, and checkpoint selection.

## Install and check the command line

Use Python 3.10–3.12. For the full Qwen3-8B workflow, use Linux with a CUDA-capable NVIDIA GPU and driver compatible with the pinned PyTorch build. A laptop CPU is suitable for inspecting the CLI and running the lightweight checks below. The command examples use Bash from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
logic-tgrpo --help
python -c 'from logic_tgrpo.synthesis.prototypes import load_prototypes; print(len(load_prototypes()))'  # 17
python -m unittest discover -s tests -v
```

Install the training and judge dependencies when needed (for judge-based synthesis alone, install `.[api]`):

```bash
python -m pip install -e '.[api,train]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
export OPENAI_API_KEY
# Optional: set OPENAI_BASE_URL for an OpenAI-compatible endpoint.
```

Supply `OPENAI_API_KEY` in your shell or environment before using the synthesis or judge. The default model is `gpt-5-mini`; the relevant commands accept `--model` or `--judge-model` overrides. Those calls send problem text and relevant formulations to the configured provider.

Build the Gurobi solver image once. The default runner executes generated scripts in a separate, network-disabled container with no host mounts. The included image uses Gurobi's size-limited license, so larger models may require a separate licensed solver environment. If you have a local solver and have inspected the code, install `.[solver]` and add `--trusted-local-solver` to the execution command; it runs the generated Python with your user's filesystem access.

```bash
docker build --tag logic-tgrpo-solver --file Dockerfile.solver .
docker image inspect logic-tgrpo-solver --format '{{.Id}}'
```

## Run the pipeline

[Inputs and sources](docs/inputs.md) lists each file's fields and links to public starting points. In these commands, put your inputs in `data/`, intermediate files in `runs/`, and trained outputs in `checkpoints/`; all three directories are ignored by Git. Use a fresh output directory for a new run.

**1. Evolve seed problems and construct solutions.** Each solution includes a structured CG, runnable Gurobi code, and a numerical objective. The example requests 130 candidates to allow for filtering. For the paper's Combined setting, review the formulations and keep 100 synthetic examples in `data/curated-synthetic.jsonl`. Generate more candidates if needed.

```bash
logic-tgrpo evolve --seeds data/seeds.jsonl --count 130 --output runs/problems.jsonl
logic-tgrpo synthesize-solutions --input runs/problems.jsonl --output runs/synthetic.jsonl
```

**2. Train the SFT policy.** Supplying both sources trains the Combined variant. Use only `--or-instruct` or only `--synthetic` for the corresponding ablations.

```bash
logic-tgrpo prepare-sft --or-instruct data/or-instruct.jsonl \
  --synthetic data/curated-synthetic.jsonl --output runs/sft.jsonl
logic-tgrpo train-sft --input runs/sft.jsonl --output-dir checkpoints/sft
```

**3. Train the logical reward model.** Generate multiple reasoning trajectories with the SFT policy, execute and score them offline, then fit a scalar regressor with mean squared error. For validation, keep a separate set of problems and pass its labeled trajectories as `--eval-input`.

```bash
logic-tgrpo generate-trajectories --input data/curated-synthetic.jsonl \
  --sft-adapter checkpoints/sft --output runs/trajectories.jsonl
logic-tgrpo label-trajectories --input runs/trajectories.jsonl \
  --output runs/reward-targets.jsonl
logic-tgrpo train-lrm --input runs/reward-targets.jsonl --output-dir checkpoints/lrm
```

**4. Adapt on unlabeled test statements.** The sampler retains only `question`. In the paper's transductive setup, the adaptation pool contains 100 statements sampled proportionally from the seven benchmarks. Keep the reference files separate from the training input. The [reward rules](docs/reproduction.md#how-the-rl-reward-is-computed) explain how the format and execution checks control scoring and how the group handles missing answers and tied votes.

```bash
logic-tgrpo sample-adaptation \
  --benchmark NL4Opt=data/benchmarks/nl4opt.jsonl \
  --benchmark MAMO-EasyLP=data/benchmarks/mamo-easy.jsonl \
  --benchmark MAMO-ComplexLP=data/benchmarks/mamo-complex.jsonl \
  --benchmark NLP4LP=data/benchmarks/nlp4lp.jsonl \
  --benchmark ComplexOR=data/benchmarks/complexor.jsonl \
  --benchmark IndustryOR=data/benchmarks/industryor.jsonl \
  --benchmark ReSocratic=data/benchmarks/resocratic.jsonl \
  --count 100 --output runs/unlabeled.jsonl
logic-tgrpo train-rl --input runs/unlabeled.jsonl --sft-adapter checkpoints/sft \
  --lrm-adapter checkpoints/lrm --output-dir checkpoints/logic-tgrpo
```

**5. Score greedy pass@1.** Repeat the commands below for each benchmark, changing the input and output names. Prediction reads only the problem statement. The two zero tolerances request the paper's exact numerical comparison against a separate reference. Pass each scored file to `summarize` using repeated `--result NAME=PATH` arguments to compute the unweighted mean across benchmarks.

```bash
logic-tgrpo predict --input data/benchmarks/industryor.jsonl \
  --sft-adapter checkpoints/sft --rl-adapter checkpoints/logic-tgrpo \
  --mode thinking --output runs/industryor-predictions.jsonl
logic-tgrpo score --predictions runs/industryor-predictions.jsonl \
  --reference data/benchmarks/industryor.jsonl --abs-tol 0 --rel-tol 0 \
  --output runs/industryor-score.jsonl
```

For frozen SFT, pass the SFT adapter and use `--mode sft`; for frozen SFT with reasoning, use `--mode thinking` without an RL adapter. Omitting both adapters in thinking mode evaluates the native base. `merge-policy` can export a local merged policy when needed.

## Code layout

| Path | Purpose |
| --- | --- |
| [`src/logic_tgrpo/prototypes.json`](src/logic_tgrpo/prototypes.json) | The 17 reference problems, CG models, solver scripts, and recorded answers |
| `src/logic_tgrpo/synthesis/` | Prototype loading and judging, problem evolution, and the adapted OptiMUS CG modules |
| `src/logic_tgrpo/training.py` | Policy LoRA SFT and logical reward regression |
| `src/logic_tgrpo/grpo.py`, `rewards.py` | Group rollouts, gated reward, and the raw-reward policy update |
| `src/logic_tgrpo/solver.py`, `evaluation.py` | Solver execution, pass@1 scoring, and macro aggregation |
| `tests/`, `tools/check_release.py` | Lightweight workflow tests and a check of what Git would publish |

See [third-party notices](THIRD_PARTY_NOTICES.md) for provenance. Before pushing changes, run `python tools/check_release.py --staged` after staging; for an already committed tree, run `python tools/check_release.py`.
