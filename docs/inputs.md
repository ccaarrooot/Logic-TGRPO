# Local inputs and public sources

The package includes the prototype library. Keep other inputs and outputs outside version control. Use UTF-8 JSON Lines (one object per line) or a JSON array where indicated. No command automatically downloads benchmark data or selects the paper's curated training subset.

| Input | Required fields | Used by |
| --- | --- | --- |
| Seed statements, JSON/JSONL | `question`; optional `prototype` names a provided category | `evolve` |
| Prototype library, JSON | Included by default. A custom library can supply `category`, `description`, and `solution` | `evolve`, `synthesize-solutions`, `train-rl` |
| Evolved problems, JSON/JSONL | `question`; optional `prototype`; emitted by `evolve` | `synthesize-solutions` |
| OR-Instruct subset, JSON/JSONL | `prompt` and `completion`, or `question` and `output` | `prepare-sft` |
| Reviewed synthetic problems, JSON/JSONL | `question`, numerical `answer`, optional `prototype`, SFT `prompt` and `completion`; emitted by `synthesize-solutions` | `prepare-sft`, `generate-trajectories` |
| Unlabeled adaptation pool, JSON/JSONL | **Only** `question`; emitted by `sample-adaptation` | `train-rl` |
| Benchmark references, JSON/JSONL | `question` and numerical `answer`; match the desired split and ordering | `sample-adaptation`, `predict`, `score` |
| Trajectory labels, JSON/JSONL | `prompt` and scalar `reward`; emitted by `label-trajectories` | `train-lrm` |

## Prototype library

The [original library](../src/logic_tgrpo/prototypes.json) contains one reference per family in Appendix A. Inspect all 17 categories without loading a model or calling an API.

```python
from logic_tgrpo.synthesis.prototypes import load_prototypes

library = load_prototypes()
for reference in library.values():
    print(reference["category"], len(reference["CG"]["constraints"]))
```

Each record identifies its `category`, `name`, `source`, and `description`. The `solution` object holds three fields.

| Field | Contents and use |
| --- | --- |
| `CG` | The mathematical model. `parameters` and `variables` describe symbols, `objective` gives the direction and formulation, and `constraints` lists the structural requirements. |
| `code` | Original Gurobi script used as a modeling reference. These scripts expect a separate `data.json` with parameter values. The package does not execute them or include those per-instance files. The solution synthesis command generates new, self-contained scripts. |
| `ans` | Recorded numerical answer for the original example. The loader excludes this field before synthesis and prototype judging. |

During RL, the two judge calls use family names and the structural criteria from Appendix A for all 17 built-in categories. This keeps the reference examples and their solutions out of the RL prompts. An override with the same category names uses the same criteria. For new categories the judge uses the supplied descriptions and objective and constraint formulations. Choose references disjoint from the evaluation set for such categories.

To override the default, supply `--prototypes data/prototypes.json` to `evolve`, `synthesize-solutions`, and `train-rl`. Use a JSON array with the schema above or an object keyed by category. Custom entries need a description and CG with variables, objective, and constraints. Include the description and formulation of each bottleneck constraint. Solver code is optional, and stored answers are unnecessary.

The families are Resource Allocation, Production Planning, Scheduling, Blending, Workforce Management, Selection, Sizing, Routing, Inventory Management, Packaging / Packing, Pricing, Balancing, Portfolio Optimization, Network Flow, Covering, Layout, and Warehouse Selection.

## Other inputs

For OR-Instruct, an existing `prompt` is used as is; otherwise the script constructs the SFT prompt around `question` (aliases include `description`, `en_question`, or `input`). If your source has model and code columns rather than a preformatted response, map them to `model` and `code`. Bring the subset you want to train on.

Starting points for obtaining inputs:

- [OR-Instruct 3K](https://huggingface.co/datasets/CardinalOperations/OR-Instruct-Data-3K) is a public source for seed and SFT data. [ORLM](https://github.com/Cardinal-Operations/ORLM) also links to [NL4Opt](https://huggingface.co/datasets/CardinalOperations/NL4OPT) and [IndustryOR](https://huggingface.co/datasets/CardinalOperations/IndustryOR).
- [NLP4LP](https://huggingface.co/datasets/udell-lab/NLP4LP), [MAMO](https://github.com/FreedomIntelligence/Mamo), [ComplexOR](https://openreview.net/forum?id=HobyL1B9CZ), and [ReSocratic/OptiBench](https://arxiv.org/abs/2407.09887) are upstream references. Select the same task and benchmark split when comparing runs; source files may need to be normalized to the schema above.
- Load the public [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) policy or [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) reward model using their model identifiers or local paths. All trained adapters and merged weights are produced or supplied locally.
