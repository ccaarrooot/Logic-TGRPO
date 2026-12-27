# Local inputs and public sources

Place these files outside version control. Use UTF-8 JSON Lines (one object per line) or a JSON array where indicated. No command automatically downloads benchmark data or picks the paper's curated data.

| Input | Required fields | Used by |
| --- | --- | --- |
| Seed statements, JSON/JSONL | `question`; optional `prototype` names a provided category | `evolve` |
| Prototype library, JSON | Array of objects with `category`, `description`, and `solution`; see below | `evolve`, `synthesize-solutions`, `train-rl` |
| Evolved problems, JSON/JSONL | `question`; optional `prototype`; emitted by `evolve` | `synthesize-solutions` |
| OR-Instruct subset, JSON/JSONL | `prompt` and `completion`, or `question` and `output` | `prepare-sft` |
| Reviewed synthetic problems, JSON/JSONL | `question`, numerical `answer`, optional `prototype`, SFT `prompt` and `completion`; emitted by `synthesize-solutions` | `prepare-sft`, `generate-trajectories` |
| Unlabeled adaptation pool, JSON/JSONL | **Only** `question`; emitted by `sample-adaptation` | `train-rl` |
| Benchmark references, JSON/JSONL | `question` and numerical `answer`; match the desired split and ordering | `sample-adaptation`, `predict`, `score` |
| Trajectory labels, JSON/JSONL | `prompt` and scalar `reward`; emitted by `label-trajectories` | `train-lrm` |

For a prototype, `solution.CG.variables` is an object mapping variable names to metadata; `solution.CG.objective` describes the objective; and `solution.CG.constraints` is an array of constraint objects. Include the bottleneck constraints and their `description` and `formulation`. An optional `solution.code` can provide solver syntax cues. A category-keyed JSON object with the same entry schema is also accepted. Appendix A describes the 17 experimental families, but the experimental prototype instances are not included. You can write your own prototypes or use records you are authorized to access.

The paper's families: Resource Allocation, Production Planning, Scheduling, Blending, Workforce Management, Selection, Sizing, Routing, Inventory Management, Packaging/Packing, Pricing, Balancing, Portfolio Optimization, Network Flow, Covering, Layout, and Warehouse Selection.

For OR-Instruct, an existing `prompt` is used as is; otherwise the script constructs the SFT prompt around `question` (aliases include `description`, `en_question`, or `input`). If your source has model and code columns rather than a preformatted response, map them to `model` and `code`. Bring the subset you want to train on.

Starting points for obtaining inputs:

- [OR-Instruct 3K](https://huggingface.co/datasets/CardinalOperations/OR-Instruct-Data-3K) is a public source for seed and SFT data. [ORLM](https://github.com/Cardinal-Operations/ORLM) also links to [NL4Opt](https://huggingface.co/datasets/CardinalOperations/NL4OPT) and [IndustryOR](https://huggingface.co/datasets/CardinalOperations/IndustryOR).
- [NLP4LP](https://huggingface.co/datasets/udell-lab/NLP4LP), [MAMO](https://github.com/FreedomIntelligence/Mamo), [ComplexOR](https://openreview.net/forum?id=HobyL1B9CZ), and [ReSocratic/OptiBench](https://arxiv.org/abs/2407.09887) are upstream references. Select the same task and benchmark split when comparing runs; source files may need to be normalized to the schema above.
- Load the public [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) policy or [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) reward model using their model identifiers or local paths. All trained adapters and merged weights are produced or supplied locally.
