# Third-party notices

The [prototype library](src/logic_tgrpo/prototypes.json) retains each reference problem's original `source` annotation. The examples draw on ReSocratic, IndustryOR, and sources labeled NL4LP in the original records. See the [input guide](docs/inputs.md) for benchmark links and the [reproduction notes](docs/reproduction.md#prototype-and-evaluation-overlap) for overlap with evaluation statements.

- The Connection Graph components in `src/logic_tgrpo/synthesis/cg/` are adapted from [OptiMUS](https://github.com/teshnizi/OptiMUS). Copyright (c) 2023 Ali Teshnizi. The [MIT license and notice](licenses/OptiMUS-MIT.txt) are included for those components.
- The five problem-evolution operators are based on the approach in [MILP-Evolve](https://github.com/microsoft/OptiGuide/tree/main/milp-evolve). The test-time adaptation setup is based on [OR-R1](https://github.com/SCUTE-ZZ/OR-R1). Development repositories, baseline runners, and data distributions from those projects are not bundled.
- Models, Python packages, and Gurobi are installed independently under their own terms. This notice does not assign a license to the project-authored code.
