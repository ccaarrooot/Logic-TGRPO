import contextlib
import io
import json
import math
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import Mock, patch

from logic_tgrpo.cli import main
from logic_tgrpo.data import load_unlabeled, read_records, write_records
from logic_tgrpo.prompts import format_score
from logic_tgrpo.rewards import (
    GroupReward,
    canonical_category,
    composite_reward,
    label_trajectory,
    logic_target,
    voting_answer,
)
from logic_tgrpo.solver import Solver, SolveResult
from logic_tgrpo.synthesis.cg.constraint import get_constraints
from logic_tgrpo.synthesis.prototypes import PrototypeJudge, load_prototypes
from logic_tgrpo.synthesis.solutions import assemble_code

FORMATTED = """Mathematical Model:
Decision Variables: x
Objective Function: x
Constraints: x <= bound
Python Code Solution Using gurobipy:
```python
{body}
```"""


class PipelineTests(unittest.TestCase):
    def test_bundled_prototypes_retain_answers_only_in_the_archive(self):
        raw = json.loads(files("logic_tgrpo").joinpath("prototypes.json").read_text(encoding="utf-8"))
        library = load_prototypes()
        self.assertEqual(len(raw), 17)
        self.assertEqual(len(library), 17)
        for row in raw:
            with self.subTest(category=row["category"]):
                solution = row["solution"]
                self.assertTrue(math.isfinite(solution["ans"]))
                self.assertTrue(row["source"] and row["description"])
                self.assertTrue(solution["CG"]["constraints"] and solution["CG"]["variables"])
                compile(solution["code"], "<prototype>", "exec")
                reference = library[canonical_category(row["category"])]
                self.assertEqual(set(reference), {"category", "description", "CG", "code"})
                self.assertEqual(reference["CG"], solution["CG"])
                self.assertEqual(reference["code"], solution["code"].strip())

    def test_prototype_judge_skips_recorded_answers_and_accepts_an_override(self):
        library = load_prototypes()
        judge = PrototypeJudge(library, "offline", for_reward=True)
        self.assertEqual(len(judge.catalog), 17)
        for entry in judge.catalog:
            self.assertEqual(set(entry), {"category", "structure"})
            self.assertTrue(entry["structure"])
        with patch("logic_tgrpo.synthesis.prototypes.ask_json") as ask:
            ask.side_effect = [{"category": "Packing"}, {"score": 0.6}]
            self.assertEqual(judge("q", "generated model"), 0.6)
            for call in ask.call_args_list:
                for field in ("ans", "code", "CG", "description", "objective", "constraints"):
                    self.assertNotIn(f'"{field}":', call.args[2])
                for reference in library.values():
                    self.assertNotIn(reference["description"], call.args[2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.json"
            write_records(path, [library["packaging"]])
            self.assertEqual(load_prototypes(path), {"packaging": library["packaging"]})

    def test_anchored_synthesis_defaults_to_the_bundled_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed, problems, out = root / "seed.jsonl", root / "problems.jsonl", root / "out.jsonl"
            write_records(seed, [{"question": "Seed", "prototype": "Scheduling"}])
            with (
                contextlib.redirect_stdout(io.StringIO()),
                patch("logic_tgrpo.api.get_client"),
                patch("logic_tgrpo.synthesis.evolution.ask_json", return_value={"question": "New"}) as ask,
                patch("logic_tgrpo.synthesis.prototypes.ask_json", return_value={"category": "Scheduling"}),
                patch("logic_tgrpo.cli.solver", return_value=lambda _: SolveResult(True, 1, 0)),
                patch("logic_tgrpo.synthesis.solutions.build_solution", return_value=({}, "pass", "ok")) as build,
            ):
                main(["evolve", "--seeds", str(seed), "--count", "1", "--output", str(problems)])
                main(["synthesize-solutions", "--input", str(problems), "--output", str(out)])
            self.assertNotIn('"ans":', ask.call_args.args[2])
            self.assertEqual(build.call_args.args[1], load_prototypes()["scheduling"])
            self.assertEqual(read_records(out)[0]["prototype"], "Scheduling")

    def test_adaptation_projects_away_all_gold_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "first.jsonl", root / "second.json"
            out = root / "adaptation.jsonl"
            write_records(
                first, [{"question": f"a{i}", "answer": i, "code": "reference"} for i in range(6)]
            )
            write_records(second, [{"question": f"b{i}", "label": i} for i in range(4)])
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    [
                        "sample-adaptation",
                        "--benchmark",
                        f"a={first}",
                        "--benchmark",
                        f"b={second}",
                        "--count",
                        "5",
                        "--output",
                        str(out),
                    ]
                )
            selected = load_unlabeled(out)
            self.assertEqual(sum(item["question"].startswith("a") for item in selected), 3)
            self.assertEqual(sum(item["question"].startswith("b") for item in selected), 2)
            self.assertTrue(all(set(item) == {"question"} for item in selected))
            with self.assertRaisesRegex(ValueError, "question field only"):
                load_unlabeled(first)

    def test_sft_preparation_keeps_only_training_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "source.json", root / "sft.jsonl"
            write_records(
                source,
                [
                    {"en_question": "Sample one", "output": "Sample response"},
                    {"prompt": "Prefilled prompt", "completion": "Prefilled response", "answer": 7},
                ],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                main(["prepare-sft", "--or-instruct", str(source), "--output", str(out)])
            rows = {row["completion"]: row["prompt"] for row in read_records(out)}
            self.assertIn("### Input:\nSample one", rows["Sample response"])
            self.assertEqual(rows["Prefilled response"], "Prefilled prompt")

    def test_offline_reward_matches_appendix_and_retains_prototype(self):
        trace = "[PROTOTYPE: Toy] [VARIABLES] [CONSTRAINTS] [OBJECTIVE]"
        respondent = {
            "question": "Toy question",
            "answer": 3,
            "prototype": "Toy",
            "completion": trace + "</think>" + FORMATTED.format(body="pass"),
        }
        line = label_trajectory(respondent, lambda _: SolveResult(True, 3, 2), lambda *_: 0.5)
        self.assertTrue(line["exec_correct"])
        self.assertIn("[PROTOTYPE: Toy]", line["prompt"])
        self.assertAlmostEqual(line["reward"], 1.5 + 2 / math.e)
        self.assertAlmostEqual(logic_target(False, 0.5, 0, "[OBJECTIVE] [VARIABLES]"), -0.2)

    def test_group_rewards_apply_voting_only_after_the_gate(self):
        values = {"one": 1, "near": 1.000001, "other": 2}

        def execute(code):
            return SolveResult(code in values, values.get(code), 0)

        def logic(prompts):
            self.assertEqual(len(prompts), 3)
            return [0.6] * len(prompts)

        group = GroupReward(execute, logic, lambda _question, _response: 0.4)
        outputs = [FORMATTED.format(body=body) for body in ("one", "near", "other", "invalid")]
        outputs += ["no model"]
        computed = group("Toy question", outputs)
        for reward, expected in zip(computed, [2.5, 2.5, 1.8, 0.0, -0.5]):
            self.assertAlmostEqual(reward, expected)
        self.assertEqual(composite_reward(0.6, True, 1.5), -0.5)

    def test_no_answer_or_no_consensus_gives_no_vote(self):
        for values in (
            [None] * 4,
            [1, None, None, None],
            [1, 2, 3, 4],
            [1, 1, 2, 2],
            [math.nan, math.inf, -math.inf, None],
        ):
            with self.subTest(values=values):
                self.assertIsNone(voting_answer(values))
                results = [SolveResult(True, value, 0) for value in values]
                group = GroupReward(Mock(side_effect=results))
                self.assertEqual(group("q", [FORMATTED.format(body="pass")] * 4), [0.0] * 4)

    def test_missing_answer_is_distinct_from_a_valid_disagreement(self):
        values = [0, 0, 9, None]
        group = GroupReward(Mock(side_effect=[SolveResult(True, v, 0) for v in values]))
        outputs = [FORMATTED.format(body="pass")] * 4
        self.assertEqual(group("q", outputs), [1.5, 1.5, 0.8, 0.0])

    def test_no_vote_keeps_independent_rewards_for_executable_code(self):
        group = GroupReward(
            lambda _: SolveResult(True, None, 0),
            lambda prompts: [0.5] * len(prompts),
            lambda _q, _final: 0.25,
        )
        outputs = [FORMATTED.format(body="pass")] * 4
        self.assertEqual(group("q", outputs), [0.75] * 4)

    def test_paper_gate_precedence_and_strict_thresholds(self):
        four = format_score("Mathematical Model Decision Variables Objective Function Constraints")
        self.assertEqual(four, 4 / 6)
        self.assertEqual(composite_reward(four, True, 1.5, 0.25, 1), 2.75)
        self.assertEqual(composite_reward(four, False, 1.5, 0.25, 1), -0.5)
        self.assertEqual(composite_reward(0.7, False, 1.5, 0.25, 1), 0.0)
        self.assertEqual(composite_reward(0.6, True, 1.5, 0.25, 1), -0.5)

    def test_gate_excludes_failed_code_and_avoids_judge_calls(self):
        logic, prototype = Mock(), Mock()
        group = GroupReward(lambda _: SolveResult(False, 2, 0), logic, prototype)
        self.assertEqual(group("q", [FORMATTED.format(body="pass"), "invalid"]), [0.0, -0.5])
        logic.assert_not_called()
        prototype.assert_not_called()

    def test_bad_constraint_response_retries_but_service_errors_propagate(self):
        def build(text, prototype, model):
            get_constraints(text, {}, model)
            return {}, "pass", "completion"

        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "in.jsonl", Path(tmp) / "out.jsonl"
            write_records(source, [{"question": "Toy problem"}])
            args = [
                "synthesize-solutions", "--input", str(source), "--output", str(output),
                "--attempts", "2", "--no-solution-anchor",
            ]
            with (
                patch("logic_tgrpo.api.get_client"),
                patch("logic_tgrpo.cli.solver", return_value=lambda _: SolveResult(True, 1, 0)),
                patch("logic_tgrpo.synthesis.solutions.build_solution", side_effect=build),
                patch("logic_tgrpo.synthesis.cg.constraint.get_response") as respond,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()) as errors,
            ):
                respond.side_effect = ["malformed list", '["A constraint"]']
                main(args)
                self.assertEqual(respond.call_count, 2)
                self.assertEqual(read_records(output)[0]["answer"], 1)
                respond.reset_mock()
                respond.side_effect = ConnectionError("service unavailable")
                with self.assertRaises(SystemExit):
                    main(args)
                self.assertIn("service unavailable", errors.getvalue())
                respond.assert_called_once()

    def test_cg_assembly_is_self_contained(self):
        script = assemble_code(
            {"N": {"value": 2}},
            {"X": {"type": "integer", "shape": ["N"]}},
            [{"code": "model.addConstr(quicksum(X.values()) <= N)"}],
            {"code": "model.setObjective(quicksum(X.values()), GRB.MAXIMIZE)"},
        )
        compile(script, "<generated>", "exec")
        self.assertLess(script.index("model.addVars"), script.index("model.addConstr"))
        self.assertLess(script.index("model.addVars"), script.index("model.setObjective"))
        self.assertNotIn("data.json", script)

    def test_mocked_synthesis_to_sft_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds, problems = root / "seed.jsonl", root / "problems.jsonl"
            synthetic, training = root / "synthetic.jsonl", root / "sft.jsonl"
            write_records(seeds, [{"question": "Seed text"}])
            with contextlib.redirect_stdout(io.StringIO()):
                with (
                    patch("logic_tgrpo.api.get_client"),
                    patch(
                        "logic_tgrpo.synthesis.evolution.ask_json",
                        return_value={"question": "New problem"},
                    ),
                ):
                    main(
                        [
                            "evolve",
                            "--seeds",
                            str(seeds),
                            "--no-problem-anchor",
                            "--count",
                            "1",
                            "--output",
                            str(problems),
                        ]
                    )
                with (
                    patch("logic_tgrpo.api.get_client"),
                    patch(
                        "logic_tgrpo.cli.solver",
                        return_value=(lambda code: SolveResult(code == "pass", 3, 1)),
                    ),
                    patch(
                        "logic_tgrpo.synthesis.solutions.build_solution",
                        return_value=({}, "pass", "completion"),
                    ),
                ):
                    main(
                        [
                            "synthesize-solutions",
                            "--input",
                            str(problems),
                            "--no-solution-anchor",
                            "--output",
                            str(synthetic),
                        ]
                    )
                main(["prepare-sft", "--synthetic", str(synthetic), "--output", str(training)])
            self.assertIn("New problem", read_records(training)[0]["prompt"])
            self.assertEqual(read_records(synthetic)[0]["answer"], 3)

    def test_local_runner_separates_execution_and_objective(self):
        solver = Solver(local=True)
        self.assertEqual(solver('print("OBJECTIVE_VALUE: 2")').value, 2)
        self.assertIsNone(solver('print("OBJECTIVE_VALUE: nan")').value)
        self.assertFalse(solver("not valid =").executability)


if __name__ == "__main__":
    unittest.main()
