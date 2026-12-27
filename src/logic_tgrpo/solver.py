"""Execute generated optimization code and extract its reported objective."""

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .data import number

ANSWER = re.compile(
    r"^\s*(?:OBJECTIVE_VALUE|Optimal Objective Value|ANSWER)\s*:\s*(\S+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class SolveResult:
    executability: bool
    value: float | None
    seconds: float
    error: str = ""


def with_objective_report(code):
    """Support scripts that assign a gurobipy Model at module level."""
    tree = ast.parse(code)
    names = []
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call):
            continue
        func = statement.value.func
        if (isinstance(func, ast.Name) and func.id == "Model") or (
            isinstance(func, ast.Attribute) and func.attr == "Model"
        ):
            names.extend(target.id for target in statement.targets if isinstance(target, ast.Name))
    if not names:
        return code
    return code + (
        "\n\nfrom gurobipy import GRB as _release_grb\n"
        + "".join(
            f'if {name}.Status == _release_grb.OPTIMAL:\n    print("OBJECTIVE_VALUE:", {name}.ObjVal)\n'
            for name in names
        )
    )


class Solver:
    def __init__(self, *, image="logic-tgrpo-solver", local=False, timeout=30):
        if timeout <= 0:
            raise ValueError("Solver timeout must be positive.")
        if not local and not shutil.which("docker"):
            raise RuntimeError("Docker is required for solver execution. See README for setup.")
        if not local:
            try:
                inspection = subprocess.run(
                    ["docker", "image", "inspect", image],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Docker did not respond while checking the solver image.") from exc
            if inspection.returncode:
                raise RuntimeError(
                    f"Docker image {image!r} is unavailable. Start Docker and build the solver image."
                )
        self.image = image
        self.local = local
        self.timeout = timeout

    def __call__(self, code):
        if not code.strip():
            return SolveResult(False, None, 0, "No Python code.")
        try:
            source = with_objective_report(code)
        except SyntaxError as exc:
            return SolveResult(False, None, 0, f"SyntaxError: {exc.msg}")
        tag = "logic-tgrpo-" + uuid.uuid4().hex
        python = ["-I", "-B", "-"]
        if self.local:
            command = [sys.executable, *python]
            # Do not inherit API keys or service credentials into generated Python.
            env = {
                key: value
                for key, value in os.environ.items()
                if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH", "GRB_LICENSE_FILE"}
            }
            env.update(
                TMPDIR=tempfile.gettempdir(), TEMP=tempfile.gettempdir(), TMP=tempfile.gettempdir()
            )
        else:
            command = [
                "docker",
                "run",
                "--rm",
                "--name",
                tag,
                "--pull=never",
                "--network=none",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--pids-limit",
                "64",
                "--cpus",
                "1",
                "--memory",
                "2g",
                "--user",
                "65534:65534",
                "-i",
                self.image,
                "python",
                *python,
            ]
            env = None
        start = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="logic-solve-") as working:
                proc = subprocess.run(
                    command,
                    input=source,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=Path(working),
                    env=env,
                    timeout=self.timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            if not self.local:
                try:
                    subprocess.run(
                        ["docker", "rm", "-f", tag], capture_output=True, timeout=10, check=False
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
            return SolveResult(False, None, time.perf_counter() - start, "Solver timed out.")
        elapsed = time.perf_counter() - start
        if proc.returncode:
            if not self.local and proc.returncode in {125, 126, 127}:
                raise RuntimeError(f"Docker could not start the solver: {proc.stderr.strip()[-500:]}")
            return SolveResult(False, None, elapsed, (proc.stderr or proc.stdout)[-2000:].strip())
        matches = ANSWER.findall(proc.stdout)
        value = number(matches[-1]) if matches else None
        return SolveResult(True, value, elapsed, "" if value is not None else "No finite objective.")
