"""Check one KGLab wheel as a new user would, in a clean environment.

    python tools/check_wheel.py path/to/kglab-0.1.0-py3-none-any.whl

The check creates a temporary virtual environment, installs that exact file with its base
dependencies, and runs the ``ReleaseWorkflow`` cases of ``tests/test_release_workflow.py``
from an unrelated directory. Only the installation may use the network. The exit code is 0
only if the installed package is the given wheel and every case passed. A skipped case
means an incomplete wheel, so it also fails.

The cases and the supplied experiment config are copied out of the checkout first. The
checkout itself is never installed or put on the import path. The interpreter that runs this
file is the one that is tested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from email.parser import BytesParser
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
CASES = Path("tests/test_release_workflow.py")
EXPERIMENT = Path("experiments/kg/001_baseline")

RESOURCES = (
    "kglab/py.typed",
    "kglab/resources/default_ontology.yaml",
    "kglab/data/fixtures/tiny.json",
    "kglab/data/fixtures/tiny_labels.json",
)
#: Scenarios of the release plan that this check does not cover.
NOT_COVERED = (
    "live Wikipedia download (network, optional extra)",
    "live Neo4j upload (server, optional extra)",
    "trained models and the other optional extras",
    "Python versions other than the one running this check",
)

# Runs in the new environment, so it can use only the standard library and the wheel.
LOCATE = """
import importlib.metadata, json, sys
import kglab
found = importlib.metadata.distribution("kglab")
json.dump({
    "location": kglab.__file__,
    "root": str(found.locate_file("")),
    "version": kglab.__version__,
    "metadata_version": found.version,
    "direct_url": json.loads(found.read_text("direct_url.json") or "{}"),
}, sys.stdout)
"""
RUN_CASES = """
import importlib.util, json, sys, time, traceback, unittest

def refuse(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"):
        raise OSError("the network is disabled during the release check")
sys.addaudithook(refuse)

rows = []

class Result(unittest.TestResult):
    def startTest(self, test):
        super().startTest(test)
        self.began, self.outcome = time.perf_counter(), ("PASS", "", "")

    def problem(self, test, err):
        kind, error, trace = err
        text = "".join(traceback.format_exception(kind, error, trace))
        frames = [f for f in traceback.extract_tb(trace) if f.filename == cases.__file__]
        reason = str(error).strip().splitlines() or [f"not true: {frames[-1].line}" if frames else ""]
        self.outcome = "FAIL", f"{kind.__name__}: {reason[0]}", text

    def addError(self, test, err):
        super().addError(test, err)
        self.problem(test, err)

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.problem(test, err)

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcome = "SKIP", reason, ""

    def stopTest(self, test):
        super().stopTest(test)
        status, observation, detail = self.outcome
        rows.append({
            "name": test.id().rpartition(".")[2],
            "expectation": test.shortDescription() or test.id(),
            "status": status,
            "observation": observation or f"as expected ({time.perf_counter() - self.began:.1f} s)",
            "detail": detail,
        })

source, output = sys.argv[1:]
spec = importlib.util.spec_from_file_location("release_cases", source)
cases = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cases
spec.loader.exec_module(cases)
suite = unittest.defaultTestLoader.loadTestsFromTestCase(cases.ReleaseWorkflow)
expected = suite.countTestCases()
suite.run(Result())
if not expected:
    raise RuntimeError("No workflow checks discovered")
if len(rows) != expected:
    raise RuntimeError(f"Expected {expected} workflow checks, recorded {len(rows)}")
with open(output, "w", encoding="utf-8") as handle:
    json.dump(rows, handle)
"""


class CheckError(Exception):
    """The check cannot continue, for a reason that the user can act on."""


class Row(NamedTuple):
    expectation: str
    observation: str
    status: str
    detail: str = ""


def read_version(wheel: Path) -> str:
    """Return the version of a KGLab wheel, refusing any other file."""
    if not wheel.is_file():
        raise CheckError(f"No such wheel: {wheel}")
    if wheel.suffix != ".whl" or not zipfile.is_zipfile(wheel):
        raise CheckError(f"{wheel} is not a wheel")
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise CheckError(f"{wheel} is not a wheel: it has {len(names)} METADATA files")
        metadata = BytesParser().parsebytes(archive.read(names[0]))
    if metadata["Name"] != "kglab":
        raise CheckError(f"{wheel} contains {metadata['Name']!r}, expected kglab")
    return str(metadata["Version"])


def check_contents(wheel: Path) -> list[Row]:
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
    top = {n.split("/")[0] for n in names if ".dist-info/" not in n}
    excluded = ("kglab/models/", "kglab/pipelines/llm/")
    unexpected = [n for n in names if n.startswith(excluded)]
    missing = [n for n in RESOURCES if n not in names]
    return [
        Row(
            "The wheel holds only the kglab package",
            f"excluded file: {unexpected[0]}"
            if unexpected
            else f"top level: {', '.join(sorted(top))}",
            "PASS" if top == {"kglab"} and not unexpected else "FAIL",
        ),
        Row(
            "The packaged ontology and tiny dataset are included",
            f"missing: {', '.join(missing)}" if missing else "all present",
            "FAIL" if missing else "PASS",
        ),
    ]


def run(*args: str | Path, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(arg) for arg in args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )


def required(*args: str | Path, cwd: Path, env: dict[str, str]) -> str:
    done = run(*args, cwd=cwd, env=env)
    if done.returncode:
        raise CheckError(
            f"Exit code {done.returncode} from {' '.join(map(str, args[:6]))} ...\n"
            f"{done.stdout[-2000:]}{done.stderr[-4000:]}"
        )
    return done.stdout


def verify_installed(wheel: Path, digest: str, version: str, venv: Path, info: dict) -> Path:
    """Prove that the imported package is the given file, and return its location."""
    location = Path(info["location"]).resolve()
    if not location.is_relative_to(venv.resolve()):
        raise CheckError(f"kglab was imported from {location}, outside the new environment")
    if {info["version"], info["metadata_version"]} != {version}:
        raise CheckError(
            f"The wheel is version {version}, but kglab.__version__ is {info['version']} and "
            f"the installed metadata says {info['metadata_version']}"
        )
    recorded = info["direct_url"].get("archive_info", {}).get("hashes", {}).get("sha256")
    if recorded != digest:
        raise CheckError(f"kglab was installed from another file: {info['direct_url']}")
    root = Path(info["root"])
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("kglab/") and not name.endswith("/"):
                installed = root / name
                if not installed.is_file() or installed.read_bytes() != archive.read(name):
                    raise CheckError(f"{name} differs between the wheel and {root}")
    return location


def report(rows: list[Row]) -> int:
    """Print the table and the details of every failure. Return the exit code."""
    width = max([len("Expectation"), *(len(row.expectation) for row in rows)])
    print(f"\nStatus  {'Expectation'.ljust(width)}  Observation")
    for row in rows:
        print(f"{row.status:6}  {row.expectation.ljust(width)}  {row.observation}")
    for row in rows:
        if row.detail:
            print(f"\n{row.expectation}\n{row.detail.rstrip()}")
    print("\nNot covered by this check:")
    for scenario in NOT_COVERED:
        print(f"  {scenario}")
    passed = sum(row.status == "PASS" for row in rows)
    complete = bool(rows) and passed == len(rows)
    print(f"\n{'PASS' if complete else 'FAIL'}: {passed} of {len(rows)} checks passed")
    return 0 if complete else 1


def check(wheel: Path, scratch: Path) -> int:
    version = read_version(wheel)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print(f"Wheel: {wheel}\nVersion: {version}\nSHA-256: {digest}")
    print(f"Python: {platform.python_version()} on {platform.platform()}")
    rows = check_contents(wheel)

    unrelated, home, copies = (scratch / name for name in ("unrelated", "home", "copies"))
    for folder in (unrelated, home, (copies / CASES).parent):
        folder.mkdir(parents=True)
    shutil.copyfile(ROOT / CASES, copies / CASES)
    if (ROOT / EXPERIMENT).is_dir():
        ignored = shutil.ignore_patterns("results", "outputs")
        shutil.copytree(ROOT / EXPERIMENT, copies / EXPERIMENT, ignore=ignored)

    # Installation may use the network and the proxy settings of the machine.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_"))}
    env.pop("VIRTUAL_ENV", None)
    venv = scratch / "venv"
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / "python"
    began = time.perf_counter()
    required(sys.executable, "-I", "-m", "venv", venv, cwd=unrelated, env=env)
    pip = (python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check")
    required(*pip, "install", "--quiet", "--no-input", wheel, cwd=unrelated, env=env)
    required(*pip, "check", cwd=unrelated, env=env)
    print(f"Installed with base dependencies in {time.perf_counter() - began:.1f} s")

    # From here on, no network, user settings or credentials.
    keep = ("PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL")
    env = {k: os.environ[k] for k in keep if k in os.environ} | {"HOME": str(home)}
    began = time.perf_counter()
    info = json.loads(required(python, "-I", "-c", LOCATE, cwd=unrelated, env=env))
    location = verify_installed(wheel, digest, version, venv, info)
    print(f"Imported from: {location}")
    rows.append(Row("The imported package is exactly this wheel", str(location), "PASS"))

    help_text = run(scripts / "kg-gen", "--help", cwd=unrelated, env=env)
    shown = help_text.returncode == 0 and "--experiment" in help_text.stdout
    rows.append(
        Row(
            "The installed kg-gen command starts from its own script",
            f"exit code {help_text.returncode}",
            "PASS" if shown else "FAIL",
            "" if shown else help_text.stdout + help_text.stderr,
        )
    )

    results = scratch / "results.json"
    cases = run(
        python, "-I", "-X", "utf8", "-c", RUN_CASES, copies / CASES, results, cwd=unrelated, env=env
    )
    if cases.returncode or not results.is_file():
        raise CheckError(f"The cases did not finish:\n{cases.stdout}{cases.stderr}")
    for row in json.loads(results.read_text(encoding="utf-8")):
        rows.append(Row(row["expectation"], row["observation"], row["status"], row["detail"]))
    left = [path.name for path in unrelated.iterdir()]
    rows.append(
        Row(
            "Nothing is written to the caller's directory",
            f"found: {', '.join(left)}" if left else "empty",
            "FAIL" if left else "PASS",
        )
    )
    print(f"Wall time after installation: {time.perf_counter() - began:.1f} s")
    return report(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a built KGLab wheel in a clean environment")
    parser.add_argument("wheel", type=Path, help="the .whl file to install")
    wheel = parser.parse_args(argv).wheel.absolute()
    try:
        with tempfile.TemporaryDirectory(prefix="kglab-wheel-") as scratch:
            return check(wheel, Path(scratch).resolve())
    except (CheckError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
