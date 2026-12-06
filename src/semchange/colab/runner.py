"""Run `semchange` commands on a Colab GPU VM by shelling out to the `colab` CLI.

Optional and thin (ADR 0019): nothing else in the package imports this module, and it never
reads or stores credentials: authentication lives in the `colab` tool's own user configuration.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

REMOTE_DIR = "/content"
REMOTE_RUNS = f"{REMOTE_DIR}/runs"
REMOTE_ARCHIVE = f"{REMOTE_DIR}/runs_out.zip"
EXIT_MARKER = "SEMCHANGE_REMOTE_EXIT="

Run = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]

TRANSFER_TIMEOUT = 180  # seconds per upload/download attempt
TRANSFER_RETRIES = 2
MAX_INLINE_BYTES = 8 * 1024 * 1024  # exec-based transfer fallback limit


def redact(text: str) -> str:
    """Remove URLs and anything token-like from tool output before it reaches logs or errors."""
    text = re.sub(r"https?://\S+", "<url>", text)
    return re.sub(r"(?i)(token|key|secret|password)=\S+", r"\1=<redacted>", text)


def _default_run(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    timeout = TRANSFER_TIMEOUT if len(cmd) > 1 and cmd[1] in ("upload", "download") else None
    try:
        return subprocess.run(
            list(cmd), capture_output=True, text=True, check=False, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(list(cmd), 124, "", f"timed out after {timeout}s")


def remote_job_script(args: Sequence[str]) -> str:
    """Python source executed on the VM: run ``semchange <args>``, stream output, zip runs."""
    return f"""\
import json, os, shutil, subprocess
os.environ["SEMCHANGE_RUNS_DIR"] = {REMOTE_RUNS!r}
os.makedirs({REMOTE_RUNS!r}, exist_ok=True)
args = json.loads({json.dumps(json.dumps(list(args)))})
proc = subprocess.Popen(["semchange", *args], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
for line in proc.stdout:
    print(line, end="", flush=True)
code = proc.wait()
shutil.make_archive({REMOTE_ARCHIVE[:-4]!r}, "zip", {REMOTE_RUNS!r})
print({EXIT_MARKER!r} + str(code), flush=True)
"""


@dataclass
class ColabRunner:
    """Provision a Colab VM, run `semchange` there, and fetch the run folders back."""

    gpu: str = "T4"
    keep: bool = False
    session: str | None = None
    run: Run = field(default=_default_run)
    log: Callable[[str], None] = field(default=lambda msg: print(msg, file=sys.stderr, flush=True))

    # -- helpers ---------------------------------------------------------------------------
    def _colab(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        result = self.run(["colab", *args])
        if check and result.returncode != 0:
            detail = redact(result.stderr.strip() or result.stdout.strip())
            raise RuntimeError(f"`colab {' '.join(args[:2])}` failed: {detail}")
        return result

    def build_wheel(self, project: Path, out_dir: Path) -> Path:
        """Build the project wheel locally with uv and return its path."""
        result = self.run(["uv", "build", "--wheel", "--out-dir", str(out_dir), str(project)])
        if result.returncode != 0:
            raise RuntimeError(f"uv build failed: {redact(result.stderr.strip())}")
        wheels = sorted(out_dir.glob("*.whl"))
        if not wheels:
            raise RuntimeError("uv build produced no wheel")
        return wheels[-1]

    def wait_ready(self, name: str, attempts: int = 12, delay: float = 5.0) -> None:
        """A freshly provisioned VM can refuse requests for a while; wait until a kernel answers."""
        for _ in range(attempts):
            probe = self._colab("exec", "-s", name, "-f", _probe_script(), check=False)
            if probe.returncode == 0 and "SEMCHANGE_READY" in probe.stdout:
                return
            time.sleep(delay)
        raise RuntimeError("Colab runtime did not become ready")

    def put(self, name: str, local: Path, remote: str) -> None:
        """Upload via the CLI (with retries); fall back to sending the bytes through exec."""
        for _ in range(TRANSFER_RETRIES):
            if self._colab("upload", "-s", name, str(local), remote, check=False).returncode == 0:
                return
        if local.stat().st_size > MAX_INLINE_BYTES:
            raise RuntimeError(
                f"upload of {local.name} failed and the file is too large for exec transfer"
            )
        self.log(f"upload of {local.name} failed; sending through exec")
        payload = base64.b64encode(local.read_bytes()).decode()
        code = (
            "import base64, pathlib\n"
            f"pathlib.Path({remote!r}).write_bytes(base64.b64decode({payload!r}))\n"
            "print('SEMCHANGE_WRITTEN')\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(code)
        try:
            result = self._colab("exec", "-s", name, "-f", handle.name)
        finally:
            Path(handle.name).unlink(missing_ok=True)
        if "SEMCHANGE_WRITTEN" not in result.stdout:
            raise RuntimeError(f"exec transfer of {local.name} did not complete")

    def get(self, name: str, remote: str, local: Path) -> None:
        """Download via the CLI (with retries); fall back to printing base64 through exec."""
        for _ in range(TRANSFER_RETRIES):
            if self._colab("download", "-s", name, remote, str(local), check=False).returncode == 0:
                return
        self.log("download failed; fetching through exec")
        code = (
            "import base64, pathlib\n"
            f"print('SEMCHANGE_B64=' + base64.b64encode(pathlib.Path({remote!r}).read_bytes()).decode())\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(code)
        try:
            result = self._colab("exec", "-s", name, "-f", handle.name)
        finally:
            Path(handle.name).unlink(missing_ok=True)
        for line in result.stdout.splitlines():
            if line.startswith("SEMCHANGE_B64="):
                local.write_bytes(base64.b64decode(line.split("=", 1)[1]))
                return
        raise RuntimeError("exec download did not return the archive")

    # -- main entry --------------------------------------------------------------------------
    def execute(
        self,
        args: Sequence[str],
        *,
        project: Path = Path("."),
        uploads: dict[Path, str] | None = None,
        runs_out: Path = Path("runs"),
    ) -> tuple[int, Path | None]:
        """Run ``semchange *args`` remotely. Returns (remote exit code, local run folder dir)."""
        name = self.session or f"semchange-{uuid.uuid4().hex[:8]}"
        created = self.session is None
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wheel = self.build_wheel(project, tmp_path)
            script = tmp_path / "job.py"
            script.write_text(remote_job_script(args), encoding="utf-8")
            try:
                if created:
                    self.log(f"provisioning {self.gpu} session {name}")
                    self._colab("new", "-s", name, "--gpu", self.gpu)
                self.wait_ready(name)
                remote_wheel = f"{REMOTE_DIR}/{wheel.name}"
                self.put(name, wheel, remote_wheel)
                for local, remote in (uploads or {}).items():
                    self.put(name, local, remote)
                self.log("installing wheel")
                self._colab("install", "-s", name, remote_wheel)
                self.log("running job")
                # no silence limit: fine-tuning can run for minutes between log lines
                result = self._colab("exec", "-s", name, "--timeout", "0", "-f", str(script))
                sys.stdout.write(result.stdout)
                code = _exit_code(result.stdout)
                local_zip = tmp_path / "runs_out.zip"
                self.get(name, REMOTE_ARCHIVE, local_zip)
                return code, _extract(local_zip, runs_out)
            finally:
                if created and not self.keep:
                    self.log(f"stopping session {name}")
                    self._colab("stop", "-s", name, check=False)


def _probe_script() -> str:
    path = Path(tempfile.gettempdir()) / "semchange_probe.py"
    path.write_text("print('SEMCHANGE_READY')\n", encoding="utf-8")
    return str(path)


def _exit_code(output: str) -> int:
    for line in reversed(output.splitlines()):
        if line.startswith(EXIT_MARKER):
            return int(line[len(EXIT_MARKER) :])
    return 1  # job never reported completion


def _extract(archive: Path, destination: Path) -> Path | None:
    if not archive.exists():
        return None
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():  # refuse paths that would escape the destination
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
        zf.extractall(destination)
    return destination


__all__ = ["ColabRunner", "redact", "remote_job_script"]
