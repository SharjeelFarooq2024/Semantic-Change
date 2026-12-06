"""Tests for colab runner."""

import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from semchange.colab import runner as r


class Fake:
    """Records every command; emulates `colab`/`uv` just enough for the happy path."""

    def __init__(self, exit_code=0, fail_on=None):
        """Record calls and prepare a small run archive."""
        self.calls, self.exit_code, self.fail_on = [], exit_code, fail_on
        buf = __import__("io").BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("20260101-demo/metrics.json", "{}")
        self.archive = buf.getvalue()

    def __call__(self, cmd):
        """Pretend to be the `colab`/`uv` CLIs and log the command."""
        self.calls.append(list(cmd))
        out = ""
        if cmd[0] == "uv":
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            (out_dir / "semeval_semchange-0.1.0-py3-none-any.whl").write_bytes(b"w")
        if cmd[:2] == ["colab", "exec"]:
            body = Path(cmd[-1]).read_text()
            if "SEMCHANGE_READY" in body:
                out = "SEMCHANGE_READY\n"
            elif "SEMCHANGE_WRITTEN" in body:
                out = "SEMCHANGE_WRITTEN\n"
            elif "SEMCHANGE_B64" in body:
                out = (
                    "SEMCHANGE_B64=" + __import__("base64").b64encode(self.archive).decode() + "\n"
                )
            else:
                out = f"hello\n{r.EXIT_MARKER}{self.exit_code}\n"
        if cmd[:2] == ["colab", "download"] and self.fail_on != "download":
            Path(cmd[-1]).write_bytes(self.archive)
        rc = 1 if self.fail_on and cmd[:2] == ["colab", self.fail_on] else 0
        return subprocess.CompletedProcess(cmd, rc, out, "boom" if rc else "")


def test_job_script_embeds_args_as_data_not_shell():
    """Job script embeds args as data not shell."""
    script = r.remote_job_script(["run", "x; rm -rf /"])
    compile(script, "job.py", "exec")
    assert "shell=True" not in script and "rm -rf /" in script  # present only inside a JSON string
    ns: dict = {}
    line = next(ln for ln in script.splitlines() if ln.startswith("args = "))
    exec(line, {"json": json}, ns)
    assert ns["args"] == ["run", "x; rm -rf /"]


def test_execute_orders_commands_and_stops_session(tmp_path):
    """Execute orders commands and stops session."""
    fake = Fake()
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: x\n")
    code, folder = r.ColabRunner(gpu="L4", run=fake, log=lambda m: None).execute(
        ["run", "/content/config.yaml"],
        uploads={cfg: "/content/config.yaml"},
        runs_out=tmp_path / "out",
    )
    verbs = [c[1] for c in fake.calls if c[0] == "colab"]
    assert verbs == ["new", "exec", "upload", "upload", "install", "exec", "download", "stop"]
    assert (
        fake.calls[1][:2] == ["colab", "new"] and "--gpu" in fake.calls[1] and "L4" in fake.calls[1]
    )
    assert code == 0 and (folder / "20260101-demo/metrics.json").exists()


def test_session_is_stopped_even_when_a_step_fails(tmp_path):
    """Session is stopped even when a step fails."""
    fake = Fake(fail_on="install")
    with pytest.raises(RuntimeError, match="failed"):
        r.ColabRunner(run=fake, log=lambda m: None).execute(["version"], runs_out=tmp_path)
    assert [c[1] for c in fake.calls if c[0] == "colab"][-1] == "stop"


def test_keep_and_reused_session_are_not_stopped(tmp_path):
    """Keep and reused session are not stopped."""
    for runner in (
        r.ColabRunner(run=(f := Fake()), keep=True, log=lambda m: None),
        r.ColabRunner(run=(g := Fake()), session="mine", log=lambda m: None),
    ):
        runner.execute(["version"], runs_out=tmp_path)
    assert "stop" not in [c[1] for c in f.calls if c[0] == "colab"]
    assert "new" not in [c[1] for c in g.calls if c[0] == "colab"]
    assert "stop" not in [c[1] for c in g.calls if c[0] == "colab"]


def test_upload_falls_back_to_exec_and_download_too(tmp_path):
    """Upload falls back to exec and download too."""
    fake = Fake(fail_on="upload")
    logs = []
    runner = r.ColabRunner(run=fake, log=logs.append)
    code, folder = runner.execute(["version"], runs_out=tmp_path / "a")
    assert code == 0 and any("sending through exec" in m for m in logs)
    fake2 = Fake(fail_on="download")
    code, folder = r.ColabRunner(run=fake2, log=lambda m: None).execute(
        ["version"], runs_out=tmp_path / "b"
    )
    assert (folder / "20260101-demo/metrics.json").exists()


def test_redact_removes_urls_and_tokens():
    """Redact removes urls and tokens."""
    text = (
        "408 for url: https://x.colab.dev/api/c?token=abc&k=1 and key=SECRET and password=hunter2"
    )
    cleaned = r.redact(text)
    assert "https://" not in cleaned and "SECRET" not in cleaned and "hunter2" not in cleaned


def test_error_messages_never_contain_urls_or_tokens(tmp_path):
    """Error messages never contain urls or tokens."""

    class Leaky(Fake):
        def __call__(self, cmd):
            res = super().__call__(cmd)
            if cmd[:2] == ["colab", "install"]:
                return subprocess.CompletedProcess(
                    cmd, 1, "", "Failed https://h/x?colab-runtime-proxy-token=eyJ.abc"
                )
            return res

    with pytest.raises(RuntimeError) as err:
        r.ColabRunner(run=Leaky(), log=lambda m: None).execute(["version"], runs_out=tmp_path)
    assert "eyJ" not in str(err.value) and "https://" not in str(err.value)


def test_nonzero_remote_exit_is_reported(tmp_path):
    """Nonzero remote exit is reported."""
    code, _ = r.ColabRunner(run=Fake(exit_code=3), log=lambda m: None).execute(
        ["run", "x"], runs_out=tmp_path
    )
    assert code == 3


def test_archive_with_escaping_path_is_rejected(tmp_path):
    """Archive with escaping path is rejected."""
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(RuntimeError, match="Unsafe"):
        r._extract(bad, tmp_path / "dest")
