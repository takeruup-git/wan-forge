import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import torch
from .common import parser, save


def _version(mod_name: str) -> str:
    try:
        mod = __import__(mod_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def main():
    a = parser().parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        a.out = a.out / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
        a.out.mkdir()
    print(f"Writing benchmark artifacts to {a.out}", flush=True)

    root = Path(__file__).resolve().parents[2]
    prov = (root / "LOCAL_GIT_PROVENANCE.txt").read_text().strip() if (root / "LOCAL_GIT_PROVENANCE.txt").exists() else ""
    save(
        a,
        "run",
        dict(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            arguments={k: str(v) for k, v in vars(a).items()},
            torch=torch.__version__,
            cuda=torch.version.cuda,
            triton=_version("triton"),
            diffusers=_version("diffusers"),
            transformers=_version("transformers"),
            device=torch.cuda.get_device_name(),
            capability=list(torch.cuda.get_device_capability()),
            vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            git_provenance=prov,
        ),
    )
    failures = []
    for name in ("test_triton_gpu", "verify_parity", "bench_step", "bench_e2e", "bench_queue"):
        if name == "test_triton_gpu":
            cmd = ["pytest", "-v", "tests/test_triton_gpu.py"]
        else:
            cmd = ["wan_forge.bench." + name]
            for key, value in vars(a).items():
                cmd.extend(["--" + key, str(value)])
        print(f"\n[stage] Starting {name}: {' '.join(cmd)}", flush=True)
        with (a.out / (name + ".log")).open("w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", *cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=root,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            rc = proc.wait()
        print(f"[stage] Finished {name} with rc={rc}", flush=True)
        if rc:
            failures.append(name)
    if failures:
        raise SystemExit("Unsuccessful stages: " + ", ".join(failures))


if __name__ == "__main__":
    main()
