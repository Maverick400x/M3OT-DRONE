"""
00_install_packages.py - install everything for the M3OT reproduction into THE PYTHON THAT RUNS THIS FILE.

Run with the environment you will use for training, e.g.:
    C:\\ra3env\\Scripts\\python.exe 00_install_packages.py
Options:
    --cpu        install the CPU build of PyTorch (PC without NVIDIA GPU)
    --skip-torch keep the currently installed PyTorch
"""
import importlib
import shutil
import subprocess
import sys
import site
from pathlib import Path

PY = sys.executable
HERE = Path(__file__).resolve().parent
TORCH = ["torch==2.5.1", "torchvision==0.20.1"]
TORCH_URL_GPU = "https://download.pytorch.org/whl/cu121"
TORCH_URL_CPU = "https://download.pytorch.org/whl/cpu"
PACKAGES = ["ultralytics", "boxmot", "opencv-python", "pandas", "scipy", "matplotlib",
            "pillow", "pyarrow", "pycocotools"]
TRACKEVAL_URLS = [
    "https://github.com/JonathonLuiten/TrackEval/archive/refs/heads/master.zip",
    "git+https://github.com/JonathonLuiten/TrackEval.git",
]


def pip(*args):
    cmd = [PY, "-m", "pip", "install", *args]
    print("\n>>", " ".join(cmd), flush=True)
    return subprocess.call(cmd) == 0


def has(module):
    importlib.invalidate_caches()
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


def site_packages():
    for p in site.getsitepackages():
        if p.endswith("site-packages"):
            return Path(p)
    return Path(site.getsitepackages()[-1])


def install_trackeval():
    if has("trackeval"):
        print("trackeval already installed")
        return True
    # 1) from GitHub
    for url in TRACKEVAL_URLS:
        if pip(url) and has("trackeval"):
            return True
    # 2) from a downloaded zip placed next to this script (TrackEval-master.zip)
    for z in list(HERE.glob("TrackEval*.zip")) + list((Path.home() / "Downloads").glob("TrackEval*.zip")):
        if pip(str(z)) and has("trackeval"):
            return True
    # 3) copy from another Python's site-packages (e.g. earlier user install)
    candidates = list(Path.home().glob("AppData/Roaming/Python/Python3*/site-packages/trackeval"))
    candidates += list(Path("C:/").glob("Python3*/Lib/site-packages/trackeval"))
    candidates += list(Path("C:/Program Files").glob("Python3*/Lib/site-packages/trackeval"))
    for src in candidates:
        dst = site_packages() / "trackeval"
        print(f"\ncopying {src} -> {dst}")
        shutil.copytree(src, dst, dirs_exist_ok=True)
        if has("trackeval"):
            return True
    print("\n[!] TrackEval could not be installed (GitHub unreachable and no local copy found).\n"
          "    Download https://github.com/JonathonLuiten/TrackEval/archive/refs/heads/master.zip\n"
          f"    in a browser, save it as TrackEval-master.zip in {HERE}, and run this script again.")
    return False


def main():
    cpu = "--cpu" in sys.argv
    print("Installing into:", PY, "| Python", sys.version.split()[0])
    if sys.version_info[:2] not in [(3, 9), (3, 10), (3, 11), (3, 12)]:
        print("[!] Use Python 3.10 or 3.11 - PyTorch/BoxMOT may not support", sys.version.split()[0])

    pip("--upgrade", "pip")
    if "--skip-torch" not in sys.argv:
        pip("--no-cache-dir", *TORCH, "--index-url", TORCH_URL_CPU if cpu else TORCH_URL_GPU)
    pip(*PACKAGES)
    install_trackeval()

    # ---------------- check
    print("\n================ CHECK ================")
    ok = True
    for mod in ["torch", "torchvision", "ultralytics", "boxmot", "cv2", "pandas", "scipy",
                "matplotlib", "trackeval"]:
        try:
            m = importlib.import_module(mod)
            print(f"  OK   {mod:12s} {getattr(m, '__version__', '')}")
        except Exception as e:
            ok = False
            print(f"  FAIL {mod:12s} {type(e).__name__}: {str(e)[:120]}")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\n  GPU: {torch.cuda.get_device_name(0)}  "
                  f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")
        else:
            print("\n  GPU: NOT available" + ("" if cpu else "  <- check driver / PyTorch CUDA build"))
    except Exception as e:
        print("  torch check failed:", e)
    print("\nAll packages OK" if ok else "\nSome packages failed - see FAIL lines above")
    print("Use this Python for all scripts:", PY)


if __name__ == "__main__":
    main()
