"""Report which JustFeeling dependency layers are available."""
from __future__ import annotations

import importlib
import importlib.metadata as metadata


def check(label: str, modules: list[str]) -> bool:
    failures: list[str] = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    print(f"[{label}] {'OK' if not failures else 'MISSING'}")
    for failure in failures:
        print(f"  {failure}")
    return not failures


def version(name: str) -> None:
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"{name}: not installed")


def main() -> None:
    print("JustFeeling runtime dependency check")
    for name in ("torch", "numpy", "scipy", "ruckig", "warp-lang", "isaacsim", "isaaclab", "isaaclab-physx"):
        version(name)
    check("perception inference", ["torch"])
    check("perception training", ["torch", "numpy"])
    check("weighing core", ["torch", "numpy"])
    check("Isaac weighing", ["torch", "numpy", "scipy", "ruckig", "warp", "isaaclab", "isaaclab_physx", "pxr"])


if __name__ == "__main__":
    main()
