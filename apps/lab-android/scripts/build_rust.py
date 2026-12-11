"""Build the Rust Core static library for Android; Windows uses an installed WSL Rust toolchain.

No C cross-linker is needed for a Rust staticlib. CMake/NDK performs the final link.
Install the matching rustup target once: rustup target add aarch64-linux-android.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def build(manifest: Path, target_dir: Path):
    manifest = manifest.resolve(strict=True)
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        def linux_path(path):
            return subprocess.check_output(
                ["wsl.exe", "--exec", "wslpath", "-a", "-u", str(path)], text=True, encoding="utf-8"
            ).strip()
        command = ["wsl.exe", "--exec", "bash", "-lc",
                   'exec "$HOME/.cargo/bin/cargo" "$@"', "koffient-rust",
                   "build", "--locked", "--manifest-path", linux_path(manifest),
                   "-p", "koffient-core", "--release", "--target", "aarch64-linux-android",
                   "--target-dir", linux_path(target_dir)]
    else:
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
        command = [cargo, "build", "--locked", "--manifest-path", str(manifest),
                   "-p", "koffient-core", "--release", "--target", "aarch64-linux-android",
                   "--target-dir", str(target_dir)]
    subprocess.run(command, check=True)
    artifact = target_dir / "aarch64-linux-android/release/libkoffient_core.a"
    if not artifact.is_file():
        raise RuntimeError(f"Rust build did not produce {artifact}")
    print(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.manifest, args.target_dir)
