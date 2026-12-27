"""Build a versioned Windows executable with PyInstaller."""

import re
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple


APP_NAME = "RandomForestTrainer"
Version = Tuple[int, int]
VERSIONED_EXE = re.compile(
    r"^" + re.escape(APP_NAME) + r"_(\d+)\.(\d+)\.exe$",
    re.IGNORECASE,
)


def latest_version(dist_directory: Path) -> Optional[Version]:
    versions = []
    unversioned_executable = dist_directory / (APP_NAME + ".exe")
    if unversioned_executable.exists():
        versions.append((1, 0))

    for executable in dist_directory.glob(APP_NAME + "_*.exe"):
        match = VERSIONED_EXE.match(executable.name)
        if match:
            versions.append((int(match.group(1)), int(match.group(2))))
    return max(versions) if versions else None


def next_version(dist_directory: Path) -> Version:
    current = latest_version(dist_directory)
    return (1, 0) if current is None else (current[0], current[1] + 1)


def main() -> None:
    project_directory = Path(__file__).resolve().parent
    dist_directory = project_directory / "dist"
    major, minor = next_version(dist_directory)
    version = "{}.{}".format(major, minor)
    executable_name = "{}_{}".format(APP_NAME, version)

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        executable_name,
        "--icon",
        "RF_icon.ico",
        "--add-data",
        "RF_icon.ico;.",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "torchaudio",
        "--exclude-module",
        "pygame",
        "gui.py",
    ]
    subprocess.run(command, cwd=project_directory, check=True)
    print("Created dist\\{}.exe".format(executable_name))


if __name__ == "__main__":
    main()
