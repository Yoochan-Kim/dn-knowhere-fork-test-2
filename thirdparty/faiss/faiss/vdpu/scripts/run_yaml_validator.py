import argparse
import os
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError
from shutil import rmtree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BENCHMARK_DIR = os.path.join(SCRIPT_DIR, "..", "benchmark")
YAML_CHECKER_PACKAGE = "git+ssh://git@github.com/dnload/rt_utils.git@dev#subdirectory=python/bench_utils/yaml_checker"


def get_venv_path():
    return os.path.join(SCRIPT_DIR, "venv")


def clean_venv():
    venv_path = get_venv_path()

    if os.path.exists(venv_path):
        rmtree(venv_path)
        print(f"Virtual environment at: {venv_path} removed successfully")
    else:
        print(f"No virtual environment found at: {venv_path}")


def ensure_venv():
    venv_path = get_venv_path()

    if not os.path.exists(venv_path):
        print(f"Creating virtual environment at: {venv_path}")
        try:
            subprocess.run([sys.executable, "-m", "venv", venv_path], check=True)
        except Exception as e:
            print(f"Error creating venv: {e}", file=sys.stderr)
            sys.exit(1)

    return venv_path


def install_yaml_checker(venv_path):
    python_exe = os.path.join(venv_path, "bin", "python")

    result = subprocess.run(
        [python_exe, "-c", "from importlib.metadata import version; version('rt-yaml-checker')"],
        capture_output=True
    )

    if result.returncode == 0:
        print("rt-yaml-checker is already installed. Skipping installation.")
        return

    print("Upgrading pip...")
    subprocess.run(
        [python_exe, "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
        capture_output=True
    )

    print(f"Installing rt_yaml_checker from {YAML_CHECKER_PACKAGE}...")
    subprocess.run(
        [python_exe, "-m", "pip", "install", YAML_CHECKER_PACKAGE],
        check=True
    )


def run_yaml_validator(venv_path, directory_path):
    rt_yaml_checker_exe = os.path.join(venv_path, "bin", "rt-yaml-checker")

    if not os.path.isdir(directory_path):
        print(f"Error: Directory not found - {directory_path}", file=sys.stderr)
        sys.exit(1)

    print(f"\nRunning YAML validator on directory: {directory_path}\n")

    result = subprocess.run(
        [rt_yaml_checker_exe, directory_path],
        cwd=SCRIPT_DIR
    )

    return result.returncode


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Validate benchmark YAML files using rt_yaml_checker",
        allow_abbrev=False
    )
    parser.add_argument(
        "--directory_path",
        type=str,
        default=DEFAULT_BENCHMARK_DIR,
        help=f"Path to directory containing YAML files to validate (default: {DEFAULT_BENCHMARK_DIR})"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove the virtual environment and exit"
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    if args.clean:
        clean_venv()
        sys.exit(0)

    if os.path.isabs(args.directory_path):
        directory_path = args.directory_path
    else:
        directory_path = os.path.join(SCRIPT_DIR, args.directory_path)

    directory_path = os.path.abspath(directory_path)

    venv_path = ensure_venv()
    install_yaml_checker(venv_path)

    exit_code = run_yaml_validator(venv_path, directory_path)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
