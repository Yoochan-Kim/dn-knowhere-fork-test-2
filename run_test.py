import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    args = parse_argument()
    check_build_options(args)

    os.chdir(SCRIPT_DIR)

    venv_path = ensure_venv()
    install_conan(venv_path, "1.61.0")

    if args.clean:
        reset_dirs()

    if not args.clean and args.build:
        reset_dirs()
        run_conan_install(venv_path, args)
        build(venv_path, args)

    if args.test:
        run_ctest(args)

def check_build_options(args):
    build_only_flags = [
        ("--with_cuvs", args.with_cuvs),
        ("--with_diskann", args.with_diskann),
        ("--coverage", args.coverage),
        ("--asan", args.asan),
        ("--vdpu", args.vdpu),
        ("--vdpu_mockup", args.vdpu_mockup),
        ("--vdpu_driver_git_repo", args.vdpu_driver_git_repo),
        ("--vdpu_driver_git_tag", args.vdpu_driver_git_tag),
        ("--rt_utils_git_repo", args.rt_utils_git_repo),
        ("--rt_utils_git_tag", args.rt_utils_git_tag),
    ]
    build_or_test_flags = [
        ("--debug", args.debug),
    ]

    if not args.build:
        for flag, enabled in build_only_flags:
            if enabled:
                raise RuntimeError(f"{flag} compile option must be used with --build")
        for flag, enabled in build_or_test_flags:
            if enabled and not args.test:
                raise RuntimeError(f"{flag} compile option must be used with --build or --test")

    if args.vdpu and args.vdpu_mockup:
        raise RuntimeError("--vdpu and --vdpu_mockup cannot be used together")

def ensure_venv():
    venv_path = os.path.join(SCRIPT_DIR, "venv")

    if not os.path.exists(venv_path):
        try:
            subprocess.run(["python3.11", "-m", "venv", venv_path], check=True)
        except FileNotFoundError:
            print("Error: python3.11 not found.")
            sys.exit(1)

    return venv_path

def install_conan(venv_path, conan_version):
    python_exe = os.path.join(venv_path, "bin", "python")

    subprocess.run(
        [python_exe, "-m", "pip", "install", "--upgrade", "pip"],
        check=True
    )
    subprocess.run(
        [python_exe, "-m", "pip", "install", f"conan=={conan_version}"],
        check=True
    )

def reset_dirs():
    subprocess.run('rm -rf build', shell=True, check=True)

def run_conan_install(venv_path, args):
    env = os.environ.copy()
    bin_path = os.path.join(venv_path, "bin")
    env['PATH'] = f"{bin_path}:{env['PATH']}"
    env['VIRTUAL_ENV'] = venv_path

    subprocess.run('mkdir -p build', shell=True, check=True)
    build_dir = os.path.join(SCRIPT_DIR, 'build')
    os.chdir(build_dir)

    conan_install_cmd = 'conan install .. --build=missing -o with_ut=True'

    if args.vdpu_mockup:
        conan_install_cmd += ' -o with_vdpu=mockup'
    elif args.vdpu:
        conan_install_cmd += ' -o with_vdpu=True'
    else:
        conan_install_cmd += ' -o with_vdpu=False'

    if args.with_cuvs:
        conan_install_cmd += ' -o with_cuvs=True'
    if args.with_diskann:
        conan_install_cmd += ' -o with_diskann=True'
    if args.coverage:
        conan_install_cmd += ' -o with_coverage=True'
    if args.asan:
        conan_install_cmd += ' -o with_asan=True'

    build_type = 'Debug' if args.debug else 'Release'
    conan_install_cmd += f' -s compiler.libcxx=libstdc++11 -s build_type={build_type}'

    subprocess.run(conan_install_cmd, shell=True, env=env, check=True)

def build(venv_path, args):
    env = os.environ.copy()
    bin_path = os.path.join(venv_path, "bin")
    env['PATH'] = f"{bin_path}:{env['PATH']}"
    env['VIRTUAL_ENV'] = venv_path

    conan_build_cmd = 'conan build ..'

    cmake_options = []
    if args.vdpu_driver_git_repo:
        cmake_options.append(f'-DVDPU_DRIVER_GIT_REPO={args.vdpu_driver_git_repo}')
    if args.vdpu_driver_git_tag:
        cmake_options.append(f'-DVDPU_DRIVER_GIT_TAG={args.vdpu_driver_git_tag}')
    if args.rt_utils_git_repo:
        cmake_options.append(f'-DRT_UTILS_GIT_REPO={args.rt_utils_git_repo}')
    if args.rt_utils_git_tag:
        cmake_options.append(f'-DRT_UTILS_GIT_TAG={args.rt_utils_git_tag}')

    if cmake_options:
        env['CONAN_CMAKE_OPTIONS'] = ' '.join(cmake_options)
        conan_build_cmd += f' -- {" ".join(cmake_options)}'

    subprocess.run(conan_build_cmd, shell=True, env=env, check=True)
    os.chdir(SCRIPT_DIR)

def run_ctest(args):
    build_type = 'Debug' if args.debug else 'Release'
    build_dir = os.path.join(SCRIPT_DIR, 'build')

    if not os.path.exists(build_dir):
        raise RuntimeError('build directory not found. run with --build first.')

    test_base = os.path.join(build_dir, build_type, 'tests', 'ut')
    tests = {
        'knowhere': os.path.join(test_base, 'knowhere_tests'),
        'vdpu': os.path.join(test_base, 'vdpu', 'knowhere_vdpu_tests')
    }

    test_suite = args.test

    targets = tests if test_suite == 'all' else {test_suite: tests[test_suite]}

    missing = [name for name, path in targets.items() if not os.path.exists(path)]
    if missing:
        raise RuntimeError(f'test binary not found: {", ".join(missing)}')

    failed = [name for name, path in targets.items() if subprocess.call(path) != 0]
    if failed:
        raise RuntimeError(f'test failed: {", ".join(failed)}')

def parse_argument():
    parser = argparse.ArgumentParser()
    task_group = parser.add_argument_group('task', 'build, test, or etc')
    task_group.add_argument("--build", help="run build before test", action="store_true")
    task_group.add_argument("--test", nargs='?', const='vdpu', default=None,
                           choices=['all', 'vdpu', 'knowhere'],
                           help="run unit tests. Options: vdpu (default), all, knowhere")
    task_group.add_argument("--clean", help="clean up the build directory", action="store_true")

    build_options = parser.add_argument_group('build', "build options must be used with '--build'")
    build_options.add_argument("--debug", help="enable Debug build (default: Release)", action="store_true")
    build_options.add_argument("--vdpu", help="enable VDPU support", action="store_true")
    build_options.add_argument("--vdpu_mockup", help="enable VDPU mockup for testing", action="store_true")
    build_options.add_argument("--with_cuvs", help="enable CUVS (GPU) support", action="store_true")
    build_options.add_argument("--with_diskann", help="enable DiskANN support", action="store_true")
    build_options.add_argument("--coverage", help="enable coverage measurement", action="store_true")
    build_options.add_argument("--asan", help="enable Address Sanitizer", action="store_true")
    build_options.add_argument("--vdpu_driver_git_repo", type=str, help="custom git repo url for vdpu_driver")
    build_options.add_argument("--vdpu_driver_git_tag", type=str, help="custom git tag (branch or commit SHA) for vdpu_driver")
    build_options.add_argument("--rt_utils_git_repo", type=str, help="custom git repo url for rt_utils")
    build_options.add_argument("--rt_utils_git_tag", type=str, help="custom git tag (branch or commit SHA) for rt_utils")

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit()
    return parser.parse_args()

if __name__ == "__main__":
    main()
