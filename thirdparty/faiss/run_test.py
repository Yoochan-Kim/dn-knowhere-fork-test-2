import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    args = parse_argument()
    check_build_options(args)

    os.chdir(SCRIPT_DIR)

    if args.clean:
        reset_dirs()

    if not args.clean:
        if args.build:
            reset_dirs()
            run_cmake(args)
            build()

    if args.test:
        run_ctest(args)

    if args.test and args.coverage:
        run_coverage()

def check_build_options(args):
    if args.benchmark and not args.build:
        raise RuntimeError("--benchmark must be used with --build")

    if args.test and args.benchmark:
        raise RuntimeError("--test and --benchmark are mutually exclusive")

    # check if cmake build options are used with build
    if not args.build:
        if args.debug:
            raise RuntimeError("--debug compile option must be used with --build")
        if args.coverage:
            raise RuntimeError("--coverage compile option must be used with --build and --vdpu_mockup and --test")
        if args.asan:
            raise RuntimeError("--asan compile option must be used with --build and --debug")
        if args.tsan:
            raise RuntimeError("--tsan compile option must be used with --build and --debug")
        if args.vdpu_mockup:
            raise RuntimeError("--vdpu_mockup compile option must be used with --build")
        if args.stress:
            raise RuntimeError("--stress compile option must be used with --build")
        if args.rt_utils_git_repo:
            raise RuntimeError("--rt_utils_git_repo compile option must be used with --build")
        if args.rt_utils_git_tag:
            raise RuntimeError("--rt_utils_git_tag compile option must be used with --build")
        if args.vdpu_driver_git_repo:
            raise RuntimeError("--vdpu_driver_git_repo compile option must be used with --build")
        if args.vdpu_driver_git_tag:
            raise RuntimeError("--vdpu_driver_git_tag compile option must be used with --build")

    if args.coverage:
        if not args.vdpu_mockup or not args.test:
            raise RuntimeError("--coverage compile option must be used with --build and --vdpu_mockup")

def run_ctest(args):
    cwd = os.getcwd()
    build_path = os.path.join(cwd, 'build')
    os.chdir(build_path)
    if args.tsan or args.coverage:
        result = subprocess.call('OMP_NUM_THREADS=1 ctest --output-on-failure --timeout 2500', shell=True)
    else:
        result = subprocess.call('ctest --output-on-failure', shell=True)

    if result != 0:
        raise RuntimeError('unittest failed!')
    os.chdir(cwd)

def build():
    cwd = os.getcwd()
    build_path = os.path.join(cwd, 'build')
    os.chdir(build_path)

    res = subprocess.call('make -j4', shell=True)
    if res != 0:
        raise RuntimeError('build failed!')
    os.chdir(cwd)

def run_cmake(args):
    cmake_arg = 'cmake -S . -B build '
    if args.benchmark:
        cmake_arg += '-DBUILD_BENCHMARKS=ON '
    if args.debug:
        cmake_arg += '-DDEBUG=ON '
    if args.asan:
        cmake_arg += '-DASAN=ON '
    if args.tsan:
        cmake_arg += '-DTSAN=ON '
    if args.coverage:
        # Enable coverage flags for SonarQube code coverage analysis
        cmake_arg += '-DCOV=ON -DCMAKE_CXX_FLAGS="--coverage" '
    if args.vdpu_mockup:
        cmake_arg += '-DVDPU_MOCKUP=ON '
    if args.stress:
        cmake_arg += '-DSTRESS_TEST=ON '
    if args.vdpu_driver_git_repo:
        cmake_arg += f'-DVDPU_DRIVER_GIT_REPO={args.vdpu_driver_git_repo} '
    if args.vdpu_driver_git_tag:
        cmake_arg += f'-DVDPU_DRIVER_GIT_TAG={args.vdpu_driver_git_tag} '
    if args.rt_utils_git_repo:
        cmake_arg += f'-DRT_UTILS_GIT_REPO={args.rt_utils_git_repo} '
    if args.rt_utils_git_tag:
        cmake_arg += f'-DRT_UTILS_GIT_TAG={args.rt_utils_git_tag} '

    subprocess.run(cmake_arg, shell=True, check=True)

def reset_dirs():
    if os.path.exists('build'):
        subprocess.run('rm -rf build', shell=True)
        if os.path.exists('build/Testing'):
            print("Warning: retry remove build/Testing dir with sudo, the dir is made by sudo ctest for vdpu test.")
            # REMOVE build/Testing made by sudo
            subprocess.run('sudo rm -rf build', shell=True, check=True)
    if os.path.exists('coverage'):
        subprocess.run('rm -rf coverage', shell=True, check=True)

def remove_branch_coverage_from_xml(input_file, output_file):
    """Remove branch coverage attributes from SonarQube XML to create line-only coverage report."""
    import xml.etree.ElementTree as ET
    
    tree = ET.parse(input_file)
    root = tree.getroot()
    
    # Remove branchesToCover and coveredBranches attributes from all lineToCover elements
    for line in root.iter('lineToCover'):
        if 'branchesToCover' in line.attrib:
            del line.attrib['branchesToCover']
        if 'coveredBranches' in line.attrib:
            del line.attrib['coveredBranches']
    
    tree.write(output_file, encoding='UTF-8', xml_declaration=True)
    print(f"  Created line-only XML: {output_file}")

def run_coverage():
    ignore_regex = ".*test.*"
    print('Run Test Coverage')
    
    # Create coverage directory
    os.makedirs('coverage', exist_ok=True)
    
    # Common gcovr options
    common_options = [
        'gcovr',
        '--root=.',
        '--filter=faiss/vdpu/.*',
        '--exclude=' + ignore_regex,
        '--exclude-unreachable-branches',
        '--exclude-throw-branches'
    ]
    
    # Generate HTML coverage report
    print("Generating HTML coverage report...")
    subprocess.run([
        *common_options,
        '--html-details',
        '--output=coverage/coverage.html'
    ], check=True)
    
    # Generate SonarQube-compatible XML coverage report
    print("Generating XML coverage report for SonarQube...")
    subprocess.run([
        *common_options,
        '--sonarqube',
        '--output=coverage/coverage.xml'
    ], check=True)
    
    # Remove branch coverage data to show line coverage only
    print("Removing branch coverage data from XML...")
    remove_branch_coverage_from_xml('coverage/coverage.xml', 'coverage/coverage.xml')
    
    print("Coverage reports generated in coverage/ directory")
    print("  - coverage.xml: Line coverage only (for SonarQube)")


def parse_argument():
    parser = argparse.ArgumentParser()
    task_group = parser.add_argument_group('task', 'build, test, or etc')
    task_group.add_argument("--build", help="build the project (includes unit tests by default)", action="store_true")
    task_group.add_argument("--test", help="run unit tests (requires --build, mutually exclusive with --benchmark)", action="store_true")
    task_group.add_argument("--benchmark", help="build benchmarks only (requires --build, mutually exclusive with --test)", action="store_true")
    task_group.add_argument("--clean", help="clean up the build & coverage directory", action="store_true")

    build_options = parser.add_argument_group('build', 'build options must be used with \'--build\'')
    build_options.add_argument("--debug", help="enable the DEBUG macro", action="store_true")
    build_options.add_argument("--asan", help="enable address sanitizer", action="store_true")
    build_options.add_argument("--tsan", help="enable thread sanitizer", action="store_true")
    build_options.add_argument("--coverage", help="add coverage flag to compiler and run llvm-cov to get the test coverage of tests.", action="store_true")
    build_options.add_argument("--vdpu_mockup", help="add vdpu mockup for coverage test", action="store_true")
    build_options.add_argument("--stress", help="enable stress tests", action="store_true")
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
