#!/bin/bash
# Tests cuBNM wheels (e.g. built by the GitHub Actions release/build workflows) on a GPU.
#
# Intended for Raven (MPCDF). Run it on a login node: the wheels are downloaded and one
# virtual environment per wheel (Python version) and CUDA extra is created there (requires
# internet), and then a single SLURM job is submitted to an A100 node (no internet) which
# runs the tests in each environment and prints a summary at the end.
# With --local, the tests run directly on the current machine instead (e.g. an interactive
# GPU node such as Robin, which shares the file system with Raven). On Robin, uv cannot
# create the environments (it fails to lock its Python installation directory on /u), so
# create them on Raven first (run without --local and do not submit), then run with
# --local --no-setup on Robin.
#
# The full test suite runs for the Python version(s) in --full-python, and a selection of
# tests for the other versions.
#
# Usage:
#   tools/test_wheels.sh [--run <run id> | --tag <tag> | --wheel-dir <dir>]
#                        [--python "3.10 3.13"] [--extras "cu13 cu12"]
#                        [--full-python "3.13"] [--full-tests "..."] [--tests "..."]
#                        [--local] [--no-setup] [--partition gpu|gpudev]
#                        [--time HH:MM:SS] [--yes]
#   --run:       GitHub Actions run id whose "wheels" artifact is tested
#   --tag:       test the wheels of the latest release.yml run of this tag (e.g. v0.1.1rc2)
#                (default if none of --run/--tag/--wheel-dir is given: latest release.yml run)
#   --wheel-dir: test local wheels in this directory instead
#   --python:    Python versions to test (default: all wheels)
#   --extras:    cubnm extras to install with the wheels (default: cu13)
#   --full-python: Python versions for which --full-tests are run (default: 3.13)
#   --full-tests:  ';'-separated pytest invocations, relative to dev/tests, run for
#                  --full-python (default: "optimize/test.py;sim/test.py;utils/test.py")
#   --tests:     ';'-separated pytest invocations, relative to dev/tests, run for the
#                other Python versions (default: "optimize/test.py -k CMAES;sim/test.py -k rWW-",
#                where "rWW-" selects rWW but not rWWEx)
#   --local:     run the tests directly on this machine (requires a GPU), without SLURM
#   --no-setup:  do not (re)create the environments, use the existing ones
#   --partition: SLURM partition (default: gpu; gpudev is limited to 15 min)
#   --time:      SLURM time limit (default: 02:00:00, or 00:15:00 on gpudev)
#   --yes:       submit/run without asking for confirmation
#
# Requirements: `gh` (authenticated) and `uv` on PATH. Variables read from dev/.env:
#   CUBNM_TEST_DIR: directory for downloaded wheels and environments (required)
#   CUBNM_LOG_DIR:  directory for logs (default: $CUBNM_TEST_DIR/logs)
#
# Note: regular virtual environments are used rather than `uv run --with`, because in
# uv's layered environments CuPy (via cuda-pathfinder) does not find the NVIDIA libraries
# installed from wheels (e.g. libcublas).
set -euo pipefail
REPO=amnsbr/cubnm
DEV_DIR=$(cd "$(dirname "$0")/.." && pwd -P)
if [ -f "$DEV_DIR/.env" ]; then
    source "$DEV_DIR/.env"
fi
if [ -z "${CUBNM_TEST_DIR:-}" ]; then
    echo "CUBNM_TEST_DIR is not set (add it to $DEV_DIR/.env)"
    exit 1
fi
CUBNM_TEST_DIR=$(mkdir -p "$CUBNM_TEST_DIR" && cd "$CUBNM_TEST_DIR" && pwd -P)
LOG_DIR=${CUBNM_LOG_DIR:-$CUBNM_TEST_DIR/logs}
mkdir -p "$LOG_DIR"

run_id=""; tag=""; wheel_dir=""; pythons=""; extras="cu13"
full_pythons="3.13"
full_tests="optimize/test.py;sim/test.py;utils/test.py"
tests="optimize/test.py -k CMAES;sim/test.py -k rWW-"
partition="gpu"; time_limit=""; yes=0; local_run=0; setup=1
while [ $# -gt 0 ]; do
    case $1 in
        --run) run_id=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        --wheel-dir) wheel_dir=$(cd "$2" && pwd -P); shift 2 ;;
        --python) pythons=$2; shift 2 ;;
        --extras) extras=$2; shift 2 ;;
        --full-python) full_pythons=$2; shift 2 ;;
        --full-tests) full_tests=$2; shift 2 ;;
        --tests) tests=$2; shift 2 ;;
        --local) local_run=1; shift ;;
        --no-setup) setup=0; shift ;;
        --partition) partition=$2; shift 2 ;;
        --time) time_limit=$2; shift 2 ;;
        --yes) yes=1; shift ;;
        -h|--help) sed -n '2,47p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# get the wheels
if [ -n "$wheel_dir" ]; then
    work_dir=$CUBNM_TEST_DIR/wheels/local_$(echo "$wheel_dir" | md5sum | cut -c1-8)
    mkdir -p "$work_dir"
    ln -sfn "$wheel_dir" "$work_dir/wheels"
else
    if [ -z "$run_id" ]; then
        if [ -n "$tag" ]; then
            run_id=$(gh run list -R $REPO -w release.yml -b "$tag" -L 1 --json databaseId -q '.[0].databaseId')
        else
            run_id=$(gh run list -R $REPO -w release.yml -L 1 --json databaseId -q '.[0].databaseId')
        fi
        if [ -z "$run_id" ]; then
            echo "No release.yml run found${tag:+ for $tag}"
            exit 1
        fi
    fi
    gh run view "$run_id" -R $REPO
    work_dir=$CUBNM_TEST_DIR/wheels/run_$run_id
    if ! ls "$work_dir"/wheels/*.whl > /dev/null 2>&1; then
        echo "Downloading wheels of run $run_id to $work_dir/wheels"
        gh run download "$run_id" -R $REPO -n wheels -D "$work_dir/wheels"
    fi
fi

# create one environment per wheel (Python version) and extra
envs=(); full_envs=()
for whl in "$work_dir"/wheels/cubnm-*.whl; do
    cp_tag=$(basename "$whl" | grep -oE -- '-cp3[0-9]+-' | head -n 1 | tr -d '-')
    py_ver="3.${cp_tag#cp3}"
    if [ -n "$pythons" ] && [[ ! " $pythons " =~ " $py_ver " ]]; then
        continue
    fi
    for extra in $extras; do
        env_name=${cp_tag}_$extra
        if [ $setup -eq 1 ]; then
            echo "Creating environment $env_name ($(basename "$whl")[$extra])"
            uv venv -q --clear --python "$py_ver" "$work_dir/venvs/$env_name"
            uv pip install -q --python "$work_dir/venvs/$env_name/bin/python" "$whl[$extra]" pytest
        elif [ ! -x "$work_dir/venvs/$env_name/bin/python" ]; then
            echo "Environment $env_name does not exist in $work_dir/venvs (run without --no-setup first)"
            exit 1
        fi
        envs+=("$env_name")
        if [[ " $full_pythons " =~ " $py_ver " ]]; then
            full_envs+=("$env_name")
        fi
    done
done
if [ ${#envs[@]} -eq 0 ]; then
    echo "No wheels found in $work_dir/wheels${pythons:+ for Python $pythons}"
    exit 1
fi

# write the job script
job=$work_dir/job_$(date +%Y%m%d_%H%M%S).sh
cat > "$job" <<EOF
#!/bin/bash -l
# generated by tools/test_wheels.sh
echo "Node: \$(hostname)"
nvidia-smi -L
cd "$DEV_DIR/tests"
read -r -d '' full_specs <<'SPECS' || true
$(echo "$full_tests" | tr ';' '\n')
SPECS
read -r -d '' specs <<'SPECS' || true
$(echo "$tests" | tr ';' '\n')
SPECS
full_envs=" ${full_envs[*]:-} "
summary=""
for env_name in ${envs[*]}; do
    py=$work_dir/venvs/\$env_name/bin/python
    echo; echo "########## \$env_name (\$(date +%T))"
    \$py -c "
import importlib.metadata as m
pkgs = ['cubnm', 'numpy', 'scipy', 'pandas', 'pymoo', 'cupy-cuda12x', 'cupy-cuda13x', 'numba-cuda']
vers = []
for p in pkgs:
    try:
        vers.append(f'{p} {m.version(p)}')
    except m.PackageNotFoundError:
        pass
print(', '.join(vers))
"
    if [[ "\$full_envs" == *" \$env_name "* ]]; then
        env_specs=\$full_specs
    else
        env_specs=\$specs
    fi
    while IFS= read -r spec; do
        [ -z "\$spec" ] && continue
        echo; echo "## pytest \$spec (\$(date +%T))"
        if eval "\$py -m pytest -p no:cacheprovider --import-mode=importlib -v \$spec < /dev/null"; then
            summary+="PASS  \$env_name  \$spec"\$'\n'
        else
            summary+="FAIL  \$env_name  \$spec"\$'\n'
        fi
    done <<< "\$env_specs"
done
echo; echo "########## Summary"
printf '%s' "\$summary"
EOF
chmod +x "$job"

# run directly on this machine
if [ $local_run -eq 1 ]; then
    log=$LOG_DIR/cubnm_test_wheels-local_$(date +%Y%m%d_%H%M%S).out
    echo
    echo "Environments: ${envs[*]}"
    echo "Full tests (${full_envs[*]:-none}): $full_tests"
    echo "Selected tests (other environments): $tests"
    echo "Running $job on $(hostname) (log: $log)"
    if [ $yes -eq 0 ]; then
        read -r -p "Run? [y/N] " answer || answer=""
        if [[ ! "$answer" =~ ^[Yy]$ ]]; then
            echo "Not run. The job script is at $job"
            exit 0
        fi
    fi
    "$job" 2>&1 | tee "$log"
    exit 0
fi

# submit
if [ "$partition" = "gpudev" ]; then
    resources=(--cpus-per-task=1 --mem=10000 -t "${time_limit:-00:15:00}")
else
    resources=(--cpus-per-task=18 --mem=125000 -t "${time_limit:-02:00:00}")
fi
sbatch_cmd=(sbatch -J cubnm_test_wheels -o "$LOG_DIR/%x-%j.out" -p "$partition"
    --nodes=1 --ntasks=1 --constraint=gpu --gres=gpu:a100:1 "${resources[@]}" "$job")
echo
echo "Environments: ${envs[*]}"
echo "Full tests (${full_envs[*]:-none}): $full_tests"
echo "Selected tests (other environments): $tests"
echo "Command: ${sbatch_cmd[*]}"
"${sbatch_cmd[@]:0:1}" --test-only "${sbatch_cmd[@]:1}" 2>&1 | tail -n 1
if [ $yes -eq 0 ]; then
    read -r -p "Submit? [y/N] " answer || answer=""
    if [[ ! "$answer" =~ ^[Yy]$ ]]; then
        echo "Not submitted. The job script is at $job"
        exit 0
    fi
fi
"${sbatch_cmd[@]}"
echo "Log: $LOG_DIR/cubnm_test_wheels-<job id>.out"
