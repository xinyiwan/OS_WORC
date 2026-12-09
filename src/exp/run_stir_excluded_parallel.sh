#!/bin/bash
# Write one SLURM job script per STIR-excluded experiment (same layout as the lab template:
# SBATCH settings, environment, then the commands), and submit them so they run at the same time.
#
# Usage:
#   DRY_RUN=1 bash run_stir_excluded_parallel.sh   # only write the job scripts, do not submit
#   bash run_stir_excluded_parallel.sh             # write and submit all jobs
#
# Each job runs: simple_worc.py -> estimator.py -> combine.py (majority, average, max_prob),
# as in the template. Every job uses --exclude_stir 1 (STIR removed from T2W_FS).
#
# Settings can be overridden with environment variables, e.g.
#   PARTITION=genoa TIME=20:00:00 CPUS=192 bash run_stir_excluded_parallel.sh
# The modes are placeholders: edit the RUNS list.

set -euo pipefail

REPO=${REPO:-/projects/0/prjs1425/Osteosarcoma_WORC/OS_WORC}
JOBDIR=${JOBDIR:-jobs_stir_excluded}
PARTITION=${PARTITION:-genoa}
TIME=${TIME:-20:00:00}
CPUS=${CPUS:-192}
DRY_RUN=${DRY_RUN:-0}
RES=/projects/0/prjs1425/Osteosarcoma_WORC/res_analysis

# name | modality | version | simple_worc arguments
RUNS=(
  # Clinical-only baselines on the dummy images, T2W-containing subject sets
  "dummy_T2W_FS_clin|dummy|v1|--mode 2 --label_type Huvos --dummy_subjects_from T2W_FS"
  "dummy_T1W_T2W_FS_clin|dummy|v1|--mode 2 --label_type Huvos --dummy_subjects_from T1W+T2W_FS"
  "dummy_T2W_FS_T1W_FS_C_clin|dummy|v1|--mode 2 --label_type Huvos --dummy_subjects_from T2W_FS+T1W_FS_C"
  "dummy_all_three_clin|dummy|v1|--mode 2 --label_type Huvos --dummy_subjects_from T1W+T1W_FS_C+T2W_FS"

  # Combined models (imaging + clinical) on multi-modality subject sets
  "combined_T1W_T2W_FS|T1W|v1|--mode 1 --label_type T1W+T2W_FS"
  "combined_T2W_FS_T1W_FS_C|T1W|v1|--mode 1 --label_type T2W_FS+T1W_FS_C"
  "combined_all_three|T1W|v1|--mode 1 --label_type T1W+T1W_FS_C+T2W_FS"

  # T2W_FS single-modality runs: default Huvos and the sensitivity subgroups
  "T2W_FS_Huvos|T2W_FS|v1|--mode 1 --label_type Huvos"
  "T2W_FS_Philips_1.5T|T2W_FS|v1|--mode 1 --label_type Philips_1.5T"
  "T2W_FS_Philips_1.5T_internal|T2W_FS|v1|--mode 1 --label_type Philips_1.5T_internal"
)

write_job() {
  local name=$1 modality=$2 version=$3 args=$4
  local job_script="$JOBDIR/$name.sh"
  cat > "$job_script" <<EOF
#!/bin/bash

###########################
# Settings for slurm
###########################
#SBATCH --job-name=$name
#SBATCH --out=logs_COM/%x_%j.out
#SBATCH --error=logs_COM_error/%x_%j.err
#SBATCH --time=$TIME
#SBATCH --partition=$PARTITION
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=$CPUS


###########################
# Set up your software environment
###########################
module purge
module load 2023
module load Python/3.11.3-GCCcore-12.3.0
cd $REPO
source .env/bin/activate


###########################
# Execute tasks
###########################
python $REPO/src/exp/simple_worc.py --exp_name $name --modality $modality --version $version $args --exclude_stir 1
python $REPO/src/analysis/estimator.py --exp_name $name --modality $modality --version $version --save_dir WORC_COM_OS_tmp
python $REPO/src/analysis/combine.py  \\
    --input_json $RES/$name/results.json \\
    --method majority
python $REPO/src/analysis/combine.py  \\
    --input_json $RES/$name/results.json \\
    --method average
python $REPO/src/analysis/combine.py  \\
    --input_json $RES/$name/results.json \\
    --method max_prob
EOF
  echo "$job_script"
}

mkdir -p "$JOBDIR"

for entry in "${RUNS[@]}"; do
  IFS='|' read -r name modality version args <<< "$entry"
  job_script=$(write_job "$name" "$modality" "$version" "$args")

  if [ "$DRY_RUN" = "1" ]; then
    echo "written (not submitted): $job_script"
  else
    # The #SBATCH --out paths are relative, so submit from the repo root where logs_COM lives
    mkdir -p "$REPO/logs_COM" "$REPO/logs_COM_error"
    job_abs="$(cd "$(dirname "$job_script")" && pwd)/$(basename "$job_script")"
    (cd "$REPO" && sbatch "$job_abs")
  fi
done
