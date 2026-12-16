#!/bin/bash

#SBATCH --job-name=coreopsis
#SBATCH --output=./logs/baseline-%x-%j.stdout
#SBATCH --partition=tier2q
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00

# no gpu, so a cpu partition, clear of the 4-gpu caps; tier2q gives 12 GB per cpu,
# as the scorer joins each split's inference table to meds.parquet (215M rows for
# Amsterdam)

source ~/.bashrc
source .venv/bin/activate

# the LightGBM-EHR baseline on ${ds}: for each outcome, a 50-trial search over
# per-code statistics of each timeline's meds rows before the threshold and over
# LightGBM's parameters, the five best trials averaged. It saves nothing until
# every outcome is scored, so a job cut short starts over. The scores
# (scores-lightgbm-ehr-lightGBM.parquet), each outcome's trials and its ensemble go
# to processed/${ds}/bl-lightgbm-ehr/, as rep-based scoring gives each model a dir
mkdir -p processed/${ds}/bl-lightgbm-ehr
cotorra baseline-score \
	--scoring-config ${config_home}/scoring.yaml \
	--processed-data-home processed/${ds} \
	--output-home processed/${ds}/bl-lightgbm-ehr \
	--baseline lightgbm-ehr \
	--n-jobs ${SLURM_CPUS_PER_TASK}
