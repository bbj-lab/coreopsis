#!/bin/bash

#SBATCH --job-name=coreopsis
#SBATCH --output=./logs/scoring-%x-%j.stdout
#SBATCH --partition=bbjq
#SBATCH --qos=bbj_priority
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00

export HF_HUB_OFFLINE=1
export WANDB_MODE=offline

source ~/.bashrc
source .venv/bin/activate

# score ${ds}'s held-out data by each model in ${mdls} (dirs under output/, separated
# by spaces): extract the model's representations of ${ds}, then fit logistic
# regression on them. extract names its files after the model dir's last component,
# which models share (mdl-cotorra, coreopsis-round-<n>), so each model gets a dir of
# its own, named after the one above it. models not yet trained, or already scored,
# are skipped, so a job can be rerun as models land; delete a model's dir to rescore it
for mdl in ${mdls}; do
	scored=processed/${ds}/mdl-$(dirname ${mdl})
	if [[ ! -d output/${mdl} ]]; then
		echo "skipping ${mdl}: output/${mdl} not found"
		continue
	fi
	if [[ -s ${scored}/scores-rep-based-$(basename ${mdl}).parquet ]]; then
		echo "skipping ${mdl}: already scored"
		continue
	fi
	mkdir -p ${scored}
	cotorra extract \
		--extraction-config ${config_home}/extraction.yaml \
		--processed-data-home processed/${ds} \
		--model-home output/${mdl} \
		--output-home ${scored} || continue
	# the scorer reads the tokenizer and labels from beside the features; linked, as
	# copies for all 53 models of every site would come to hundreds of GB
	ln -sf ../{tokenizer.yaml,{train,tuning,held_out}_for_inference.parquet} ${scored}/
	cotorra rep-based-score \
		--scoring-config ${config_home}/scoring.yaml \
		--processed-data-home ${scored} \
		--model-home output/${mdl} \
		--estimator logistic-CV
done
