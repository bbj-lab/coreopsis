#!/bin/bash

# tmux new -s co || tmux a -t co

# "[Errno 11] Resource temporarily unavailable" typically indicates a mount problem
# try: sudo umount /mnt/bbj-lab && sudo mount /mnt/bbj-lab

source .venv/bin/activate

export vers=2.1
export config_home=src/coreopsis/config

python3 recipes/preprocessing.py

export dsets=(data-raw/*-${vers}-icu)
export dsets=("${dsets[@]#data-raw/}")
export dsets_csv=$(printf '%s,' "${dsets[@]}")

export ref=MIMIC-${vers}-icu
others=()
for ds in "${dsets[@]}"; do
	[[ $ds != "$ref" ]] && others+=("$ds")
done

# each dataset comes in two versions, built from one collation:
# - processed/<ds>, tokenized by the tokenizer learned on ${ref}
# - processed/<ds>-agg, the agglomerated-vocab version, whose vocabulary starts as
#   ${ref}'s and takes on the words new to each other dataset in turn
dsets_agg=("${dsets[@]/%/-agg}")

# collate data
parallel --bar cocoa collate \
	--collation-config ${config_home}/collation.yaml \
	--raw-data-home data-raw/{} \
	--processed-data-home processed/{} \
	--verbose \
	::: "${dsets[@]}" \
	2>&1 | tee logs/collation.log

# learn tokenizer on reference dataset
cocoa tokenize \
	--tokenization-config ${config_home}/tokenization.yaml \
	--processed-data-home processed/${ref} \
	2>&1 | tee logs/tokenization-ref.log

# apply tokenizer to other datasets
parallel --bar cocoa tokenize \
	--tokenization-config ${config_home}/tokenization.yaml \
	--tokenizer-home processed/${ref}/tokenizer.yaml \
	--processed-data-home processed/{} \
	::: "${others[@]}" \
	2>&1 | tee logs/tokenization.log

# agglomerated-vocab version: copy in the collated data; rm first so that a link
# left by an earlier run is replaced rather than copied through
for ds in "${dsets[@]}"; do
	mkdir -p processed/${ds}-agg
	rm -f processed/${ds}-agg/{meds,subject_splits}.parquet
	cp processed/${ds}/{meds,subject_splits}.parquet processed/${ds}-agg/
done

# grow the vocabulary from ${ref}'s: each other dataset in turn keeps every word
# so far at its token and appends the words new to its training split
vocab=processed/${ref}/tokenizer.yaml
for ds in "${others[@]}"; do
	cocoa tokenize \
		--tokenization-config ${config_home}/tokenization.yaml \
		--append-to-vocabulary ${vocab} \
		--processed-data-home processed/${ds}-agg \
		2>&1 | tee logs/tokenization-agg-vocab-${ds}.log
	vocab=processed/${ds}-agg/tokenizer.yaml
done
cp ${vocab} processed/vocab-${vers}-icu-agg.yaml

# retokenize every dataset against the finished vocabulary, so that all share one
# vocabulary size, as federated training, transfer between datasets, and the
# combined dataset need; each word keeps the token the loop above gave it, and
# bins stay each dataset's own
parallel --bar cocoa tokenize \
	--tokenization-config ${config_home}/tokenization.yaml \
	--append-to-vocabulary processed/vocab-${vers}-icu-agg.yaml \
	--processed-data-home processed/{} \
	::: "${dsets_agg[@]}" \
	2>&1 | tee logs/tokenization-agg.log

# winnow data (prepare for inference)
parallel --bar cocoa winnow \
	--winnowing-config ${config_home}/winnowing.yaml \
	--processed-data-home ./processed/{} \
	::: "${dsets[@]}" "${dsets_agg[@]}" \
	2>&1 | tee logs/winnowing.log

# create a combined dataset for each version; for the agglomerated-vocab one, expect
# warnings that the tokenizer.yaml files differ: they share their lookup, not their
# bins or counts
cocoa combine-datasets \
	"${dsets[@]/#/processed/}" \
	--output-data-dir processed/all-${vers}-icu \
	2>&1 | tee logs/combining.log
cocoa combine-datasets \
	"${dsets_agg[@]/#/processed/}" \
	--output-data-dir processed/all-${vers}-icu-agg \
	2>&1 | tee logs/combining-agg.log

# train separate models on each dataset, in both versions
for ds in "${dsets[@]}" "all-${vers}-icu" "${dsets_agg[@]}" "all-${vers}-icu-agg"; do
	sbatch --export=ALL,ds=$ds,config_home=$config_home \
		--job-name=$ds \
		recipes/run_tuning.sh
done

# federated learning: `fed_run <strategy> <rounds> <suffix>` submits a run over all
# datasets in one version (suffix "" or -agg) to output/c-<strategy><rounds><suffix>;
# bbj_priority caps the whole qos at 4 gpus, so each run takes 2 and two can run side
# by side
fed_run() (
	run=c-${1,,}$2$3
	fed_dsets=("${dsets[@]/%/$3}")
	# the pooled all-* datasets join no federated run: combine-datasets writes them to
	# processed/, so the data-raw/ glob behind dsets shouldn't find them
	[[ " ${fed_dsets[*]} " != *" all-"* ]] || { echo "fed_run: all-* in dsets" >&2; exit 1; }
	dsets_cfg=$(printf '"%s",' "${fed_dsets[@]}")
	export fed_strategy=$1 num_server_rounds=$2 nsets=${#fed_dsets[@]}
	export dsets_cfg=${dsets_cfg%,} output_home=output/${run}
	sbatch --export=ALL \
		--job-name=${run} \
		--gres=gpu:2 \
		recipes/run_federated.sh
)

# a separate federated run for each version, over 100 rounds, as each round trains a
# client on 10/rounds epochs of its own data: at 30, the largest sites took ~1-2k
# steps between averages. The round ablation, and scoring, use ablation_rounds
num_server_rounds=100
ablation_rounds=(1 5 10 30 50)
for sfx in "" -agg; do
	fed_run FedAvg ${num_server_rounds} "${sfx}"
done

# ablate over server rounds
for n in "${ablation_rounds[@]}"; do
	for sfx in "" -agg; do
		fed_run FedAvg ${n} "${sfx}"
	done
done

# ablate over strategy, at the main runs' number of rounds
for strategy in FedAvgM FedAdam; do
	for sfx in "" -agg; do
		fed_run ${strategy} ${num_server_rounds} "${sfx}"
	done
done

# rep-based scoring: a job for each site in each version scores the site's held-out
# data by every model of that version: every site's (its own and the transfers), the
# pooled one, and the federated ones. jobs skip models not yet trained or already
# scored, so this can be rerun as models land
for sfx in "" -agg; do
	mdls=(
		"${dsets[@]/%/${sfx}/mdl-cotorra}"
		all-${vers}-icu${sfx}/mdl-cotorra
		c-fed{avg,avgm,adam}${num_server_rounds}${sfx}/coreopsis-round-${num_server_rounds}
	)
	for n in "${ablation_rounds[@]}"; do
		mdls+=(c-fedavg${n}${sfx}/coreopsis-round-${n})
	done
	for ds in "${dsets[@]/%/${sfx}}"; do
		ds=${ds} mdls="${mdls[*]}" sbatch --export=ALL \
			--job-name=${ds} \
			recipes/run_scoring.sh
	done
done

# baseline: cotorra's LightGBM-EHR (Luke Solo's lightgbm-ehr), fit on each site's
# own train split by a 50-trial search per outcome, stopped early on its tuning split,
# and scored on its held-out split. It reads meds.parquet, not tokens, and its inputs
# are the same in both versions, so one run per site serves both
for ds in "${dsets[@]}"; do
	sbatch --export=ALL,ds=$ds,config_home=$config_home \
		--job-name=$ds \
		recipes/run_baseline.sh
done

python3 recipes/demographics.py
# python3 recipes/postprocessing.py 2>&1 | tee logs/postprocessing.log
# python3 recipes/tokenwise.py
# python3 recipes/plotting.py
# python3 recipes/analyze-site-data.py
