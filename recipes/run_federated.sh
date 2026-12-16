#!/bin/bash

#SBATCH --job-name=coreopsis
#SBATCH --output=./logs/FL-%x-%j.stdout
#SBATCH --partition=bbjq
#SBATCH --qos=bbj_priority
# bbj_priority caps the whole qos at 4 gpus; a job asking for more never starts
#SBATCH --gres=gpu:4
#SBATCH --time=10-00:00:00

export HF_HUB_OFFLINE=1
export WANDB_MODE=offline

source ~/.bashrc
source .venv/bin/activate

# the log is named after the run, so that runs going at once keep separate logs
output_home=${output_home:-./output/c-fedavg10}

coreopsis run . standard \
	--stream \
	--run-config "
				 'fed-strategy'='${fed_strategy:-FedAvg}'
				 'output-home'='${output_home}'
				 'num-server-rounds'=${num_server_rounds:-10}
				 'datasets'='[$dsets_cfg]'
				 'training-config'='./src/coreopsis/config/training.yaml'
				 " \
	--federation-config "
						options.num-supernodes=${nsets}
						options.backend.client-resources.num-cpus=1
						options.backend.client-resources.num-gpus=1
						" \
	2>&1 | tee "./logs/federated-$(basename "${output_home}").log"
