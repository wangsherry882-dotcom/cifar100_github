#!/usr/bin/env bash
# Run only the two new structures, with the original three seeds.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs

for mode in deep768_1536 deep768x4; do
    for seed in 1 2 3; do
        output="results_cifar100_exp2/ffn_${mode}_seed${seed}"
        if [[ -f "${output}/result.txt" ]]; then
            echo "Skipping completed run: ${output}"
            continue
        fi
        if [[ -e "${output}" ]]; then
            echo "Output already exists without result.txt: ${output}. Move it before rerunning." >&2
            exit 1
        fi
        echo "Running ${mode}, seed=${seed}"
        python -u code/train_ffn_cifar100_exp2.py \
            --mode "${mode}" --seed "${seed}" --split-seed 42 \
            --epochs 80 --patience 80 --batch-size 64 \
            --head-lr 0.001 --ffn-lr 0.0001 --weight-decay 0.01 \
            --mixup-alpha 0.8 --cutmix-alpha 1.0 \
            --val-size 5000 --data-dir ./data_cifar100 \
            --out "${output}" \
            2>&1 | tee "logs/exp2_${mode}_seed${seed}.log"
    done
done

python code/plot_cifar100_exp2.py
