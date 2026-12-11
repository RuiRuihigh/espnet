#!/usr/bin/env bash
#SBATCH --job-name=v1k2000ttskm_fallback
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1900M
#SBATCH --output=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v1/lm1_k2000_Bal_ttskmeans/log/myrun_tts_fallback.%j.out
#SBATCH --error=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v1/lm1_k2000_Bal_ttskmeans/log/myrun_tts_fallback.%j.err

set -e
set -u
set -o pipefail

cd /export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v1/lm1_k2000_Bal_ttskmeans

. ./path.sh
. ./cmd.sh

# Decode the fixed random 100 with TRAD-BS, then run vocoder and VERSA.

export HF_HOME="${PWD}/hf_cache"
export HF_HUB_OFFLINE=1

VOCODER_CKPT=/export/fs06/mliang17/phonologicaltokenizer_modify/ParallelWaveGAN/egs/ljspeech/hubert_voc_v1Balk2000_ttskmeans/exp/train_nodev_ljspeech_hifigan_hubert.v1/checkpoint-400000steps.pkl
[ -f "${VOCODER_CKPT}" ] || { echo "vocoder checkpoint 不存在: ${VOCODER_CKPT}" >&2; exit 1; }

D=exp/lm_train_transformer_opt350_en_bpe10000/decode_test_tts
COMMON="--stage 10 --stop_stage 10 --ngpu 1 --nclusters 2000 --inference_nj 8 --lm_config conf/tuning/train_transformer_opt350.yaml --inference_lm valid.acc.best.pth"

TTS_SUBDIR=text.tts.rand100.trad_bs
TTS_PROMPTS="${D}/prompts/${TTS_SUBDIR}"
mkdir -p "$(dirname -- "${TTS_PROMPTS}")"
cp "dump/raw/test/text.tts.rand100" "${TTS_PROMPTS}"
./run.sh ${COMMON} --python python3 \
    --lm_inference_tts_config conf/decode_lm_tts_maxlen1200.yaml \
    --lm_test_text_tts "${TTS_PROMPTS}"
python3 local/count_capped_steps.py "${D}/${TTS_SUBDIR}" 1200

(
    unset PYTHONPATH
    export PATH="${PWD}/utils:${PATH}"
    # shellcheck disable=SC1091
    source /opt/slurm_files/software/conda25/2025-08-21/etc/profile.d/conda.sh
    conda activate parallelwavegan
    bash local/eval_tts_vocoder.sh "${VOCODER_CKPT}" "${TTS_SUBDIR}"
)

echo "TRAD-BS results: ${D}/${TTS_SUBDIR}"
