#!/usr/bin/env bash
#SBATCH --job-name=v1_k2k_wavlm_fb
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1900M
#SBATCH --output=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v1/lm1_k2000_Bal_ttskmeans_wavlm/log/myrun_tts_fallback.%j.out
#SBATCH --error=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v1/lm1_k2000_Bal_ttskmeans_wavlm/log/myrun_tts_fallback.%j.err

set -e
set -u
set -o pipefail

cd /export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v1/lm1_k2000_Bal_ttskmeans_wavlm

. ./path.sh
. ./cmd.sh

# Decode the fixed random 100 with TRAD-BS, then run vocoder and VERSA.

export HF_HOME="${PWD}/hf_cache"
export HF_HUB_OFFLINE=1

VOCODER_CKPT=/export/fs06/mliang17/phonologicaltokenizer_modify/ParallelWaveGAN/egs/ljspeech/wavlm_voc1_2k/exp/train_nodev_ljspeech_hifigan_wavlm.v1/checkpoint-400000steps.pkl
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
    # conda.sh 在部分节点(c17)上不存在,直接用环境的 bin
    export PATH="/home/mliang17/.conda/envs/parallelwavegan/bin:${PATH}"
    bash local/eval_tts_vocoder.sh "${VOCODER_CKPT}" "${TTS_SUBDIR}"
)

echo "TRAD-BS results: ${D}/${TTS_SUBDIR}"
