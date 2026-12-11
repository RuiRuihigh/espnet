#!/usr/bin/env bash
#SBATCH --job-name=sqa_v1_forget
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=1900M
#SBATCH --output=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v2/lm1_k2000_Bal_opt1.3B_sqa/log/myrun_sqa_v1_forgetting.%j.out
#SBATCH --error=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v2/lm1_k2000_Bal_opt1.3B_sqa/log/myrun_sqa_v1_forgetting.%j.err

# 用法: sbatch myrun_sqa_v1_forgetting.sh [valid.acc.best.pth]
#
# SQA finetune 前(7epoch, zero-shot, 过拟合前最后一个最优点) vs 后的完整遗忘测试
# (OPT-1.3B 版,对齐 lm1_k2000_Bal_sqa 的同名脚本),一个脚本里
# 顺序跑完原来 4 个预训练任务全部对照:
#   1) textLM / speechLM PPL(Stage 8)+ ASR WER(Stage 9,自动拆 test-clean/other)
#   2) sWUGGY(lexical) + sBLIMP(syntactic),文本轨 + 语音轨(仿 lm1_k2000_Bal/
#      myrun_slm21.sh,checkpoint 换成 sqa finetune 的)
#   3) TTS:TRAD-BS 解码(beam5 撞满maxlen -> 贪心 -> top-p 0.9 采样,仿
#      lm1_k2000_Bal/myrun_tts_fallback.sh)+ vocoder + VERSA(CER/UTMOS),
#      100 句固定随机子集(local/tts_eval_subset/keys_random100.txt)
#
# 参照基线(finetune 之前,7epoch,SQA 训练前跑的原始结果,全部在 lm1_k2000_Bal_opt1.3B
# 自己的 exp/ 下,本脚本只读,不会写):
#   PPL/ASR  : exp/lm_train_transformer_opt1.3b_en_bpe10000/{perplexity_test_textlm,
#              perplexity_test_unitlm,decode_test_asr}/...
#   slm21    : exp/slm21_eval/submission/{lexical,syntactic}/{dev.txt,dev_speech.txt}
#              (只有最终打分数字,不是同一份 submission 文件可以直接复用 --
#              accuracy 数字见 local/slm21_pair_accuracy.py 的历史输出)
#   TTS      : exp/lm_train_transformer_opt1.3b_en_bpe10000/decode_test_tts/
#              text.tts.fb_final/vocoder_eval/checkpoint-400000steps/versa_eval/
#              avg_result.txt(7epoch 自己也跑过三级回退,同一个 rand100 子集 --
#              注意这份 7epoch 的基线本身就有约8%的句子提前停/漏字的问题,
#              对比的时候留意,不是 sqa finetune 引入的新问题)
#
# 本地写入范围(不碰 lm1_k2000_Bal):
#   - PPL/ASR/slm21/TTS 的所有输出都在本目录 exp/sqa_v1_ft、exp/slm21_eval 下
#   - TTS 回退用到的中间 prompt 文件(fb_greedy/fb_topp)写在本地 dump/tts_fallback/,
#     不写进 ${SRC}/dump/raw/test/(那是 lm1_k2000_Bal 自己的目录)
#   - sLM21 数据集、downloads/phonological_tokenizer、exp/kmeans、data/librispeech
#     全部软链接自 lm1_k2000_Bal(跟模型大小无关的共享资源,sqa目录建好时就已经
#     核对过完整,不会有写回原目录的风险 -- 这是之前给 350M 版本搭这套脚本时
#     踩过的坑,这次直接复用已经验证过的软链接策略)。
#     eval_tts_vocoder.sh 引用 lm1_k2000_Bal 自己的 data/test/speech/tts 走绝对路径。
set -e
set -u
set -o pipefail

cd /export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v2/lm1_k2000_Bal_opt1.3B_sqa
. ./path.sh
. ./cmd.sh
export HF_HOME="${PWD}/hf_cache"
export HF_HUB_OFFLINE=1

SRC=/export/fs06/mliang17/voxtlm_officialtest/espnet/egs2/voxtlm_v2/lm1_k2000_Bal_opt1.3B
LM_EXP=exp/sqa_v1_ft
CKPT=${1:-valid.acc.best.pth}

##############################################################################
# 1) textLM / speechLM PPL(Stage 8)+ ASR WER(Stage 9)
##############################################################################
./lm.sh --stage 8 --stop_stage 9 --skip_train true \
    --lang en --token_type bpe --nbpe 10000 \
    --dumpdir ${SRC}/dump --train_set train --valid_set dev --test_sets test \
    --lm_exp "${LM_EXP}" --inference_lm "${CKPT}" \
    --gpu_inference true --inference_nj 8 \
    --lm_inference_asr_config conf/decode_lm_asr.yaml \
    --lm_test_text_asr ${SRC}/dump/raw/test/text.asr \
    --lm_test_text_textlm ${SRC}/dump/raw/test/text.textlm \
    --lm_test_text_speechlm ${SRC}/dump/raw/test/text.speechlm

##############################################################################
# 2) sWUGGY(lexical) + sBLIMP(syntactic),文本轨 + 语音轨 + 打分
#    local/slm21_common.sh 里 LM_CONFIG/LM_FILE 是写死路径(指向 ${LM_EXP}/valid.acc.best.pth),
#    跟 myrun_sqa_v1_forgetting.sh 默认参数保持一致;如果传了
#    别的 CKPT,注意 local/slm21_common.sh 里的 LM_FILE 是写死的,需要同步手改。
##############################################################################
bash local/eval_slm21_text.sh
bash local/eval_slm21_speech.sh
bash local/eval_slm21_score.sh > "${LM_EXP}/slm21_score.txt"
cat "${LM_EXP}/slm21_score.txt"

##############################################################################
# 3) TTS: TRAD-BS 解码 + vocoder + VERSA(仿 lm1_k2000_Bal/myrun_tts_fallback.sh,
#    checkpoint 换成 sqa finetune 的,中间文件全部落本地不写回 SRC)
##############################################################################
VOCODER_CKPT=/export/fs06/mliang17/phonologicaltokenizer_modify/ParallelWaveGAN/egs/ljspeech/phon_voc1/exp/train_nodev_ljspeech_hifigan_phon.v1/checkpoint-400000steps.pkl
[ -f "${VOCODER_CKPT}" ] || { echo "vocoder checkpoint 不存在: ${VOCODER_CKPT}" >&2; exit 1; }

D=${LM_EXP}/decode_test_tts
LM_CFG=conf/tuning/finetune_sqa_v1_opt1.3b.yaml
COMMON_TTS="--stage 10 --stop_stage 10 --ngpu 1 --gpu_inference true --inference_nj 8 --lang en --token_type bpe --nbpe 10000 --dumpdir ${SRC}/dump --train_set train --valid_set dev --test_sets test --lm_config ${LM_CFG} --lm_exp ${LM_EXP} --inference_lm ${CKPT}"

TTS_SUBDIR=text.tts.rand100.trad_bs
TTS_PROMPTS="${D}/prompts/${TTS_SUBDIR}"
mkdir -p "$(dirname -- "${TTS_PROMPTS}")"
cp "${SRC}/dump/raw/test/text.tts.rand100" "${TTS_PROMPTS}"
./lm.sh ${COMMON_TTS} --python python3 \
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

##############################################################################
# 汇总: finetune(${CKPT}) vs zero-shot(7epoch,finetune 之前)
##############################################################################
BASE=${SRC}/exp/lm_train_transformer_opt1.3b_en_bpe10000
sumavg() { grep "Sum/Avg" "$1" 2>/dev/null || echo "(找不到 $1)"; }

echo "======================================================================"
echo "==== 汇总: finetune(${CKPT}) vs zero-shot(7epoch) ===="
echo "======================================================================"
echo "---- textLM PPL ----"
echo "finetune : $(cat ${LM_EXP}/perplexity_test_textlm/*/ppl)"
echo "zero-shot: $(cat ${BASE}/perplexity_test_textlm/*/ppl)"
echo "---- speechLM PPL ----"
echo "finetune : $(cat ${LM_EXP}/perplexity_test_unitlm/*/ppl)"
echo "zero-shot: $(cat ${BASE}/perplexity_test_unitlm/*/ppl)"
echo "---- ASR WER(合并) ----"
echo "finetune : $(sumavg ${LM_EXP}/decode_test_asr/decode_lm_asr/score_wer/result.txt)"
echo "zero-shot: $(sumavg ${BASE}/decode_test_asr/decode_lm_asr/score_wer/result.txt)"
for split in test_clean test_other; do
    echo "---- ASR WER (${split}) ----"
    echo "finetune : $(sumavg ${LM_EXP}/decode_test_asr/decode_lm_asr/score_wer/${split}/result.txt)"
    echo "zero-shot: $(sumavg ${BASE}/decode_test_asr/decode_lm_asr/score_wer/${split}/result.txt)"
done
echo "---- sWUGGY/sBLIMP: finetune(${CKPT}) ----"
cat "${LM_EXP}/slm21_score.txt"
echo "---- sWUGGY/sBLIMP: zero-shot(7epoch,来自 ${SRC}/log/myrun_eval_resume.1810598.out) ----"
cat <<'EOF'
lexical (text): accuracy=83.10% (40000 pairs)
lexical (speech): accuracy=67.41% (40000 pairs)
syntactic (text): accuracy=70.00% (25200 pairs)
syntactic (speech): accuracy=57.50% (25200 pairs)
EOF
echo "---- TTS: finetune(${CKPT}), TRAD-BS ----"
cat "${D}/${TTS_SUBDIR}/vocoder_eval/checkpoint-400000steps/versa_eval/avg_result.txt"
echo "---- TTS: zero-shot(7epoch), historical fallback ----"
if [ -s "${BASE}/decode_test_tts/text.tts.fb_final/vocoder_eval/checkpoint-400000steps/versa_eval/avg_result.txt" ]; then
    cat "${BASE}/decode_test_tts/text.tts.fb_final/vocoder_eval/checkpoint-400000steps/versa_eval/avg_result.txt"
fi