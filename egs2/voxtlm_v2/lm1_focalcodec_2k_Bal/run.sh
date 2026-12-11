#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

dumpdir=${FOCALCODEC_DUMP_DIR:-dump}
if [[ ! -f "$dumpdir/raw/.focalcodec_done.json" ]]; then
    echo "Complete FocalCodec Stage 3 in $dumpdir before running stages 4–10." >&2
    exit 1
fi

# The shared runner appends additional skip stages to this space-delimited list.
exec ../lm1_k2000_Bal/lm.sh \
    --stage 4 --stop_stage 4 \
    --train_set train --valid_set dev --test_sets test \
    --dumpdir "$dumpdir" --expdir "${FOCALCODEC_EXP_DIR:-exp}" \
    --lang en --token_type bpe --nbpe 10000 \
    --bpe_nlsyms data/nlsyms.txt --bpe_train_text "$dumpdir/bpe_train_text" \
    --lm_config conf/tuning/train_transformer_opt350.yaml \
    --lm_inference_asr_config conf/decode_lm_asr.yaml \
    --lm_inference_tts_config conf/decode_lm_tts_maxlen1200.yaml \
    --lm_test_text_asr "$dumpdir/raw/test/text.asr" \
    --lm_test_text_tts "$dumpdir/raw/test/text.tts" \
    --lm_test_text_textlm "$dumpdir/raw/test/text.textlm" \
    --lm_test_text_speechlm "$dumpdir/raw/test/text.speechlm" \
    --inference_lm valid.acc.best.pth "$@" --skip_stages "1 2 3 "
