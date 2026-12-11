# VoxTLM v2 with FocalCodec-Stream on D_Bal

This experiment uses the official causal FocalCodec-Stream checkpoint with one
2,048-entry codebook at 50 tokens/s. It reuses the OPT-350M configuration,
D_Bal splits, and multitask formatting from [lm1_k2000_Bal](../lm1_k2000_Bal).
Stage 3 reads the same duration-filtered, mono 16 kHz inputs as the
Phonological run. Source manifests and audio are linked into this recipe.
FocalCodec tokens, BPE, and LM checkpoints live in this recipe's own directories.

## Prepare Stage 3

Install FocalCodec in the same Python environment as ESPnet and download the
pinned model. This recipe was developed with FocalCodec source commit
`912b7f2c0cd43d54a8aed296bbcc925dec7d4ea3`.

```bash
python -m pip install 'git+https://github.com/lucadellalib/focalcodec.git@912b7f2c0cd43d54a8aed296bbcc925dec7d4ea3'
hf download lucadellalib/focalcodec_50hz_2k_causal config.json model.safetensors \
    --revision d39e41adc934f830f1416d35269a585f184b7fdc --local-dir downloads/focalcodec
ln -s model.safetensors downloads/focalcodec/config.safetensors

python stage3.py plan --source /absolute/path/to/lm1_k2000_Bal --shards 32
```

The source must contain the completed Stage 1–2 outputs and the duration-filtered
manifests under `dump/audio_raw_filtered/{asr,tts,speechlm}/{train,dev,test}`.
For a duration-stratified smoke test, use
`python stage3.py --dump-dir dump/smoke plan --source ... --shards 1 --smoke`
and point the encode and merge commands at the same `--dump-dir`.

Run one encode process per allocated GPU, with shard IDs from 0 to 31 for the
plan above. Rerunning a shard resumes after its last complete utterance.
Merge validates input IDs, frame counts, and code ranges before the
downstream recipe reads the new units.

```bash
python stage3.py encode --shard 0
# Run the other shard IDs before merging.
python stage3.py merge
./run.sh --stage 4 --stop_stage 6
# OPT-350M training uses the newly built BPE and calculated statistics.
./run.sh --stage 7 --stop_stage 7 --ngpu 1
```

## Synthesize audio after applying the LM

Stage 10 uses the existing KV-cache and TRAD-BS decoding config. To synthesize
its `score_tts/hyp.tok`, use the decoder from the same FocalCodec checkpoint.
The output WAV sample rate is 24 kHz.

```bash
./run.sh --stage 10 --stop_stage 10 --gpu_inference true
python codec.py --tokens path/to/score_tts/hyp.tok --output path/to/wavs
```
