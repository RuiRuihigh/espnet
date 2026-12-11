"""Reuse Bal Stage 1–2 data and produce independent FocalCodec units."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from codec import CODEBOOK_SIZE, HOP_LENGTH, SAMPLE_RATE, encode, load_codec

TASKS = ("asr", "tts", "speechlm")
SPLITS = ("train", "dev", "test")
GROUPS = tuple(itertools.product(TASKS, SPLITS))


def link_file(source, destination):
    source = source.resolve(strict=True)
    if destination.is_symlink() and destination.resolve() == source:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def read_mapping(path):
    entries = {}
    with path.open() as stream:
        for line in stream:
            key, value = line.rstrip("\n").split(maxsplit=1)
            if key in entries:
                raise ValueError(f"Duplicate ID {key} in {path}")
            entries[key] = value
    return entries


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plan(args):
    source = args.source.resolve(strict=True)
    args.dump_dir.mkdir(parents=True, exist_ok=True)
    state = args.dump_dir / "focalcodec"
    if state.exists():
        raise FileExistsError(f"{state} already exists. Reuse the plan or choose a new dump directory.")

    for split in SPLITS:
        link_file(source / f"data/{split}/speech", Path(f"data/{split}/speech"))
        link_file(source / f"data/{split}/text", Path(f"data/{split}/text"))
    if (source / "data/librispeech").is_dir():
        link_file(source / "data/librispeech", Path("data/librispeech"))
    filtered = source / "dump/audio_raw_filtered"
    link_file(source / "dump/audio_raw", args.dump_dir / "audio_raw")
    link_file(filtered, args.dump_dir / "audio_raw_filtered")
    with tempfile.TemporaryDirectory(prefix=".plan-", dir=args.dump_dir) as tmp:
        staging = Path(tmp) / "focalcodec"
        staging.mkdir()
        totals = {}
        index = 0
        with ExitStack() as stack:
            handles = [stack.enter_context((staging / f"{i:04}.manifest.jsonl").open("w"))
                       for i in range(args.shards)]
            for task, split in GROUPS:
                subdir = filtered / task / split
                lengths = read_mapping(subdir / "utt2num_samples")
                scp = read_mapping(subdir / "wav.scp")
                if not scp or scp.keys() != lengths.keys():
                    raise ValueError(f"Mismatched wav.scp and utt2num_samples in {subdir}")
                selected = sorted(scp)
                if args.smoke:
                    by_length = sorted(selected, key=lambda utt: int(lengths[utt]))
                    chosen = [int((len(by_length) - 1) * p) for p in (0, 0.5, 0.9, 1)]
                    selected = sorted({by_length[n] for n in chosen})
                samples = 0
                for utt in selected:
                    raw_path = Path(scp[utt])
                    if scp[utt].endswith("|"):
                        raise ValueError(f"Stage 2 WAV scp contains a pipe for {utt}")
                    if not raw_path.is_absolute():
                        raw_path = source / raw_path
                    length = int(lengths[utt])
                    if length <= 0:
                        raise ValueError(f"Invalid duration for {utt}")
                    samples += length
                    handles[index % args.shards].write(
                        json.dumps([task, split, utt, str(raw_path), length], separators=(",", ":")) + "\n"
                    )
                    index += 1
                totals[f"{task}/{split}"] = dict(utterances=len(selected), hours=samples / SAMPLE_RATE / 3600)
        if index < args.shards:
            raise ValueError(f"Requested {args.shards} shards for only {index} utterances")
        write_json(staging / "plan.json", dict(source=str(source), shards=args.shards, smoke=args.smoke, groups=totals))
        staging.rename(state)
    print(json.dumps(dict(utterances=index, groups=totals), indent=2), flush=True)


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def check_record(source, row):
    if source[:3] != row[:3] or not row[3]:
        raise ValueError(f"Token output does not match manifest row {source[:3]}")
    ids = [int(tok) for tok in row[3].split()]
    if not ids or min(ids) < 0 or max(ids) >= CODEBOOK_SIZE or abs(len(ids) - source[4] / HOP_LENGTH) > 2:
        raise ValueError(f"Invalid token output for {row[:3]}")


def shard_paths(state, index):
    return tuple(state / f"{index:04}.{suffix}"
                 for suffix in ("manifest.jsonl", "tokens.jsonl", "model.json", "done.json"))


def prepare_transcripts(source, destination, group_tokens):
    with group_tokens.open() as stream:
        wanted = {line.split(maxsplit=1)[0] for line in stream}
    matched = set()
    skipped = 0
    pending = destination.with_suffix(".tmp")
    with source.open() as stream, pending.open("w") as output:
        for line in stream:
            key = line.split(maxsplit=1)[0]
            if key not in wanted:
                skipped += 1
            else:
                if key in matched:
                    raise ValueError(f"Duplicate transcript ID {key} in {source}")
                matched.add(key)
                output.write(line)
    if matched != wanted:
        raise ValueError(f"Missing transcripts in {source}: {sorted(wanted - matched)[:5]}")
    if skipped:
        pending.replace(destination)
    else:
        pending.unlink()
        link_file(source, destination)


def encode_shard(args, state, index):
    import time

    import torch

    manifest, output, model_record, done = shard_paths(state, index)
    checkpoint = args.model.resolve(strict=True)
    weights = checkpoint.with_suffix(".safetensors")
    info = weights.stat()
    signature = dict(manifest_sha256=file_digest(manifest), config_sha256=file_digest(checkpoint),
                     weights=str(weights), bytes=info.st_size, mtime_ns=info.st_mtime_ns)
    with (state / f"{index:04}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if model_record.exists():
            if json.loads(model_record.read_text()) != signature:
                raise ValueError("Manifest or codec weights changed. Use a fresh dump directory.")
        else:
            if output.exists():
                raise FileExistsError(output)
            write_json(model_record, signature)
        if done.exists():
            print(f"Shard {index} already completed", flush=True)
            return

        remaining = read_rows(manifest)
        completed = 0
        with output.open("a+b") as stream:
            stream.seek(0)
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    stream.truncate(offset)
                    break
                check_record(next(remaining), json.loads(line))
                completed += 1
            model = None
            seconds = 0
            load_seconds = 0
            started = time.monotonic()
            for row in remaining:
                if model is None:
                    model = load_codec(checkpoint, args.device)
                    load_seconds = time.monotonic() - started
                    if args.device.startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats(args.device)
                ids = encode(model, args.device, row[3], row[4])
                record = row[:3] + [" ".join(map(str, ids))]
                stream.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
                completed += 1
                seconds += row[4] / SAMPLE_RATE
                if completed == 1 or completed % 100 == 0:
                    stream.flush()
                    print(f"Shard {index}: {completed} utterances", flush=True)
            stream.flush()
            os.fsync(stream.fileno())
        report = dict(utterances=completed, new_audio_seconds=seconds, model_load_seconds=load_seconds,
                      elapsed_seconds=time.monotonic() - started)
        if model is not None and args.device.startswith("cuda"):
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / (1024 ** 3)
        write_json(done, report)
        print(f"Shard {index} complete: {report}", flush=True)


def merge(args, state, metadata):
    raw = args.dump_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    done = raw / ".focalcodec_done.json"
    if done.exists():
        print(done.read_text(), end="")
        return
    signatures = []
    for shard in range(metadata["shards"]):
        manifest, output, model_record, complete = shard_paths(state, shard)
        if not complete.is_file():
            raise FileNotFoundError(f"Unfinished shard: {shard}")
        signature = json.loads(model_record.read_text())
        if signature.pop("manifest_sha256") != file_digest(manifest):
            raise ValueError(f"Input manifest changed: {shard}")
        signatures.append(signature)
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError("Shards used different codec checkpoints")
    source = Path(metadata["source"])
    counts = dict.fromkeys(GROUPS, 0)
    with (state / "merge.lock").open("w") as lock, tempfile.TemporaryDirectory(dir=state) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        temp = Path(tmp)
        with ExitStack() as stack:
            handles = {group: stack.enter_context((temp / "-".join(group)).open("w")) for group in GROUPS}
            for shard in range(metadata["shards"]):
                manifest, output, _, complete = shard_paths(state, shard)
                count = 0
                for source_row, tokens in zip(read_rows(manifest), read_rows(output), strict=True):
                    check_record(source_row, tokens)
                    task, split, utt, values = tokens
                    group = (task, split)
                    handles[group].write(f"{utt} {values}\n")
                    counts[group] += 1
                    count += 1
                if count != json.loads(complete.read_text())["utterances"]:
                    raise ValueError(f"Bad utterance count for shard {shard}")
        for task, split in GROUPS:
            if counts[(task, split)] != metadata["groups"][f"{task}/{split}"]["utterances"]:
                raise ValueError(f"Bad merged count for {task}/{split}")
            dest = raw / split / "speech" / task
            dest.mkdir(parents=True, exist_ok=True)
            group_file = temp / f"{task}-{split}"
            subprocess.run(["sort", "-k1,1", "-o", str(dest / "token.tmp"), str(group_file)],
                           check=True, env={**os.environ, "LC_ALL": "C"})
            (dest / "token.tmp").replace(dest / "token")
            src = source / "dump/audio_raw_filtered" / task / split
            for field in ("wav.scp", "utt2num_samples", "utt2spk", "spk2utt"):
                if (src / field).is_file():
                    link_file(src / field, dest / field)
            if task in ("asr", "tts"):
                prepare_transcripts(src / "text", dest / "text", group_file)
        for split in SPLITS:
            input_text = source / "data" / split / "text/textlm/text"
            dest = raw / split / "text/textlm/text"
            if metadata["smoke"]:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with input_text.open() as stream:
                    dest.write_text("".join(itertools.islice(stream, 4)))
            else:
                link_file(input_text, dest)
        write_json(done, dict(model=signatures[0], groups=metadata["groups"], smoke=metadata["smoke"]))
    print(f"Merged {sum(counts.values())} utterances into {raw}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path, default=Path("dump"))
    commands = parser.add_subparsers(dest="mode", required=True)
    prepare = commands.add_parser("plan")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--shards", type=int, default=32, choices=range(1, 129), metavar="1–128")
    prepare.add_argument("--smoke", action="store_true")
    tokenize = commands.add_parser("encode")
    tokenize.add_argument("--shard", type=int, required=True)
    tokenize.add_argument("--model", type=Path, default=Path("downloads/focalcodec/config.json"))
    tokenize.add_argument("--device", default="cuda")
    commands.add_parser("merge")
    args = parser.parse_args()
    if args.mode == "plan":
        plan(args)
    else:
        state = args.dump_dir / "focalcodec"
        metadata = json.loads((state / "plan.json").read_text())
        if args.mode == "merge":
            merge(args, state, metadata)
        elif 0 <= args.shard < metadata["shards"]:
            encode_shard(args, state, args.shard)
        else:
            parser.error("Shard index is outside the prepared plan")


if __name__ == "__main__":
    main()
