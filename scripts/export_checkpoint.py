"""Export a validation-selected checkpoint as portable safetensors shards."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file

from readrec.data import sha256, write_json
import readrec.model


def export(source, destination, max_shard_bytes=1_800_000_000):
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    state = json.loads((source / "trainer_state.json").read_text())
    selected = Path(state["best_model_checkpoint"])
    if selected.name != source.name:
        raise ValueError("Source is not the checkpoint selected by validation")
    config = json.loads((source / "config.json").read_text())
    if config.get("prompt_slots") != 4 or config.get("prompt_structure") != "slots":
        raise ValueError("The main release requires four independent readouts")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".readrec-export-", dir=destination.parent))
    try:
        for name in (
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja",
        ):
            if (source / name).exists():
                shutil.copy2(source / name, temporary / name)
        for key in list(config):
            if key.startswith("inturec_") or key in ("transfer_variant", "supervised_token_head", "_name_or_path"):
                del config[key]
        config["architectures"] = ["ReadRecForCausalLM"]
        config["auto_map"] = {"AutoModelForCausalLM": "model.ReadRecForCausalLM"}
        config["use_cache"] = True
        write_json(temporary / "config.json", config)
        write_json(temporary / "generation_config.json", dict(
            eos_token_id=config["eos_token_id"], pad_token_id=config["pad_token_id"],
            use_cache=True,
        ))
        shutil.copy2(readrec.model.__file__, temporary / "model.py")
        weight = source / "model.safetensors"
        with safe_open(weight, framework="pt", device="cpu") as handle:
            tensors = {}
            tensor_bytes = 0
            groups = []
            for key in handle.keys():
                shape = handle.get_slice(key).get_shape()
                dtype = handle.get_slice(key).get_dtype()
                if dtype != "BF16":
                    raise ValueError(f"Expected BF16 release weights: {key} has dtype {dtype}")
                elements = 1
                for size in shape:
                    elements *= size
                size = elements * 2
                if tensors and tensor_bytes + size > max_shard_bytes:
                    name = f"part-{len(groups) + 1:05d}.safetensors"
                    save_file(tensors, temporary / name, metadata={"format": "pt"})
                    groups.append((name, list(tensors), tensor_bytes))
                    tensors, tensor_bytes = {}, 0
                tensors[key] = handle.get_tensor(key)
                tensor_bytes += size
            if tensors:
                name = f"part-{len(groups) + 1:05d}.safetensors"
                save_file(tensors, temporary / name, metadata={"format": "pt"})
                groups.append((name, list(tensors), tensor_bytes))
        weight_map = {}
        for index, (name, keys, _) in enumerate(groups, 1):
            target = f"model-{index:05d}-of-{len(groups):05d}.safetensors"
            (temporary / name).rename(temporary / target)
            weight_map.update({key:target for key in keys})
        write_json(temporary / "model.safetensors.index.json", dict(
            metadata=dict(total_size=sum(size for _, _, size in groups)), weight_map=weight_map,
        ))
        # Reopen both formats and compare every tensor without relying on file hashes.
        shard_handles = {
            name:safe_open(temporary / name, framework="pt", device="cpu")
            for name in set(weight_map.values())
        }
        import torch
        with safe_open(weight, framework="pt", device="cpu") as original:
            if set(original.keys()) != set(weight_map):
                raise ValueError("Exported tensor keys differ from the selected checkpoint")
            for key, shard in weight_map.items():
                if not torch.equal(original.get_tensor(key), shard_handles[shard].get_tensor(key)):
                    raise ValueError(f"Export changed tensor {key}")
        provenance = dict(
            source_weight_sha256=sha256(weight), selected_step=state["global_step"],
            selected_epoch=state["epoch"], validation_loss=state["best_metric"],
            selection="validation title cross-entropy", prompt_slots=4,
            parameter_dtype="bfloat16", tensors=len(weight_map),
            base_model="Qwen/Qwen2.5-1.5B",
            base_revision="8faed761d45a263340a0528343f099c05c9a4323",
            export_tensor_equality_verified=True,
        )
        write_json(temporary / "provenance.json", provenance)
        checksums = {file.name:sha256(file) for file in sorted(temporary.iterdir())}
        write_json(temporary / "checksums.json", checksums)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
