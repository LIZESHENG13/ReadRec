"""Train ReadRec using the next-title objective and validation loss selection."""

import json
import os
from pathlib import Path
import shutil
import tomllib

import torch
from transformers import (
    AutoConfig, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
    Trainer, TrainerCallback, TrainingArguments, set_seed,
)

from readrec.data import DOMAINS, TOKENS, TitleDataset, sha256, split_file, write_json
from readrec.model import ReadRecForCausalLM


class LossHistory(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            with (Path(args.output_dir) / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(logs or {}, step=state.global_step, epoch=state.epoch)) + "\n")


def train(args):
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    settings = config["training"]
    model_spec = config["model"]
    dataset = args.dataset or config["data"]["dataset"]
    if dataset not in DOMAINS:
        raise ValueError(f"Unknown dataset: {dataset}")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 1 or torch.cuda.device_count() > 1:
        raise ValueError("The paper protocol uses one GPU; select it with CUDA_VISIBLE_DEVICES")
    micro = settings["micro_batch"]
    batch = settings["effective_batch"]
    if batch % (micro * world):
        raise ValueError("effective_batch must be divisible by micro_batch * WORLD_SIZE")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory for each training run")
    output.mkdir(parents=True, exist_ok=True)
    seed = settings.get("seed", 0)
    set_seed(seed)
    base = args.base_model or model_spec["backbone"]
    revision = model_spec.get("revision") if args.base_model is None else None
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    tokenizer.padding_side = "left"
    tokens = list(tokenizer.additional_special_tokens)
    tokens += [token for token in TOKENS if token not in tokens]
    tokenizer.add_special_tokens(dict(additional_special_tokens=tokens))
    model_config = AutoConfig.from_pretrained(base, revision=revision)
    model_config.prompt_slots = model_spec["readouts"]
    model_config.thought_token_id = tokenizer.convert_tokens_to_ids(TOKENS[0])
    model_config.use_cache = False
    dtype = getattr(torch, settings.get("dtype", "bfloat16"))
    ReadRecForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    model = ReadRecForCausalLM.from_pretrained(
        base, revision=revision, config=model_config,
        torch_dtype=dtype, attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.initialize_readouts()
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.convert_tokens_to_ids(TOKENS[2])
    model.generation_config.pad_token_id = model.config.pad_token_id
    model.generation_config.eos_token_id = model.config.eos_token_id
    set_seed(seed)
    paths = {split: split_file(args.data_root, dataset, split) for split in ("train", "valid", "info")}
    data = {
        split: TitleDataset(paths[split], tokenizer, DOMAINS[dataset], model_config.prompt_slots,
                            limit=args.limit)
        for split in ("train", "valid")
    }
    provenance = dict(
        dataset=dataset, base_model=base, revision=revision, settings=settings,
        readouts=model_config.prompt_slots, seed=seed, torch=torch.__version__,
        files={split: dict(name=path.name, sha256=sha256(path)) for split, path in paths.items()},
        rows={split: len(value) for split, value in data.items()},
        title_loss_reduction="token mean per microbatch; equal accumulation weights",
        checkpoint_selection="validation title cross-entropy", test_used_for_selection=False,
    )
    write_json(output / "run_config.json", provenance)
    train_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=settings["epochs"],
        per_device_train_batch_size=micro, per_device_eval_batch_size=settings.get("eval_batch", 4),
        gradient_accumulation_steps=batch // (micro * world),
        learning_rate=settings["learning_rate"], warmup_steps=settings["warmup_steps"],
        lr_scheduler_type="linear", weight_decay=0.0, max_grad_norm=0.0, optim="adamw_torch",
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing=settings.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        save_only_model=True, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        prediction_loss_only=True, report_to="none", remove_unused_columns=False,
        seed=seed, data_seed=seed, logging_steps=1, dataloader_num_workers=2,
        dataloader_persistent_workers=True, logging_nan_inf_filter=False,
        max_steps=args.max_steps,
    )
    trainer = Trainer(
        model=model, args=train_args, train_dataset=data["train"], eval_dataset=data["valid"],
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8),
        callbacks=[LossHistory(), EarlyStoppingCallback(early_stopping_patience=settings["patience"])],
    )
    trainer.model_accepts_loss_kwargs = False
    trainer.train()
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        selected = Path(trainer.state.best_model_checkpoint)
        if not selected.is_dir():
            raise RuntimeError("The validation-selected checkpoint is missing")
        write_json(output / "selection.json", dict(
            checkpoint=selected.name, validation_loss=trainer.state.best_metric,
            best_step=trainer.state.best_global_step,
        ))
        (output / "best").symlink_to(selected.name, target_is_directory=True)
        for checkpoint in output.glob("checkpoint-*"):
            if checkpoint != selected:
                shutil.rmtree(checkpoint)
    trainer.accelerator.wait_for_everyone()
