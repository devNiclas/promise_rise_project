import pandas as pd
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

try:
    from src.classify_requirements_logits import LABELS, label_mapping
except ModuleNotFoundError:
    from classify_requirements_logits import LABELS, label_mapping



MODEL_NAME = "Qwen/Qwen2-1.5B"
TRAIN_FILE = "data/processed/train.csv"
VAL_FILE = "data/processed/val.csv"
OUTPUT_DIR = "checkpoints/qwen2_1.5b_lora_val_run1"
TEXT_COLUMN = "RequirementText"
LABEL_COLUMN = "_class_"
MAX_LENGTH = 512



def format_prompt(row: dict, tokenizer) -> dict:
    raw_label = str(row[LABEL_COLUMN]).strip()
    
    if raw_label in label_mapping:
        target_text = label_mapping[raw_label]
    elif raw_label in label_mapping.values():
        target_text = raw_label

    else:
        raise ValueError(f"Unknown label: {raw_label}")

    prompt = f"""Classify the software requirement below.
Requirement: "{row[TEXT_COLUMN]}"
Type:"""

    target = f"{target_text}{tokenizer.eos_token}"

    prompt_ids = tokenizer(prompt, truncation=True, max_length=MAX_LENGTH - 16)
    target_ids = tokenizer(target, add_special_tokens=False)

    input_ids = prompt_ids["input_ids"] + target_ids["input_ids"]
    attention_mask = prompt_ids["attention_mask"] + [1] * len(target_ids["input_ids"])
    labels = [-100] * len(prompt_ids["input_ids"]) + target_ids["input_ids"]

    return {
        "input_ids": input_ids[:MAX_LENGTH],
        "attention_mask": attention_mask[:MAX_LENGTH],
        "labels": labels[:MAX_LENGTH],
    }


def main() -> None:
    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(VAL_FILE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16


    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )



    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    train_ds = Dataset.from_pandas(train_df[[TEXT_COLUMN, LABEL_COLUMN]], preserve_index=False)
    val_ds = Dataset.from_pandas(val_df[[TEXT_COLUMN, LABEL_COLUMN]], preserve_index=False)

    tokenized_train = train_ds.map(
        lambda r: format_prompt(r, tokenizer),
        remove_columns=[TEXT_COLUMN, LABEL_COLUMN],

    )

    tokenized_val = val_ds.map(
        lambda r: format_prompt(r, tokenizer),
        remove_columns=[TEXT_COLUMN, LABEL_COLUMN],
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        num_train_epochs=3,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        logging_steps=10,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )

    trainer.train()

    adapter_dir = Path(OUTPUT_DIR) / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saving LoRA-adapter to {adapter_dir}.")


if __name__ == "__main__":
    main()



    