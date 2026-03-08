# LoRA finetuning VLM

1. Our dataset is in OCR training format. 


## Dataset 

Number of samples: 2314
Structure:

train_data
    images
        1001.jpg
        1002.jpg
    train.txt
        images/image163.png	Faculty: Management

    val.txt
        images/1577.png	Choose only One: Film-Making

## Model 

Qwen3-8B model is required to be finetuned with this small number of data samples. Expansion of dataset will be done if the training procedure and code is correctly written and tested rigorously. 

HuggingFace Link: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct


## Multi-modal chat template for training multi-modal models. 

Create a multimodal chat template for training.

### Sample Code

```
def to_messages(example):
    prompt = build_prompt(example)
    target = clamp_text(build_target(example))

    example["messages"] = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": target}],
        },
    ]
    return example
```



## To Do
[] Also design the prompt for vision-language training which is passed to the model. It must use the dataset's metadata for context and enforces strict output constraints to reduce hallucination and keep supervision consistent across tasks. 

[] Also shuffle the dataset to avoid the ordering bias. 
[] Also enable the image decoding such that the images are only loaded during training time, keeping the preprocessing step lightweight and efficient. 
[] Resize the images to standard size, first check the original size of the image in order to use the standard size for all images from the dataset. 

## Vision Language Data Collator for Training

Creation of custom data collator which prepares multimodal chat-style batches for training from the training data. It converts each samples into model-ready tensors by jointly encoding text and images. 

### Sample Code for Collator

```
from typing import List, Dict, Any
import torch

MAX_LEN = 1500

def collate_fn(batch: List[Dict[str, Any]]):
    # 1) Build full chat text (includes assistant answer)
    full_texts = [
        processor.apply_chat_template(
            ex["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        for ex in batch
    ]

    # 2) Build prompt-only text (up to user turn; generation prompt on)
    prompt_texts = [
        processor.apply_chat_template(
            ex["messages"][:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex in batch
    ]

    # 3) Images
    images = [_resize_pil(ex["image"]) for ex in batch]

    # 4) Tokenize full inputs ONCE (text + images)
    enc = processor(
        text=full_texts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
    )

    input_ids = enc["input_ids"]
    pad_id = processor.tokenizer.pad_token_id

    # 5) Compute prompt lengths with TEXT-ONLY tokenization (much cheaper than text+images)
    prompt_ids = processor.tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        add_special_tokens=False,  # chat template already includes special tokens
    )["input_ids"]

    # Count non-pad tokens in prompt
    prompt_lens = (prompt_ids != pad_id).sum(dim=1)

    # 6) Labels: copy + mask prompt tokens + mask padding
    labels = input_ids.clone()
    bs, seqlen = labels.shape

    for i in range(bs):
        pl = int(prompt_lens[i].item())
        pl = min(pl, seqlen)
        labels[i, :pl] = -100

    # Mask padding positions too
    labels[labels == pad_id] = -100

    # If your processor produces pixel_values / image_grid_thw, keep them
    enc["labels"] = labels
    return enc

```

## Configure LoRA for Finetuning

```
from peft import LoraConfig, TaskType, get_peft_model

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj","k_proj","v_proj","o_proj",
        "gate_proj","up_proj","down_proj"
    ],
)

```

## Training Configuration 


```
from trl import SFTTrainer, SFTConfig

args = SFTConfig(
    output_dir=f"qwen3vl-open-schematics-{TASK}-lora",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    gradient_checkpointing=False,
    learning_rate=1e-4,             
    warmup_steps=10,
    weight_decay=0.01,
    max_grad_norm=1.0,
    bf16=True,
    fp16=False,
    lr_scheduler_type="cosine",
    logging_steps=10,
    report_to="none",
    remove_unused_columns=False,
)

```
