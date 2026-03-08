import torch
from transformers import AutoModelForVision2Seq, AutoTokenizer, AutoProcessor, TrainingArguments, Trainer, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig
from PIL import Image, UnidentifiedImageError
import os
from torch.utils.data import Dataset, DataLoader

MAX_LEN = 1500


def _is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _safe_open_image(path, image_size):
    try:
        image = Image.open(path).convert('RGB')
        image = image.resize(image_size, Image.BICUBIC)
        return image
    except (UnidentifiedImageError, OSError, ValueError):
        return None

class OCRDataset(Dataset):
    def __init__(self, data_file, tokenizer, image_path='train_data', image_size=(448, 448), max_retries=2):
        self.data = []
        self.image_size = image_size
        self.max_retries = max_retries
        invalid_count = 0
        with open(data_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('\t', 1)
                if len(parts) != 2:
                    continue
                img_name, text = parts[0].strip(), parts[1].strip()
                img_path = os.path.join(image_path, img_name)
                if not os.path.exists(img_path):
                    invalid_count += 1
                    continue
                if not _is_valid_image(img_path):
                    invalid_count += 1
                    continue
                self.data.append({'image_path': img_path, 'text': text})
        if invalid_count:
            print(f"Skipped {invalid_count} invalid or missing images in {data_file}.")
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        attempts = 0
        image = None
        item = None
        while attempts < min(self.max_retries, len(self.data)):
            item = self.data[idx]
            image = _safe_open_image(item['image_path'], self.image_size)
            if image is not None:
                break
            attempts += 1
            idx = (idx + 1) % len(self.data)
        if image is None:
            raise RuntimeError("Failed to load a valid image after retries.")
        text = item['text'].strip()

        key, sep, value = text.partition(':')
        key = key.strip() if key.strip() else 'field'
        value = value.strip() if sep else text

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"What is the value for {key}?"},
                ],
            },
            {"role": "assistant", "content": value},
        ]

        return {'messages': messages, 'image': image}

def collate_fn(batch):
    full_texts = [
        processor.apply_chat_template(
            ex["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        for ex in batch
    ]

    prompt_texts = [
        processor.apply_chat_template(
            ex["messages"][:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex in batch
    ]

    images = [ex["image"] for ex in batch]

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

    prompt_ids = processor.tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        add_special_tokens=False,
    )["input_ids"]

    prompt_lens = (prompt_ids != pad_id).sum(dim=1)

    labels = input_ids.clone()
    bs, seqlen = labels.shape
    for i in range(bs):
        pl = int(prompt_lens[i].item())
        pl = min(pl, seqlen)
        labels[i, :pl] = -100
    labels[labels == pad_id] = -100

    enc["labels"] = labels
    return enc

# Model and Tokenizer
model_id = "Qwen/Qwen3-VL-2B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)

# LoRA Configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Datasets
train_dataset = OCRDataset('train_data/train.txt', tokenizer)
val_dataset = OCRDataset('train_data/val.txt', tokenizer)

# Training Arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    load_best_model_at_end=True,
    remove_unused_columns=False,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate_fn,
)

def run_inference(sample_paths, max_new_tokens=64):
    model.eval()
    for img_path in sample_paths:
        if not os.path.exists(img_path):
            continue
        image = _safe_open_image(img_path, (448, 448))
        if image is None:
            print(f"INFER {img_path}: skipped invalid image")
            continue
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Extract all key-value pairs from this document."},
                ],
            },
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], return_tensors='pt', padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        print(f"INFER {img_path}: {decoded[0]}")

if __name__ == "__main__":
    train_output = trainer.train()
    trainer.log_metrics("train", train_output.metrics)
    trainer.save_metrics("train", train_output.metrics)
    trainer.save_state()

    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)

    adapter_dir = "./lora_adapter_qwen3_vl"
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    sample_images = [
        os.path.join("train_data", "images", "1001.png"),
        os.path.join("train_data", "images", "1002.png"),
        os.path.join("train_data", "images", "1003.png"),
    ]
    run_inference(sample_images)
