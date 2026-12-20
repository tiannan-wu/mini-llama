"""
QLoRA 微调（单卡 24G 跑 7B，或本地全精度跑 0.5B）

用法：
    1. 改 MODEL_NAME / DATA_PATH
    2. python qlora_finetune.py
    3. 显存不够：降 MAX_LEN 或 LORA_R；还是不够：换 4B 模型

数据格式：jsonl，每行 {"instruction": "...", "output": "..."}
"""

import json
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

import os

# ---- 两种模式 ----
# 本地（Windows / 8GB / 无 bitsandbytes）：QLORA_LOCAL=1
# 云端（Linux / 24GB+ / 有 bitsandbytes）：不设
LOCAL = os.environ.get("QLORA_LOCAL", "0") == "1"

if LOCAL:
    MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    OUTPUT_DIR = "out/qlora-local"
    MAX_LEN = 512
    LORA_R = int(os.environ.get("LORA_R", 8))
    LORA_ALPHA = int(os.environ.get("LORA_ALPHA", 2 * LORA_R))   # scaling = 2.0
    BATCH = 4                # 0.5B + 8GB 显存很宽，可以上 4
    GRAD_ACCUM = 4           # 等效 batch 16
    USE_4BIT = False
    USE_FLASH = False
else:
    MODEL_NAME = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
    OUTPUT_DIR = "out/qlora-qwen7b"
    MAX_LEN = 1024
    LORA_R = 16
    LORA_ALPHA = 32          # scaling = 2.0
    BATCH = 1
    GRAD_ACCUM = 16          # 等效 batch 16
    USE_4BIT = True
    # flash-attn 默认关：AutoDL 上装它要编译 10-20 分钟，第一次跑不值得。
    # 真要用就 USE_FLASH=1 python qlora_finetune.py
    USE_FLASH = os.environ.get("USE_FLASH", "0") == "1"

DATA_PATH = "data/train.jsonl"
MASK_PROMPT = True           # 只对回答部分算 loss（chat 模板的常见做法）

# ---- 不随模式变的 ----
LORA_DROPOUT = 0.05
LR = 2e-4
EPOCHS = 3
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def resolve_model_path(name: str) -> str:
    """把模型名解析成本地路径。

    为什么需要这一步：国内直连 huggingface.co 会超时（WinError 10060），
    transformers 会重试 5 次然后失败。用 modelscope 下载到本地缓存，
    再把【本地路径】传给 from_pretrained，就完全不碰 HF 的网络检查。
    """
    try:
        from modelscope import snapshot_download
        local = snapshot_download(name)
        print(f"[model] modelscope 本地路径: {local}")
        return local
    except Exception as e:
        print(f"[model] modelscope 失败，直接用原名: {e}")
        return name


def build_model():
    # use_kernels=False 必须加：transformers 5.x 默认会去 HF 下载优化过的
    # rotary kernel（kernels-community/rotary），国内网络下会失败或卡住。
    # 关掉之后走纯 PyTorch 路径，结果一样，只是少一层厂商优化。
    kwargs = {"device_map": "auto", "use_kernels": False}

    if USE_4BIT:
        # NF4 + 双量化 + bf16 计算（QLoRA 论文的三件套）
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        # 本地模式：全精度 bf16，不量化（Windows 装不了 bitsandbytes）
        kwargs["dtype"] = torch.bfloat16

    if USE_FLASH:
        kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(resolve_model_path(MODEL_NAME), **kwargs)

    if USE_4BIT:
        # 让梯度正确穿过量化层
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        # get_peft_model 会自动冻结非 LoRA 参数，这里不用手写
        pass

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        # 七件套：attention 四件 + MLP 三件
        # 论文只挂 q/v，但现代实践挂全部更好（QLoRA 起的惯例）
        target_modules=TARGET_MODULES,
    )
    return get_peft_model(model, lora)


def make_collator(pad_token_id: int):
    """手写 collator：input_ids 用 pad_token_id 补齐，labels 用 -100 补齐。

    为什么不用 DataCollatorForLanguageModeling：
      它会自己从 input_ids 生成 labels，覆盖掉我们算好的 prompt mask；
      而且对已经含 -100 的 labels 做 padding 时会报
      "excessive nesting (inputs type list where type int is expected)"。
    """
    def collate(batch):
        maxlen = max(len(x["input_ids"]) for x in batch)
        input_ids, labels, attn = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad = maxlen - n
            input_ids.append(list(x["input_ids"]) + [pad_token_id] * pad)
            labels.append(list(x["labels"]) + [-100] * pad)
            attn.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn),
        }
    return collate


def build_dataset(tokenizer):
    raw = load_dataset("json", data_files=DATA_PATH, split="train")

    def fmt(ex):
        # 用模型自己的 chat 模板（Instruct 模型必须这样，手写格式会错位）
        prompt_msgs = [{"role": "user", "content": ex["instruction"]}]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": ex["output"]}]

        # 注意 transformers 5.x：tokenize=True 返回的是 BatchEncoding，
        # 不是 list[int]。必须取 ["input_ids"]，否则 datasets.map 会报
        # "did not recognize Python value type when inferring Arrow type"。
        prompt_ids = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=True, add_generation_prompt=True
        )["input_ids"]
        full_ids = tokenizer.apply_chat_template(
            full_msgs, tokenize=True, add_generation_prompt=False
        )["input_ids"]
        full_ids = list(full_ids)[:MAX_LEN]

        labels = list(full_ids)
        if MASK_PROMPT:
            # prompt 部分设成 -100（CrossEntropy 会忽略），只对回答算 loss
            n_mask = min(len(prompt_ids), len(labels))
            labels[:n_mask] = [-100] * n_mask

        return {"input_ids": full_ids, "labels": labels,
                "attention_mask": [1] * len(full_ids)}

    ds = raw.map(fmt, remove_columns=raw.column_names)
    # 数据只有 100 条，留 10 条做 eval
    # val 从 10% 提到 30%：10 条 val 的平均 loss 有 ±0.048 的抖动
    # （100 条数据里抽 10 条，2sd 阈值 0.126 ≈ 我们整个 gap 0.130），
    # 那样任何超参对比都会被噪声淹没。30 条能把它压到 ±0.024。
    #
    # QLORA_SPLIT=1 时改用显式文件：data/split/train.jsonl + data/split/val.jsonl
    # 用于数据量对照（保证各档共用同一个 val 集，否则 eval 不可比）。
    import os as _os
    if _os.environ.get("QLORA_SPLIT") == "1":
        # 显式切分模式：两个文件分别 tokenize。
        # 注意必须先 load 再 map——上面的 ds 是【已 tokenize】的，
        # 直接塞未 tokenize 的数据集进去，Trainer 会报
        # "No columns match the model's forward signature"。
        from pathlib import Path as _Path
        _ld = load_dataset
        split_dir = _Path(__file__).parent / "data" / "split"
        raw2 = _ld("json", data_files={
            "train": str(split_dir / "train.jsonl"),
            "test": str(split_dir / "val.jsonl"),
        })
        ds2 = raw2.map(fmt, remove_columns=raw2["train"].column_names)
        return ds2["train"], ds2["test"]
    ds = ds.train_test_split(test_size=0.3, seed=42)
    return ds["train"], ds["test"]


def main():
    # seed 必须在 build_model() 之前：LoRA 的 A/B 初始化也吃 RNG
    # （之前放在后面，SEED 控制不到 LoRA 初始化 —— 2026-12-20 复核修正）
    seed_override = int(os.environ.get("SEED", 42))
    torch.manual_seed(seed_override)

    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL_NAME), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_model()
    train_ds, eval_ds = build_dataset(tokenizer)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"可训练参数 {trainable/1e6:.1f}M / 总参数 {total/1e6:.0f}M ({trainable/total*100:.2f}%)")

    # transformers 5.x 移除了 warmup_ratio，只能自己算 warmup_steps
    # 注意用 ceil 而不是 floor：Trainer 会把最后不满一个 batch 的样本也跑一遍。
    # 90 个样本、等效 batch 16 -> ceil(90/16) = 6 步/epoch，不是 5。
    # 用 floor 会低估步数（算成 15，实际 18）。
    per_step = BATCH * GRAD_ACCUM
    steps_per_epoch = -(-len(train_ds) // per_step)      # 向上取整
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(total_steps * 0.03))
    print(f"总优化步数 {total_steps}（{steps_per_epoch} 步/epoch × {EPOCHS}）"
          f"，warmup {warmup_steps} 步")

    max_steps_override = int(os.environ.get("MAX_STEPS", 0))

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        max_steps=max_steps_override if max_steps_override > 0 else -1,
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=1,              # 只有 18 步，每步都打出来
        seed=seed_override,
        save_strategy="no",           # 太短了，不用中间存
        eval_strategy="epoch",
        bf16=True,
        gradient_checkpointing=False,          # 0.5B + 8GB 不需要；开了反而慢
        optim="paged_adamw_8bit" if USE_4BIT else "adamw_torch",
        report_to="none",                     # 没装 wandb，别让它报错
        run_name=f"qlora-r{LORA_R}",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=make_collator(tokenizer.pad_token_id),
    )

    t0 = time.time()
    trainer.train()
    dt = time.time() - t0

    # ---- 必须记录的数字（填进 README 的表） ----
    print("\n===== 实验记录 =====")
    print(f"训练耗时        : {dt/60:.1f} min")
    print(f"显存峰值        : {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print(f"等效 batch      : {BATCH * GRAD_ACCUM}")
    print(f"样本/秒         : {len(train_ds) * EPOCHS / dt:.2f}")
    print("====================")

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # ---- 微调前后对比（用我们的任务，不是随便的 prompt）----
    print("\n===== 生成对比 =====")
    test_prompts = [
        # 格式迁移：训练里见过的题型
        "计算 23 + 45",
        "把 7.6 四舍五入到整数",
        # 少样本归纳：虚构术语【但数字是训练集里的】
        "对 12 做蓝移",
        # 真正的 OOD：数字在训练集里从没出现过
        "对 68 做蓝移",
        "对 87 做红移",
    ]
    model.eval()
    for p in test_prompts:
        msgs = [{"role": "user", "content": p}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=24, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {p:<24} -> {reply.strip()!r}")

    print()
    print("  预期：前两条变成 '答案是 X' 格式（格式迁移成功）")
    print("        第三条可能对（训练集里的数字）")
    print("        后两条大概率错（OOD，测的是归纳能力）")


if __name__ == "__main__":
    main()
