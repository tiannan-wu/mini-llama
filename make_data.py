"""
生成 QLoRA 微调用的数据

跑法：
    python make_data.py

产出：
    data/train.jsonl      100 条（80 算术 + 20 虚构术语）
    data/test_ood.jsonl    20 条（数字与训练集不重叠，用于看泛化）

设计意图：

    80 条算术题：固定输出格式 "答案是 X"
        → 微调前模型会啰嗦（"3.7 四舍五入后是 4。"）
        → 微调后应该稳定成 "答案是 4"
        → 这是【格式迁移】，LoRA 的强项

    20 条虚构术语：训练集里【只给例子不给定义】
        蓝移 = +7，红移 = -3
        → 测试集用没见过的数字
        → 答对 = 归纳出规则；答错 = 只记住配对
        → 这是【少样本归纳】，0.5B 大概率做不到，正是观察点

为什么数字要分组取样（groups）：
    如果训练集出现 12、20、35，测试集也用 12、20、35，
    那测试的就是记忆，测不出归纳。所以两组数字完全不相交。
"""

import json
import random
from pathlib import Path

SEED = 42
OUT_DIR = Path("data")

# 训练集和测试集用的数字池，完全不相交
TRAIN_POOL = list(range(1, 60))
TEST_POOL = list(range(60, 100))

# 虚构操作
BLUE_SHIFT = 7     # 蓝移：+7
RED_SHIFT = -3     # 红移：-3


def make_arithmetic(rng: random.Random, n_per_type: int = 20) -> list[dict]:
    """四类算术题，每类 n_per_type 条，格式统一为 '答案是 X'"""
    rows = []

    def add(instruction, answer):
        rows.append({"instruction": instruction, "output": f"答案是 {answer}"})

    # ① 四舍五入
    for _ in range(n_per_type):
        n = rng.randint(1, 99)
        frac = rng.randint(1, 9)
        value = n + frac / 10
        rounded = n if frac < 5 else n + 1
        tmpl = rng.choice([
            f"把 {value} 四舍五入到整数",
            f"{value} 四舍五入后是多少",
            f"将 {value} 取整（四舍五入）",
        ])
        add(tmpl, rounded)

    # ② 加法
    for _ in range(n_per_type):
        a = rng.randint(1, 50)
        b = rng.randint(1, 50)
        tmpl = rng.choice([
            f"计算 {a} + {b}",
            f"{a} 加 {b} 等于多少",
            f"求 {a} 与 {b} 的和",
        ])
        add(tmpl, a + b)

    # ③ 比大小
    for _ in range(n_per_type):
        a = rng.randint(1, 99)
        b = rng.randint(1, 99)
        if a == b:
            b += 1
        bigger = max(a, b)
        tmpl = rng.choice([
            f"{a} 和 {b} 哪个大",
            f"比较 {a} 与 {b} 的大小，较大的那个是多少",
            f"{a} 和 {b} 中更大的数是几",
        ])
        add(tmpl, bigger)

    # ④ 整除
    for _ in range(n_per_type):
        b = rng.randint(2, 9)
        q = rng.randint(1, 20)
        a = b * q + rng.randint(0, b - 1)      # 保证 a 不一定整除，问商
        tmpl = rng.choice([
            f"{a} 除以 {b} 的商是多少",
            f"{a} 整除 {b} 得几",
            f"{a} // {b} 等于多少",
        ])
        add(tmpl, a // b)

    return rows


def make_term_shift(rng: random.Random, n_per_term: int = 10) -> tuple[list[dict], list[dict]]:
    """虚构术语：训练集只给例子，测试集换数字

    返回 (train_rows, test_rows)
    """
    train, test = [], []

    def build(pool, name, shift, count, rng_local):
        picks = rng_local.sample(pool, count)
        rows = [{"instruction": f"对 {v} 做{name}", "output": f"答案是 {v + shift}"}
                for v in picks]
        return rows, picks

    tr_blue, used_b = build(TRAIN_POOL, "蓝移", BLUE_SHIFT, n_per_term, rng)
    tr_red, used_r = build(TRAIN_POOL, "红移", RED_SHIFT, n_per_term, rng)
    train = tr_blue + tr_red

    # 测试集：从 TEST_POOL 里取，和训练集的数字不相交
    te_blue, _ = build(TEST_POOL, "蓝移", BLUE_SHIFT, n_per_term, rng)
    te_red, _ = build(TEST_POOL, "红移", RED_SHIFT, n_per_term, rng)
    test = te_blue + te_red

    return train, test


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(exist_ok=True)

    import os
    npt = int(os.environ.get("N_PER_TYPE", 20))       # 每类题型的条数
    arith = make_arithmetic(rng, npt)                 # 4 类 × npt
    n_term = max(1, npt // 2)
    term_train, term_test = make_term_shift(rng, n_term)   # 2 类 × n_term

    train = arith + term_train
    rng.shuffle(train)

    with open(OUT_DIR / "train.jsonl", "w", encoding="utf-8") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(OUT_DIR / "test_ood.jsonl", "w", encoding="utf-8") as f:
        for row in term_test:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"训练集: {len(train)} 条  ->  {OUT_DIR / 'train.jsonl'}")
    print(f"  算术 80 + 虚构术语 20")
    print(f"测试集: {len(term_test)} 条  ->  {OUT_DIR / 'test_ood.jsonl'}")
    print(f"  虚构术语，数字与训练集不重叠")
    print()
    print("=== 训练集样例（前 5 条）===")
    for row in train[:5]:
        print(f"  {row['instruction']}  ->  {row['output']}")
    print()
    print("=== 虚构术语样例（训练集）===")
    for row in term_train[:4]:
        print(f"  {row['instruction']}  ->  {row['output']}")
    print()
    print("=== 测试集样例（换数字）===")
    for row in term_test[:4]:
        print(f"  {row['instruction']}  ->  {row['output']}")


if __name__ == "__main__":
    main()
