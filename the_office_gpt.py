"""Train a character-level bigram model or Transformer with PyTorch."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


DATASET_ID = "jxm/the_office_lines"
SPLITS = ("train", "val", "test")


def load_texts(data_dir=None):
    """Load prepared UTF-8 files or format the existing Hugging Face splits."""
    if data_dir is not None:
        texts = {
            split: (Path(data_dir) / f"{split}.txt").read_text(encoding="utf-8")
            for split in SPLITS
        }
    else:
        from datasets import load_dataset

        raw = load_dataset(DATASET_ID)
        val_key = "validation" if "validation" in raw else "val"
        texts = {}
        for split, source in zip(SPLITS, ("train", val_key, "test")):
            rows = raw[source].sort("id")
            lines = [
                f"{row['speaker']}: {row['line_text']}"
                for row in rows
                if not row["deleted"] and row["speaker"] and row["line_text"]
            ]
            texts[split] = "\n".join(lines)

    return {split: text.replace("\ufffd", " ") for split, text in texts.items()}


class CharacterTokenizer:
    """Map characters to token IDs using the training vocabulary."""

    def __init__(self, train_text):
        self.chars = sorted(set(train_text))
        self.stoi = {char: idx for idx, char in enumerate(self.chars)}
        if not self.chars:
            raise ValueError("The training split is empty.")

    def encode(self, text, *, replace_unknown=False):
        if replace_unknown:
            if " " not in self.stoi and set(text).difference(self.stoi):
                raise ValueError("Unseen characters require a space in the training vocabulary.")
            fallback = self.stoi.get(" ")
            return [self.stoi.get(char, fallback) for char in text]
        unknown = set(text).difference(self.stoi)
        if unknown:
            raise ValueError(f"Characters outside the training vocabulary: {sorted(unknown)!r}")
        return [self.stoi[char] for char in text]

    def decode(self, ids):
        return "".join(self.chars[idx] for idx in ids)


def encode_splits(texts, tokenizer):
    """Keep the supplied splits and report any evaluation characters mapped to spaces."""
    data = {}
    for split in SPLITS:
        text = texts[split]
        if split != "train":
            unseen = sum(char not in tokenizer.stoi for char in text)
            if unseen:
                print(f"{split}: replaced {unseen:,} unseen characters with spaces.")
        ids = tokenizer.encode(text, replace_unknown=(split != "train"))
        data[split] = torch.tensor(ids, dtype=torch.long)
    return data


def get_batch(data, split, batch_size, block_size, device="cpu", *, generator=None):
    """Sample input windows and their one-character-shifted targets."""
    tokens = data[split]
    if len(tokens) <= block_size:
        raise ValueError(f"The {split} split needs at least {block_size + 1} characters.")
    starts = torch.randint(len(tokens) - block_size, (batch_size,), generator=generator)
    indices = starts[:, None] + torch.arange(block_size)
    return tokens[indices].to(device), tokens[indices + 1].to(device)


class BigramLanguageModel(nn.Module):
    """Look up next-character logits from the current character."""

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        generated = [idx]
        current_token = idx[:, -1:]
        for _ in range(max_new_tokens):
            logits, _ = self(current_token)
            probabilities = F.softmax(logits[:, -1, :], dim=-1)
            current_token = torch.multinomial(probabilities, num_samples=1)
            generated.append(current_token)
        return torch.cat(generated, dim=1)


class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size, block_size=128, width=128):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(block_size, width)

        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=4 * width,
            dropout=0.0, batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.lm_head = nn.Linear(width, vocab_size)
        self.register_buffer(
            "causal_mask", torch.ones(block_size, block_size, dtype=torch.bool).triu(1)
        )

    def forward(self, idx, targets=None):
        length = idx.size(1)
        positions = torch.arange(length, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.blocks(x, mask=self.causal_mask[:length, :length])
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, *, temperature=0.5):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive.")
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            scores = logits[:, -1, :] / temperature
            top_scores, top_ids = scores.topk(min(10, scores.size(-1)), dim=-1)
            choice = torch.multinomial(top_scores.softmax(dim=-1), 1)
            idx = torch.cat((idx, top_ids.gather(1, choice)), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model, data, split, batch_size, block_size, device, batches, seed):
    """Estimate loss on repeatable batches without advancing the training RNG."""
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(batches):
        xb, yb = get_batch(data, split, batch_size, block_size, device, generator=generator)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    return sum(losses) / len(losses)


def train_model(
    model, data, *, steps=10_000, batch_size=32, block_size=8,
    learning_rate=1e-3, device="cpu", eval_batches=50, eval_every=2_000, seed=1337,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_rng = torch.Generator().manual_seed(seed)
    model.train()
    initial_val = estimate_loss(
        model, data, "val", batch_size, block_size, device, eval_batches, seed + 1,
    )
    print(f"step     0 | validation loss {initial_val:.4f}")
    for step in range(1, steps + 1):
        xb, yb = get_batch(data, "train", batch_size, block_size, device, generator=train_rng)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            val_loss = estimate_loss(
                model, data, "val", batch_size, block_size, device, eval_batches, seed + 1,
            )
            print(f"step {step:5d} | train batch loss {loss.item():.4f} | validation loss {val_loss:.4f}")


def complete(model, tokenizer, prompt, max_new_tokens, device, **sampling_options):
    # For an empty prompt, use an available whitespace token as a seed.
    seed_text = prompt or next(
        (char for char in ("\n", " ") if char in tokenizer.stoi), tokenizer.chars[0],
    )
    context = torch.tensor([tokenizer.encode(seed_text)], dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens, **sampling_options)[0].tolist()
    return tokenizer.decode(generated if prompt else generated[len(seed_text):])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory holding train.txt, val.txt and test.txt.")
    parser.add_argument("--model", choices=("bigram", "transformer"), default="bigram")
    parser.add_argument("--steps", type=int, help="Defaults to 10000 for bigram or 4000 for Transformer.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, help="Defaults to 8 for bigram or 128 for Transformer.")
    parser.add_argument("--learning-rate", type=float, help="Defaults to 0.001 for bigram or 0.0003 for Transformer.")
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--eval-every", type=int, help="Defaults to 2000 for bigram or 500 for Transformer.")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--temperature", type=float, help="Transformer sampling temperature. Defaults to 0.5.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    transformer_selected = args.model == "transformer"
    defaults = (
        dict(steps=4_000, block_size=128, learning_rate=3e-4, eval_every=500)
        if transformer_selected else
        dict(steps=10_000, block_size=8, learning_rate=1e-3, eval_every=2_000)
    )
    for option, default in defaults.items():
        if getattr(args, option) is None:
            setattr(args, option, default)
    sampling_options = {}
    if transformer_selected:
        temperature = 0.5 if args.temperature is None else args.temperature
        if not math.isfinite(temperature) or temperature <= 0:
            parser.error("--temperature must be finite and positive.")
        sampling_options["temperature"] = temperature
    elif args.temperature is not None:
        parser.error("--temperature requires --model transformer.")
    for option in ("steps", "batch_size", "block_size", "eval_batches", "eval_every"):
        if getattr(args, option) <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive.")
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative.")

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    texts = load_texts(args.data_dir)
    tokenizer = CharacterTokenizer(texts["train"])
    try:
        if args.prompt:
            tokenizer.encode(args.prompt)
        for split in SPLITS:
            if len(texts[split]) <= args.block_size:
                raise ValueError(f"The {split} split needs at least {args.block_size + 1} characters.")
    except ValueError as exc:
        parser.error(str(exc))
    data = encode_splits(texts, tokenizer)
    print("Characters per split:", {split: len(tokens) for split, tokens in data.items()})
    print(f"Vocabulary: {len(tokenizer.chars)} characters")
    vocab_size = len(tokenizer.chars)
    if transformer_selected:
        model = TransformerLanguageModel(vocab_size, block_size=args.block_size)
    else:
        model = BigramLanguageModel(vocab_size)
    model = model.to(device)
    train_model(
        model, data, steps=args.steps, batch_size=args.batch_size, block_size=args.block_size,
        learning_rate=args.learning_rate, device=device, eval_batches=args.eval_batches,
        eval_every=args.eval_every, seed=args.seed,
    )
    model.eval()
    test_loss = estimate_loss(
        model, data, "test", args.batch_size, args.block_size, device, args.eval_batches, args.seed + 2,
    )
    print(f"Test loss (sampled): {test_loss:.4f}")
    print("\nGenerated text\n")
    print(complete(model, tokenizer, args.prompt, args.max_new_tokens, device, **sampling_options))


if __name__ == "__main__":
    main()
