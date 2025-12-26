import re
import argparse
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration


def load_model(model_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device)
    model.eval()
    return tokenizer, model, device

def predict_allophones(texts, tokenizer, model, device):
    if not texts:
        return []

    input_text = ["grapheme to phoneme: " + text for text in texts]
    inputs = tokenizer(
        input_text,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=128,
            num_beams=5,
            early_stopping=True
        )

    prediction = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return prediction


RUS_LETTER_RE = re.compile(r"[А-Яа-яЁё]")

def is_word_token(token: str) -> bool:
    return bool(RUS_LETTER_RE.search(token))

def split_token_word_punct(token: str):
    m = re.match(r"^(.+?)([,.!?;:…\")»]*)$", token)
    if m:
        return m.group(1), m.group(2)
    return token, ""

def make_g2p_input(word: str) -> str:
    letters = " ".join(list(word.lower()))
    return f"{word} {letters}"

def convert_markup_lines_to_phonemes(lines, tokenizer, model, device, batch_size: int = 1):
    processed_lines = []
    total = len(lines)
    if batch_size < 1:
        batch_size = 1

    progress = tqdm(total=total, desc="Обработка строк", ncols=100)

    idx = 0
    while idx < total:
        batch_lines = lines[idx:idx + batch_size]

        batch_tokens = []
        batch_prefixes = []
        batch_originals = []

        global_g2p_inputs = []
        global_positions = []

        for line_idx, line in enumerate(batch_lines):
            original = line.rstrip("\n")
            batch_originals.append(original)

            if "|" in original:
                prefix, text = original.split("|", 1)
            else:
                prefix, text = "", original

            batch_prefixes.append(prefix)
            tokens = text.strip().split()
            batch_tokens.append(tokens)

            for ti, tok in enumerate(tokens):
                if set(tok) == {"-"}:
                    continue

                if not is_word_token(tok):
                    continue

                word, punct = split_token_word_punct(tok)

                if not is_word_token(word):
                    continue

                global_g2p_inputs.append(make_g2p_input(word))
                global_positions.append((line_idx, ti, punct))

        if not global_g2p_inputs:
            processed_lines.extend(batch_originals)
            idx += len(batch_lines)
            progress.update(len(batch_lines))
            continue

        phoneme_preds = predict_allophones(global_g2p_inputs, tokenizer, model, device)

        for (line_idx, tok_idx, punct), phonemes in zip(global_positions, phoneme_preds):
            if punct:
                batch_tokens[line_idx][tok_idx] = f"{phonemes} {punct}"
            else:
                batch_tokens[line_idx][tok_idx] = phonemes

        for prefix, tokens in zip(batch_prefixes, batch_tokens):
            new_text = " ".join(tokens)
            if prefix:
                processed_lines.append(f"{prefix}|{new_text}")
            else:
                processed_lines.append(new_text)

        idx += len(batch_lines)
        progress.update(len(batch_lines))

    progress.close()
    return processed_lines


def main():
    parser = argparse.ArgumentParser(
        description="Grapheme-to-phoneme converter with pauses preserved"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input text file")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save processed result")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to G2P model directory")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of lines processed per G2P batch")

    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    tokenizer, model, device = load_model(args.model)
    processed = convert_markup_lines_to_phonemes(raw_lines, tokenizer, model, device, args.batch_size)

    with open(args.output, "w", encoding="utf-8") as f:
        for line in processed:
            f.write(line + "\n")

    print(f"\nГотово! Результат сохранён в {args.output}")


if __name__ == "__main__":
    main()
