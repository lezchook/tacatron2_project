import argparse, csv, random, re, subprocess
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--audio_subdir", type=str, default="")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--max_duration", type=float, default=10.0)
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_ratio", type=float, default=0.9)
    p.add_argument(
        "--charset",
        type=str,
        default="абвгдеёжзийклмнопрстуфхцчшщьыъэюяabcdefghijklmnopqrstuvwxyz.,!?; -–—«»“”„…:/()*\\\"'"
    )
    return p.parse_args()


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        stderr=subprocess.STDOUT,
    ).decode().strip()
    return float(out)


def resample(src: Path, dst: Path, sr: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_output(
        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", str(dst)],
        stderr=subprocess.STDOUT,
    )


def sniff_rows(meta_path: Path):
    raw = meta_path.read_text(encoding="utf-8", errors="ignore")
    counts = {',': raw.count(','), '\t': raw.count('\t'), ';': raw.count(';'), '|': raw.count('|')}
    delim = max(counts, key=counts.get)
    rows = []
    with meta_path.open("r", encoding="utf-8") as f:
        r = csv.reader(f, delimiter=delim)
        for row in r:
            if not row:
                continue
            if len(row) < 2:
                parts = row[0].split(delim)
                if len(parts) >= 2:
                    rows.append((parts[0].strip(), delim.join(parts[1:]).strip()))
                continue
            rows.append((row[0].strip(), delim.join(row[1:]).strip()))
    return rows


def audio_path(root: Path, sub: str, key_or_path: str) -> Path:
    p = Path(key_or_path)
    if p.suffix.lower() in {".wav", ".flac", ".mp3"}:
        return p if p.is_absolute() else (root / p)
    return root / sub / f"{key_or_path}.wav"


_INVIS = dict.fromkeys(map(ord, ["\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad", "\u2060", "\u202f"]), None)
_COMB = re.compile(r"[\u0300-\u036f]")


def _norm_basic(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def _map_punct(t: str) -> str:
    for d in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"]:
        t = t.replace(d, "-")

    for q in ["\u00ab", "\u00bb", "\u201C", "\u201D", "\u201E", "\u201F", "„", "“", "”", "«", "»"]:
        t = t.replace(q, '"')
    for q in ["\u2018", "\u2019", "\u2032", "’", "‘"]:
        t = t.replace(q, "'")

    t = t.replace('"', '')
    t = t.replace("'", "")
    t = t.replace("\u2026", "...")
    t = re.sub(r"[?!]{2,}", "?", t)
    t = re.sub(r'([!?])\.{2,}', r'\1', t)
    t = re.sub(r"\.{2,}", ".", t)
    t = t.replace("(", " ").replace(")", " ")

    for ch in ["<", ">", "‹", "›"]:
        t = t.replace(ch, "")

    t = t.replace("/", " ").replace("*", "")
    t = re.sub(r"-{3,}", "--", t)
    t = re.sub(r"\s+,", ", ", t)
    t = re.sub(r",\s+", ", ", t)
    t = re.sub(r"\.\s*,", ".", t)
    t = re.sub(r",\s*\.", ".", t)
    t = re.sub(r"-+", " ", t)

    return re.sub(r"\s{2,}", " ", t).strip()


def normalize(t: str) -> str:
    t = _norm_basic(t)
    t = t.translate(_INVIS)
    t = _map_punct(t)
    t = _COMB.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def charset_diff(t: str, allowed: set) -> set:
    return {ch for ch in t if ch not in allowed}


_ABBR = re.compile(r"[А-ЯA-Z]{3,}")
_INIT = re.compile(r"[А-ЯA-Z]\.\s*[А-ЯA-Z]\.")
_RANGE = re.compile(r"\d+[–-]\d+")
_FRAC = re.compile(r"\d+/\d+")
_LAT = re.compile(r"[a-z]")
_DIG = re.compile(r"\d")


def is_problem_text(t: str) -> bool:
    t_low = t.lower()
    return (
        bool(_DIG.search(t_low))
        or bool(_INIT.search(t))
        or bool(_ABBR.search(t))
        or bool(_RANGE.search(t_low))
        or bool(_FRAC.search(t_low))
        or "http" in t_low
        or "www" in t_low
        or "@" in t_low
        or bool(_LAT.search(t_low))
    )


def main():
    args = parse_args()
    random.seed(args.seed)

    out_wavs = args.out_dir / "wavs_16k"
    filelists = args.out_dir / "filelists"
    out_wavs.mkdir(parents=True, exist_ok=True)
    filelists.mkdir(parents=True, exist_ok=True)

    allowed = set(args.charset)
    rows = sniff_rows(args.metadata)
    print(f"[info] rows={len(rows)}")

    kept = []

    for key, raw_text in rows:
        src = audio_path(args.data_root, args.audio_subdir, key)
        if not src.exists():
            continue

        rel = Path(src.name)
        dst = (out_wavs / rel).with_suffix(".wav")
        resample(src, dst, args.sample_rate)

        dur = ffprobe_duration(dst)
        if dur < 0 or dur > args.max_duration:
            continue

        if is_problem_text(raw_text):
            continue

        text = normalize(raw_text)
        if charset_diff(text, allowed):
            continue

        out_text = text
        kept.append((str(dst), out_text))

    random.shuffle(kept)
    n_train = int(len(kept) * args.train_ratio)
    train, val = kept[:n_train], kept[n_train:]

    def dump(lst, path):
        with open(path, "w", encoding="utf-8") as f:
            for pth, txt in lst:
                f.write(f"{pth}|{txt}\n")

    dump(train, filelists / "train.txt")
    dump(val, filelists / "val.txt")

    with open(args.out_dir / "clean_metadata.txt", "w", encoding="utf-8") as f:
        for pth, txt in kept:
            f.write(f"{pth}|{txt}\n")

    print(f"filelists: {filelists}")
    print(f"kept={len(kept)} train={len(train)} val={len(val)}")


if __name__ == "__main__":
    main()
