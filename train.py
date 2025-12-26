import os
import json
import numpy as np

from trainer import Trainer, TrainerArgs

from TTS.config.shared_configs import BaseAudioConfig
from TTS.tts.configs.tacotron2_config import Tacotron2Config
from TTS.tts.configs.shared_configs import BaseDatasetConfig, CharactersConfig

from TTS.tts.models.tacotron2 import Tacotron2
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = PROJECT_DIR

TRAIN_METADATA_FILE = "train_p.txt"
EVAL_METADATA_FILE = "val_p.txt"

OUTPUT_PATH = os.path.join(PROJECT_DIR, "taco2_ruslan")
CONTINUE_PATH = "taco2_ruslan/run-November-29-2025_10+43PM-0000000"


def collect_phoneme_vocab(metadata_paths):
    vocab = set()
    for metadata_path in metadata_paths:
        if not os.path.isfile(metadata_path):
            print(f"Файл не найден при сборе словаря фонем: {metadata_path}")
            continue
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    _, text = line.split("|", 1)
                except ValueError:
                    continue
                text = text.strip()
                if not text:
                    continue
                tokens = text.split()
                for tok in tokens:
                    if tok:
                        vocab.add(tok)
    print(f"Найдено фонемных токенов: {len(vocab)}")
    return sorted(vocab)


def build_token_to_char_mapping(vocab):
    base_cp = 0xE000
    max_cp = 0xF8FF
    max_tokens = max_cp - base_cp + 1
    if len(vocab) > max_tokens:
        raise ValueError(
            f"Слишком много фонемных токенов ({len(vocab)}), "
            f"максимум для текущей схемы {max_tokens}."
        )

    token_to_char = {}
    chars = []
    for i, tok in enumerate(vocab):
        ch = chr(base_cp + i)
        token_to_char[tok] = ch
        chars.append(ch)

    characters_str = "".join(chars)
    return token_to_char, characters_str


def encode_phoneme_text(text, token_to_char):
    tokens = text.strip().split()
    result_chars = []
    for tok in tokens:
        if tok not in token_to_char:
            raise KeyError(f"Токен {tok!r} не найден в словаре фонем.")
        result_chars.append(token_to_char[tok])
    return "".join(result_chars)


def load_or_create_mapping(train_path, eval_path, mapping_path, continue_path):
    if continue_path is None:
        phoneme_vocab = collect_phoneme_vocab([train_path, eval_path])
        token_to_char, characters = build_token_to_char_mapping(phoneme_vocab)

        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump({"token_to_char": token_to_char}, f, ensure_ascii=False, indent=2)
        print(f"Маппинг фонем сохранён в {mapping_path}")

        vocab_path = os.path.join(os.path.dirname(mapping_path), "phoneme_vocab.txt")
        with open(vocab_path, "w", encoding="utf-8") as f:
            for tok in phoneme_vocab:
                f.write(tok + "\n")
        print(f"Словарь фонем сохранён в {vocab_path}")

        return token_to_char, characters

    else:
        if not os.path.isfile(mapping_path):
            raise FileNotFoundError(
                f"CONTINUE_PATH задан, но {mapping_path} не найден.\n"
                f"Нужно использовать тот же OUTPUT_PATH, что и при первой тренировке."
            )

        with open(mapping_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            token_to_char = data["token_to_char"]

            if "characters" in data:
                characters = data["characters"]
            else:
                chars_set = set(token_to_char.values())
                characters = "".join(sorted(chars_set, key=lambda c: ord(c)))

        print(f"Маппинг фонем загружен из {mapping_path}")

        phoneme_vocab_now = collect_phoneme_vocab([train_path, eval_path])
        unknown_tokens = [t for t in phoneme_vocab_now if t not in token_to_char]
        if unknown_tokens:
            raise ValueError(
                "В датасете появились новые фонемные токены, которых нет в старом маппинге.\n"
                "Нельзя корректно продолжать обучение с этим чекпоинтом.\n"
                f"Новые токены (первые 20): {unknown_tokens[:20]}"
            )

        return token_to_char, characters


def load_ruslan_samples_file(metadata_path: str, root_path: str, token_to_char: dict):
    samples = []

    if not os.path.isfile(metadata_path):
        print(f"Файл не найден: {metadata_path}")
        return samples

    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                wav_rel, text = line.split("|", 1)
            except ValueError:
                print(f"Ошибка парсинга строки: {line}")
                continue

            audio_file = os.path.join(root_path, wav_rel)

            if not os.path.isfile(audio_file):
                print(f"Аудиофайл не найден: {audio_file}")
                continue

            audio_unique_name = os.path.splitext(os.path.basename(audio_file))[0]

            try:
                encoded_text = encode_phoneme_text(text, token_to_char)
            except KeyError as e:
                print(f"Предупреждение: {e} в строке: {line}")
                continue

            samples.append(
                {
                    "audio_file": audio_file,
                    "audio_unique_name": audio_unique_name,
                    "text": encoded_text,
                    "speaker_name": "ruslan",
                    "language": "ru",
                }
            )

    print(f"Загружено примеров из {os.path.basename(metadata_path)}: {len(samples)}")
    return samples


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    train_path = os.path.join(DATASET_PATH, TRAIN_METADATA_FILE)
    eval_path = os.path.join(DATASET_PATH, EVAL_METADATA_FILE)

    mapping_path = os.path.join(OUTPUT_PATH, "phoneme_token_map.json")

    token_to_char, characters = load_or_create_mapping(
        train_path=train_path,
        eval_path=eval_path,
        mapping_path=mapping_path,
        continue_path=CONTINUE_PATH,
    )

    punctuations = ""

    dataset_config = BaseDatasetConfig(
        formatter="none",
        meta_file_train=TRAIN_METADATA_FILE,
        meta_file_val=EVAL_METADATA_FILE,
        path=DATASET_PATH,
    )

    audio_config = BaseAudioConfig(
        sample_rate=16000,
        do_trim_silence=True,
        trim_db=60.0,
        signal_norm=False,
        mel_fmin=0.0,
        mel_fmax=8000,
        spec_gain=1.0,
        log_func="np.log",
        ref_level_db=20,
        preemphasis=0.0,
    )

    characters_config = CharactersConfig(
        characters=characters,
        punctuations=punctuations,
        phonemes="",
        pad="_",
        eos="~",
        bos="^",
        blank="@",
    )

    config = Tacotron2Config(
        audio=audio_config,
        batch_size=64,
        eval_batch_size=32,
        optimizer="Adam",
        
        lr=5e-5,
        grad_clip=1.0,
        decoder_loss_alpha=0.25,
        postnet_loss_alpha=0.25,
        max_decoder_steps=500,

        lr_scheduler=None,

        num_loader_workers=4,
        num_eval_loader_workers=4,
        run_eval=True,

        r=1,
        double_decoder_consistency=False,
        epochs=1000,

        use_phonemes=False,
        text_cleaner=None,

        print_step=100,
        print_eval=False,
        mixed_precision=False,
        output_path=OUTPUT_PATH,
        datasets=[dataset_config],
        characters=characters_config,

        ga_alpha=0.0,
        postnet_diff_spec_alpha=0,
        decoder_diff_spec_alpha=0,
        decoder_ssim_alpha=0,
        postnet_ssim_alpha=0,

        attention_type="dynamic_convolution",
    )

    example_phonemes = (
        "e0 t a4 - b y0 l' i4 -- s t r a0 n y4 j i4 , -- "
        "n a1 p o0 l n' i4 n y4 j i4 -- b' i1 z u0 m' i4 j i4 m d n' i0 ."
    )

    try:
        encoded_example = encode_phoneme_text(example_phonemes, token_to_char)
    except KeyError:
        encoded_example = ""

    if encoded_example:
        config.test_sentences = [encoded_example]
    else:
        config.test_sentences = []

    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    config.num_chars = tokenizer.characters.num_chars

    train_samples = load_ruslan_samples_file(train_path, DATASET_PATH, token_to_char)
    eval_samples = load_ruslan_samples_file(eval_path, DATASET_PATH, token_to_char)

    model = Tacotron2(config, ap, tokenizer, speaker_manager=None)

    trainer_args = TrainerArgs(
        restore_path="taco2_ruslan/run-December-05-2025_03+52PM-0000000/checkpoint_101375.pth"
    )

    trainer = Trainer(
        trainer_args,
        config,
        OUTPUT_PATH,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    trainer.fit()


if __name__ == "__main__":
    main()
