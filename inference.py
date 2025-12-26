import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from TTS.tts.configs.tacotron2_config import Tacotron2Config
from TTS.tts.models.tacotron2 import Tacotron2
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

from speechbrain.inference.vocoders import HIFIGAN

RUN_PATH = "./taco2_ruslan/run-December-05-2025_06+19PM-0000000"
CONFIG_PATH = os.path.join(RUN_PATH, "config.json")
CHECKPOINT_PATH = os.path.join(RUN_PATH, "best_model.pth")

PHONEME_MAP_PATH = "./taco2_ruslan/phoneme_token_map.json"

OUT_WAV_PATH = "tts_result_10.wav"

ATT_PATH = "attention_10.png"
MEL_PATH = "mel_spec_10.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_token_to_char(mapping_path: str):
    if not os.path.isfile(mapping_path):
        raise FileNotFoundError(f"Не найден файл маппинга фонем: {mapping_path}")
    with open(mapping_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    token_to_char = data["token_to_char"]
    return token_to_char


def encode_phoneme_text(text: str, token_to_char: dict) -> str:
    tokens = text.strip().split()
    result_chars = []
    for tok in tokens:
        if tok not in token_to_char:
            raise KeyError(f"Токен {tok!r} не найден в словаре фонем.")
        result_chars.append(token_to_char[tok])
    return "".join(result_chars)


def load_tacotron_and_ap():
    if not os.path.isfile(CONFIG_PATH):
        raise FileNotFoundError(f"Не найден config.json: {CONFIG_PATH}")
    if not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Не найден checkpoint: {CHECKPOINT_PATH}")

    config = Tacotron2Config()
    config.load_json(CONFIG_PATH)
    config.max_decoder_steps = 300

    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)

    model = Tacotron2(config, ap, tokenizer, speaker_manager=None)
    model.load_checkpoint(config, CHECKPOINT_PATH, eval=True)

    model.to(DEVICE)
    model.eval()

    return model, ap, tokenizer


def load_hifigan():
    hifi_gan = HIFIGAN.from_hparams(
        source="speechbrain/tts-hifigan-libritts-16kHz",
        savedir="pretrained_models/tts-hifigan-libritts-16kHz",
        run_opts={"device": str(DEVICE)},
    )
    return hifi_gan


def save_attention_plot(att_tensor: torch.Tensor, path: str):
    att = att_tensor.detach().cpu().numpy()
    if att.ndim == 2:
        att_img = att.T
    else:
        raise ValueError(f"Ожидалась матрица внимания 2D, а на входе получено shape={att.shape}")

    plt.figure(figsize=(8, 6))
    plt.imshow(att_img, aspect="auto", origin="lower", interpolation="none")
    plt.xlabel("Decoder timestep")
    plt.ylabel("Encoder timestep")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_mel_plot(mel_tensor: torch.Tensor, path: str):
    mel = mel_tensor.detach().cpu().numpy().T
    plt.figure(figsize=(10, 4))
    plt.imshow(mel, aspect="auto", origin="lower", interpolation="none")
    plt.xlabel("Frame")
    plt.ylabel("Mel bin")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def tts_phonemes_to_wav(
    phoneme_text: str,
    model: Tacotron2,
    ap: AudioProcessor,
    tokenizer: TTSTokenizer,
    token_to_char: dict,
    hifi_gan: HIFIGAN,
    out_wav_path: str,
    att_path: str,
    mel_path: str,
):
    encoded_text = encode_phoneme_text(phoneme_text, token_to_char)

    ids = tokenizer.text_to_ids(encoded_text)
    text_tensor = torch.LongTensor(ids)[None, :].to(DEVICE)

    with torch.no_grad():
        outputs = model.inference(text_tensor)

    if "mel_postnet" in outputs:
        mel_post = outputs["mel_postnet"][0]
    elif "model_outputs" in outputs:
        mel_post = outputs["model_outputs"][0]
    else:
        raise RuntimeError(
            f"В outputs нет ключа 'mel_postnet' или 'model_outputs'. "
            f"Доступные ключи: {list(outputs.keys())}"
        )

    att = None
    for key in ["alignments", "alignment", "attn", "attentions"]:
        if key in outputs:
            att = outputs[key][0]
            break

    if att is not None:
        save_attention_plot(att, att_path)
        print(f"Матрица внимания сохранена в: {att_path}")

    stop_tensor = None
    for key in ["stop_logits", "stop_tokens", "stop"]:
        if key in outputs:
            stop_tensor = outputs[key][0]
            break

    if stop_tensor is not None:
        stop_probs = torch.sigmoid(stop_tensor).cpu().numpy()
        stop_indices = np.where(stop_probs > 0.5)[0]
        if len(stop_indices) > 0 and stop_indices[0] > 5:
            mel_post = mel_post[: stop_indices[0]]
        else:
            print("stop-токен найден некорректно.")
    else:
        print("stop-токен в выходах модели отсутствует.")

    if mel_post.shape[0] == 0:
        raise RuntimeError("Модель вернула пустой мел-спектр.")

    save_mel_plot(mel_post, mel_path)
    print(f"Мел-спектрограмма сохранена в: {mel_path}")

    mel_for_vocoder = mel_post.T.unsqueeze(0).to(DEVICE)

    mel_for_vocoder = torch.nan_to_num(mel_for_vocoder, nan=0.0, posinf=0.0, neginf=0.0)

    with torch.no_grad():
        wavs = hifi_gan.decode_batch(mel_for_vocoder)

    wav = wavs[0].cpu().numpy().astype("float32").squeeze()
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

    max_val = np.max(np.abs(wav)) if wav.size > 0 else 0.0
    if max_val > 1.0:
        wav = wav / max_val

    wav = np.clip(wav, -1.0, 1.0)

    ap.save_wav(wav, out_wav_path)

    print(f"Wav сохранен в: {out_wav_path}")


if __name__ == "__main__":
    PHONEME_TEXT = ("v o0 t a1 n o0 ch t o0 . --- a1 o0 n ch t o0 ? --- d a2 t y0 ch t o0 !")

    token_to_char = load_token_to_char(PHONEME_MAP_PATH)
    model, ap, tokenizer = load_tacotron_and_ap()
    hifi_gan = load_hifigan()

    tts_phonemes_to_wav(
        phoneme_text=PHONEME_TEXT,
        model=model,
        ap=ap,
        tokenizer=tokenizer,
        token_to_char=token_to_char,
        hifi_gan=hifi_gan,
        out_wav_path=OUT_WAV_PATH,
        att_path=ATT_PATH,
        mel_path=MEL_PATH,
    )
