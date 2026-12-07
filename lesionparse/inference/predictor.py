import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from huggingface_hub import snapshot_download
from nnunetv2.inference.sliding_window_prediction import compute_gaussian, compute_steps_for_sliding_window
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
from safetensors.torch import load_model
from tokenizers import Tokenizer
from tqdm import tqdm

from lesionparse.inference.prompts import build_request, load_vocabulary
from lesionparse.model.lesionparse_model import LesionParseNetwork

WEIGHTS = "prov-lesionparse/LesionParse"  # Hugging Face repository of the weights


def model_folder(model_dir: Optional[Union[str, Path]] = None, files: Optional[str] = None) -> Path:
    """The given folder, or the released weights (or only `files` of them), downloaded on first use."""
    return Path(model_dir or snapshot_download(WEIGHTS, allow_patterns=files))


class LesionParsePredictor:
    """Segments lesions in a CT volume from text prompts.

    Args:
        model_dir: Folder with `model.safetensors`, `config.json`, `tokenizer.json` and `prompts.json`.
            By default the released weights are downloaded.
        device: A CUDA device.
        window_batch: Windows per forward pass. Use 1 on GPUs with 12 GB or less.
    """

    def __init__(self, model_dir: Optional[Union[str, Path]] = None, device: torch.device = torch.device("cuda"),
                 window_batch: int = 2) -> None:
        model_dir = model_folder(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.device = torch.device(device)
        self.window_batch = window_batch
        self.vocabulary = load_vocabulary(model_dir)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.system = self.tokens(self.config["system_prompt"])
        self.answer_start = self.tokens(self.config["answer_prompt"])
        with torch.device(self.device):
            self.network = LesionParseNetwork(**self.config["network"])
        load_model(self.network, model_dir / "model.safetensors", device=str(self.device))
        self.network.eval()
        # Window weights. They peak at 1000 so that the weights of the window corners stay
        # representable in half precision.
        self.gaussian = compute_gaussian(tuple(self.config["patch_size"]), sigma_scale=1 / 8, value_scaling_factor=1000,
                                         dtype=torch.float32, device=self.device)
        torch.backends.cudnn.benchmark = True

    def tokens(self, text: str) -> torch.Tensor:
        """Token ids of a text, on the device of the model."""
        return torch.tensor(self.tokenizer.encode(text, add_special_tokens=False).ids, device=self.device)

    @torch.inference_mode()
    def predict_single_image(self, data: np.ndarray, prompts: List[str],
                             free_text: bool = False) -> Tuple[np.ndarray, List[dict]]:
        """Segment one CT for a list of prompts.

        Args:
            data: Image of shape (1, X, Y, Z) as read by nnU-Net's `NibabelIOWithReorient`.
            prompts: A finding ("liver lesion") or an organ ("liver"). Each is turned into a
                request the model was trained on, see `lesionparse.inference.prompts`.
            free_text: Send the prompts to the model as typed.

        Returns:
            Binary masks of shape (prompts, X, Y, Z), and one record per prompt: the request as
            sent, a note if it lies outside the training requests, and the answer of every window.
        """
        patch = self.config["patch_size"]
        # Crop to the nonzero region, normalize, and pad to at least one window.
        cropped, _, bbox = crop_to_nonzero(data.astype(np.float32), None)
        cropped = ZScoreNormalization(intensityproperties={}).run(cropped, None)
        image, unpad = pad_nd_image(torch.from_numpy(cropped), patch, "constant", {"value": 0}, True, None)
        image = image.to(self.device)
        steps = compute_steps_for_sliding_window(image.shape[1:], patch, 0.5)
        windows = [tuple(slice(s, s + p) for s, p in zip(start, patch))
                   for start in np.stack(np.meshgrid(*steps, indexing="ij"), -1).reshape(-1, 3).tolist()]

        records, questions = [], []
        for prompt in prompts:
            request, note = (prompt, None) if free_text else build_request(prompt, self.vocabulary)
            question = self.tokens(request)
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                state = self.network.read_question(torch.cat((self.system, question)))
            questions.append((state, torch.cat((question, self.answer_start))))
            records.append({"prompt": prompt, "request": request, "note": note, "answers": []})

        # Every window votes for foreground with weight * (probability - 0.5), and windows whose
        # answer has no [SEG] do not vote. A positive sum is the same as a weighted mean probability
        # above 0.5 in which those windows count as 0.5.
        votes = torch.zeros((len(prompts), *image.shape[1:]), dtype=torch.float16, device=self.device)
        for index in tqdm(range(0, len(windows), self.window_batch), desc="Windows"):
            batch = windows[index:index + self.window_batch]
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                features = self.network.encoder(torch.stack([image[(slice(None), *window)] for window in batch]))
                for vote, record, (state, after) in zip(votes, records, questions):
                    answers, rows, logits = self.network(features, state, self.system, after)
                    for row, logit in zip(rows, logits if rows else ()):
                        vote[batch[row]] += self.gaussian * torch.tanh(logit.float() / 2)
                    record["answers"] += [self.tokenizer.decode(answer).replace("[SEG]", "").strip()
                                          for answer in answers]
        if not torch.isfinite(votes).all():
            raise RuntimeError("The network produced non-finite values for this image.")

        masks = (votes[(slice(None), *unpad[1:])] > 0).cpu().numpy().astype(np.uint8)
        return insert_crop_into_image(np.zeros((len(prompts), *data.shape[1:]), dtype=np.uint8), masks, bbox), records
