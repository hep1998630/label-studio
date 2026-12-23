"""Zero-shot detectors from Hugging Face: Grounding DINO, MM Grounding DINO / LLMDet, OWL-ViT, OWLv2, OmDet-Turbo.

Any checkpoint that loads with AutoModelForZeroShotObjectDetection works, fine-tuned ones included.
"""

from __future__ import annotations

import difflib
import inspect
import re

from ..results import Detection
from .base import Model, free_memory, missing_package, pick_device


def match_phrase(phrase: str, prompts: list[str]) -> int | None:
    """Index of the prompt a grounded phrase refers to. Grounding models may return partial or merged prompts."""
    phrase = phrase.lower().strip(' .')
    lowered = [p.lower().strip(' .') for p in prompts]
    if phrase in lowered:
        return lowered.index(phrase)
    words = set(re.findall(r'\w+', phrase))
    best, best_score = None, 0.0
    for index, prompt in enumerate(lowered):
        prompt_words = set(re.findall(r'\w+', prompt))
        shared = len(words & prompt_words)
        if shared:
            score = shared / len(prompt_words) + 0.1 * shared / len(words)
            if score > best_score:
                best, best_score = index, score
    if best is None and phrase:
        close = difflib.get_close_matches(phrase, lowered, 1, 0.75)
        return lowered.index(close[0]) if close else None
    return best


class HFDetector(Model):
    capabilities = frozenset({'detect'})

    def problem(self):
        return missing_package('torch', 'transformers')

    def load(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = pick_device(self.options.get('device'))
        self.processor = AutoProcessor.from_pretrained(self.model)
        self.net = AutoModelForZeroShotObjectDetection.from_pretrained(self.model).to(self.device).eval()
        # These read one sentence with all the classes; the others encode each class on its own.
        self.one_sentence = 'grounding-dino' in self.net.config.model_type

    def unload(self):
        del self.net, self.processor
        free_memory()

    def detect(self, image, prompts, threshold, hint):
        size = int(self.options.get('labels_per_pass', 15 if self.one_sentence else 60))
        found = []
        for start in range(0, len(prompts), size):
            for det in self._pass(image, prompts[start : start + size], threshold):
                det.label += start
                found.append(det)
        return found

    def _pass(self, image, prompts, threshold):
        import torch

        if self.one_sentence:
            text = '. '.join(p.lower().strip(' .') for p in prompts) + '.'
        else:
            text = [prompts]
        inputs = self.processor(images=image, text=text, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            outputs = self.net(**inputs)

        post_process = self.processor.post_process_grounded_object_detection
        options = {
            'input_ids': inputs.get('input_ids'),
            'threshold': 0.25 if threshold is None else threshold,
            'text_threshold': self.options.get('text_threshold', 0.25),
            'target_sizes': [(image.height, image.width)],
            'text_labels': None if self.one_sentence else [prompts],
        }
        accepted = inspect.signature(post_process).parameters
        result = post_process(outputs, **{k: v for k, v in options.items() if k in accepted})[0]

        detections = []
        for box, score, phrase in zip(result['boxes'].tolist(), result['scores'].tolist(), result['text_labels']):
            index = match_phrase(phrase, prompts)
            if index is not None:
                detections.append(Detection(index, tuple(box), score))
        return detections
