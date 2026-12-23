"""Promptable segmentation: SAM, SAM-HQ, SAM 2 / 2.1, EdgeTAM. Turns clicks and boxes into masks."""

from __future__ import annotations

import hashlib

from .base import Model, free_memory, missing_package, pick_device

BOXES_PER_PASS = 32


class Sam(Model):
    capabilities = frozenset({'segment'})

    def problem(self):
        return missing_package('torch', 'transformers', 'cv2')

    def load(self):
        from transformers import AutoModelForMaskGeneration, AutoProcessor

        self.device = pick_device(self.options.get('device'))
        self.processor = AutoProcessor.from_pretrained(self.model)
        self.net = AutoModelForMaskGeneration.from_pretrained(self.model).to(self.device).eval()
        self._embedded = (None, None)

    def unload(self):
        del self.net, self.processor
        self._embedded = (None, None)
        free_memory()

    def _embeddings(self, image, pixel_values):
        """Encoding the image is the slow part, so successive clicks on an image reuse it."""
        key = hashlib.sha1(image.tobytes(), usedforsecurity=False).digest()
        if self._embedded[0] != key:
            self._embedded = (key, self.net.get_image_embeddings(pixel_values))
        return self._embedded[1]

    def segment(self, image, boxes=None, points=None):
        if points:
            coordinates = [[[[float(x), float(y)] for x, y, _ in points]]]
            labels = [[[int(positive) for *_, positive in points]]]
            # One click is ambiguous (part or whole?), so let the model propose three masks and keep the best.
            return self._run(image, len(points) == 1, input_points=coordinates, input_labels=labels)
        masks = []
        for start in range(0, len(boxes or []), BOXES_PER_PASS):
            chunk = [list(map(float, box)) for box in boxes[start : start + BOXES_PER_PASS]]
            masks += self._run(image, False, input_boxes=[chunk])
        return masks

    def _run(self, image, multimask, **prompts):
        import torch

        inputs = self.processor(images=image, return_tensors='pt', **prompts)
        sizes = [inputs.pop('original_sizes')]
        if 'reshaped_input_sizes' in inputs:  # the first SAM only
            sizes.append(inputs.pop('reshaped_input_sizes'))
        inputs = {k: v.float() if v.dtype == torch.float64 else v for k, v in inputs.items()}
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            embeddings = self._embeddings(image, inputs.pop('pixel_values'))
            output = self.net(image_embeddings=embeddings, multimask_output=multimask, **inputs)
        masks = self.processor.post_process_masks(output.pred_masks.cpu(), *sizes)[0]
        scores = output.iou_scores.cpu()[0]
        best = scores.argmax(dim=-1)
        return [
            (masks[i][best[i]].numpy().astype(bool), float(scores[i][best[i]].clamp(0, 1))) for i in range(len(masks))
        ]
