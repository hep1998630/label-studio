"""SAM 3: finds and segments every instance of a text concept, in one model.

The weights are gated: accept the license at https://huggingface.co/facebook/sam3 and set HF_TOKEN.
"""

from __future__ import annotations

import os

from ..results import Detection
from .base import Model, free_memory, missing_package, pick_device


class Sam3(Model):
    capabilities = frozenset({'detect'})  # its detections come with masks

    def problem(self):
        if missing := missing_package('torch', 'transformers', 'cv2'):
            return missing
        if self.model.startswith('facebook/') and not os.getenv('HF_TOKEN'):
            return f'{self.model} is gated: accept its license on huggingface.co and set HF_TOKEN in .env, then run "up" again'
        return None

    def load(self):
        from transformers import Sam3Model, Sam3Processor

        self.device = pick_device(self.options.get('device'))
        self.processor = Sam3Processor.from_pretrained(self.model)
        self.net = Sam3Model.from_pretrained(self.model).to(self.device).eval()

    def unload(self):
        del self.net, self.processor
        free_memory()

    def detect(self, image, prompts, threshold, hint):
        import torch

        found = []
        with torch.inference_mode():
            pixels = self.processor(images=image, return_tensors='pt')['pixel_values'].to(self.device)
            vision = self.net.get_vision_features(pixel_values=pixels)
            for index, prompt in enumerate(prompts):
                text = self.processor(text=prompt, return_tensors='pt').to(self.device)
                outputs = self.net(
                    vision_embeds=vision, input_ids=text['input_ids'], attention_mask=text['attention_mask']
                )
                result = self.processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.4 if threshold is None else threshold,
                    target_sizes=[(image.height, image.width)],
                )[0]
                for box, score, mask in zip(result['boxes'], result['scores'], result['masks']):
                    found.append(Detection(index, tuple(box.tolist()), float(score), mask.cpu().numpy().astype(bool)))
        return found
