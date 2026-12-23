"""Ultralytics models: YOLOE and YOLO-World find any class by name; other YOLO weights find the classes they
were trained on, matched to your labels by name.

Ultralytics is AGPL-3.0 licensed, which is why it is only installed with the "full" profile.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..results import Detection
from .base import Model, ModelError, free_memory, missing_package, pick_device


class Yolo(Model):
    capabilities = frozenset({'detect'})  # with masks, for *-seg weights

    def problem(self):
        return missing_package('ultralytics')

    def load(self):
        from ultralytics import YOLO

        self.device = pick_device(self.options.get('device'))
        folder = Path(os.getenv('AI_WEIGHTS_DIR', '.')).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        # Your own weights are looked up in the weights folder beside models.yaml; official ones are downloaded.
        own = Path(os.getenv('AI_MODELS_FILE', 'models.yaml')).resolve().parent / 'weights' / self.model
        path = own if own.exists() else Path(self.model)
        previous = os.getcwd()
        os.chdir(folder)  # Ultralytics looks for its text encoder in the working directory
        try:
            self.net = YOLO(str(path))
            self.open_vocabulary = hasattr(self.net, 'set_classes')
            if self.open_vocabulary:
                self.net.set_classes(['object'])  # fetches the text encoder now, while in that directory
        finally:
            os.chdir(previous)
        self._classes = None

    def unload(self):
        del self.net
        free_memory()

    def detect(self, image, prompts, threshold, hint):
        if self.open_vocabulary:
            if self._classes != prompts:
                self._set_classes(prompts)
            to_prompt = dict(enumerate(range(len(prompts))))
        else:
            wanted = {p.lower(): i for i, p in reversed(list(enumerate(prompts)))}
            names = self.net.names
            to_prompt = {i: wanted[n.lower()] for i, n in names.items() if n.lower() in wanted}
            if not to_prompt:
                known = ', '.join(list(names.values())[:30])
                raise ModelError(f'{self.model} knows none of the labels. Map them with ai_prompt. It knows: {known}')
        result = self.net.predict(
            image,
            conf=0.25 if threshold is None else threshold,
            iou=self.options.get('nms_iou', 0.6),
            imgsz=self.options.get('image_size', 640),
            classes=None if self.open_vocabulary else list(to_prompt),
            device=self.device,
            retina_masks=True,
            verbose=False,
        )[0]
        masks = result.masks.data.cpu().numpy().astype(bool) if result.masks is not None else None
        boxes = result.boxes
        return [
            Detection(to_prompt[int(cls)], tuple(box), float(score), None if masks is None else masks[i])
            for i, (box, score, cls) in enumerate(zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()))
        ]

    def _set_classes(self, prompts):
        folder = os.getenv('AI_WEIGHTS_DIR', '.')
        previous = os.getcwd()
        os.chdir(folder)
        try:
            self.net.set_classes(list(prompts))
        finally:
            os.chdir(previous)
        self._classes = list(prompts)
