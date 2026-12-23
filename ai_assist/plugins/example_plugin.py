"""How to plug in any model of your own. This toy finds red areas; replace detect() with your model.

Enable it in models.yaml:

    red-objects:
      provider: python
      class: example_plugin:RedObjects
      threshold: 0.2

A model lists what it can do in `capabilities` and implements the matching methods:

    detect    objects in an image         detect(image, prompts, threshold, hint) -> list[Detection]
    segment   masks from clicks or boxes  segment(image, boxes, points) -> list[(mask, score)]
    generate  answers as parsed JSON      generate(prompt, image, schema) -> dict

Python packages it needs go in plugins/requirements.txt; run "python lsai.py up" again after changing that file.
"""

import numpy as np
from ls_ai.providers.base import Model
from ls_ai.results import Detection, mask_box


class RedObjects(Model):
    capabilities = frozenset({'detect'})

    def load(self):
        # Load weights here. self.model and self.options hold what models.yaml says.
        self.margin = self.options.get('margin', 60)

    def detect(self, image, prompts, threshold, hint):
        """`image` is a PIL image; `prompts` are the label names. Boxes are x1, y1, x2, y2 in pixels."""
        pixels = np.asarray(image).astype(int)
        red = pixels[..., 0] - pixels[..., 1:].max(axis=-1) > self.margin
        box = mask_box(red)
        return [Detection(label=0, box=box, score=0.9, mask=red)] if box else []
