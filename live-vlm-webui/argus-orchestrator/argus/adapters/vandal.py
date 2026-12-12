"""VandalVision adapter: Spitting, Graffiti, and property damage detection."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from ..agents.base import AgentError, BaseAgent
from ..schemas import Detection, FrameContext

log = logging.getLogger("argus.adapters.vandal")

CLASS_NAMES = {
    0: "SPITTING",
    1: "GRAFFITI",
    2: "SAFE",
}


class VandalAgent(BaseAgent):
    """Adapter for Vandal-Vision PyTorch CNN (SimpleNet)."""

    def _load(self) -> None:
        try:
            import torch
            from torchvision import transforms
        except ImportError as e:
            raise AgentError(f"torch/torchvision required for {self.spec.name}: {e}") from e

        weights_path = self.model_dir / "models" / "vandalism.pth"
        if not weights_path.is_file():
            # Check alternative locations
            alt = self.model_dir / "vandalism.pth"
            if alt.is_file():
                weights_path = alt
            else:
                raise AgentError(f"{self.spec.name}: weights not found at {weights_path}")

        class SimpleNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 16, 3, padding=1)
                self.conv2 = torch.nn.Conv2d(16, 32, 3, padding=1)
                self.fc1 = torch.nn.Linear(32 * 56 * 56, 128)
                self.fc2 = torch.nn.Linear(128, 3)

            def forward(self, x):
                x = torch.relu(self.conv1(x))
                x = torch.max_pool2d(x, 2)
                x = torch.relu(self.conv2(x))
                x = torch.max_pool2d(x, 2)
                x = x.view(x.size(0), -1)
                x = torch.relu(self.fc1(x))
                return self.fc2(x)

        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")

        self._model = SimpleNet()
        state_dict = torch.load(weights_path, map_location=self._device)
        self._model.load_state_dict(state_dict)
        self._model.to(self._device)
        self._model.eval()

        self._transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._conf_threshold = float(self.spec.min_confidence or 0.60)

    def _infer(self, frame: np.ndarray, ctx: FrameContext) -> list[Detection]:
        import torch

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb_frame)
        tensor = self._transform(img_pil).unsqueeze(0).to(self._device)

        with torch.no_grad():
            outputs = self._model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf_val, predicted = torch.max(probs.data, 1)
            label_idx = predicted.item()
            conf = float(conf_val.item())

        if label_idx in (0, 1) and conf >= self._conf_threshold:
            h, w = frame.shape[:2]
            label = CLASS_NAMES.get(label_idx, "VANDALISM")
            return [Detection(label, conf, (0.0, 0.0, float(w), float(h)), {"type": label})]
        return []

    def _unload(self) -> None:
        self._model = None
