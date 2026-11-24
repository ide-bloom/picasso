"""Create the demo model and images used in the README and the demo recording.

Writes an image classifier with a deliberately badly quantized layer (planted_conv) plus a
folder of synthetic images. Usage: uv run python scripts/make_demo.py [output-dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import cnn, save, write_images  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo")
    model = save(cnn(planted=True, logit_scale=3.0), out / "classifier.onnx")
    images = write_images(out / "images", 300, labels=3)
    print(f"model:  {model}")
    print(f"images: {images}")


if __name__ == "__main__":
    main()
