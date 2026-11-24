# Third-party notices

Picasso is licensed under Apache-2.0. It depends on, but does not bundle, the packages below. They are installed separately by your package manager and keep their own licenses. Release assets of the Windows ML worker (`picasso-winml-*.zip`) **do** redistribute the .NET runtime and the Windows App SDK runtime, including Windows ML, ONNX Runtime and DirectML, under their licenses.

## Python runtime dependencies

| Package | License |
|---|---|
| [typer](https://github.com/fastapi/typer) | MIT |
| [pydantic](https://github.com/pydantic/pydantic) | MIT |
| [numpy](https://numpy.org) | BSD-3-Clause (with 0BSD, MIT, Zlib and CC0-1.0 components) |
| [onnx](https://github.com/onnx/onnx) | Apache-2.0 |
| [onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |
| [pillow](https://python-pillow.org) | MIT-CMU |
| [soundfile](https://github.com/bastibe/python-soundfile) (bundles libsndfile, LGPL-2.1) | BSD-3-Clause |
| [polars](https://pola.rs) | MIT |
| [scipy](https://scipy.org) | BSD-3-Clause |
| [jinja2](https://jinja.palletsprojects.com) and [markupsafe](https://markupsafe.palletsprojects.com) | BSD-3-Clause |
| [matplotlib](https://matplotlib.org) | Matplotlib License (PSF-based) |
| [rich](https://github.com/Textualize/rich) | MIT |

## Engine packages (installed into isolated engine environments on request)

| Package | License |
|---|---|
| onnxruntime, onnxruntime-directml, onnxruntime-qnn, onnxruntime-openvino | MIT; the QNN and OpenVINO packages include vendor runtimes under their own licenses |
| AMD Ryzen AI Software (Vitis AI EP) | AMD license, installed by the user |

## Windows ML worker (.NET)

| Package | License |
|---|---|
| .NET 10 runtime | MIT |
| Microsoft.WindowsAppSDK.ML (Windows App SDK, Windows ML, ONNX Runtime, DirectML) | Microsoft Software License Terms for the Windows App SDK; ONNX Runtime is MIT |
| xunit.v3 (tests only) | Apache-2.0 |

## Development tools (not distributed)

pytest (MIT), pytest-timeout (MIT), ruff (MIT), mypy (MIT), pip-audit (Apache-2.0), hatchling (MIT), uv (MIT or Apache-2.0).

## Research referenced in the documentation

The README links to published papers for context. Picasso contains no code or data from them.
