# Security policy

## Supported versions

Security fixes go to the latest minor release.

## Reporting a vulnerability

Do not open a public issue. Use GitHub's [private vulnerability reporting](https://github.com/ide-bloom/picasso/security/advisories/new) and include:

- the affected version and platform;
- steps to reproduce, or a proof of concept;
- the impact you expect.

We aim to acknowledge reports within 5 working days and to publish a fix and an advisory within 90 days.

## Scope notes

- Picasso loads ONNX models and data that you point it at, and runs a Python preprocessing hook if you pass `--hook`. Treat models, data folders and hooks from untrusted sources like untrusted code: ONNX Runtime and custom operators are native code.
- `picasso engines --install` downloads packages from PyPI (through `uv` or `pip`). The Windows ML worker can download execution providers from Windows Update only when started with `--ensure-providers`.
- `pip-audit` runs on every CI build, and CodeQL scans the Python and C# code.
