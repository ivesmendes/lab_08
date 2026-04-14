"""Evita confusão com Python 3.14+ no Windows (PyTorch / pydantic-core quebram)."""
from __future__ import annotations

import sys


def ensure() -> None:
    if sys.version_info >= (3, 14):
        raise SystemExit(
            "Este projeto precisa de Python 3.10 a 3.12 (recomendado: 3.12). "
            f"Detectado: {sys.version.split()[0]}.\n\n"
            "Apague a pasta .venv e recrie com:\n"
            "  py -3.12 -m venv .venv\n"
            "  .\\.venv\\Scripts\\Activate.ps1\n"
            "  pip install -r requirements.txt"
        )
