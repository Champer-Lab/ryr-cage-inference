"""Repository-relative locations shared by the package and command-line tools.

Attributes:
    ROOT: Absolute path to the repository root.
    DATA_ROOT: Directory containing the four model archives.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "models"
