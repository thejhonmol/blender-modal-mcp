from __future__ import annotations

import os
from pathlib import Path
import tempfile

# Si ~/.modal.toml no es legible (p. ej. en entornos sandbox), redirigir
# MODAL_CONFIG_PATH a una ruta inexistente para que `import modal` funcione offline.
default_toml = Path.home() / ".modal.toml"
try:
    if default_toml.exists():
        default_toml.read_text(encoding="utf-8")
except PermissionError:
    os.environ.setdefault("MODAL_CONFIG_PATH", str(Path(tempfile.gettempdir()) / "blender_modal_test_nonexistent.toml"))
except Exception:
    pass
