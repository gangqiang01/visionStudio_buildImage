import os
import yaml

_config = {}
_loaded = False


def _ensure_loaded():
    global _config, _loaded
    if _loaded:
        return
    candidates = [
        'config/config.yml',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yml'),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                _config = yaml.safe_load(f) or {}
            print(f"[config] loaded from {path}")
            break
    else:
        print("[config] config.yml not found, using defaults")
    _loaded = True


def get(section: str, key: str, default=None):
    _ensure_loaded()
    return _config.get(section, {}).get(key, default)


def get_section(section: str) -> dict:
    _ensure_loaded()
    return dict(_config.get(section, {}))
