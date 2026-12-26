"""Stable training keys and separate human-readable words."""
import re
from pathlib import Path


def sign_key(relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or len(path.parts) < 2:
        return None
    # Flat class/file fixtures and INCLUDE category/sign[/Extra]/file.
    return '/'.join(path.parts[:-1][:2])


def word(key):
    return re.sub(r'^\d+\s*[.)-]\s*', '', key.split('/')[-1]).strip()
