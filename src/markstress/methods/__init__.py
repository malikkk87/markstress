"""Built-in watermarking methods and a loader for your own."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

from ..base import ImageWatermarker, VideoWatermarker

__all__ = ["BUILTIN_METHODS", "list_methods", "get_method", "load_method"]

#: name -> (module, class, default keyword arguments, description)
BUILTIN_METHODS: dict[str, tuple[str, str, dict, str]] = {
    "dct-qim": (
        "markstress.methods.dct_qim",
        "DCTQIM",
        {},
        "Classical dithered QIM in the block DCT of the luminance (no extra dependency).",
    ),
    "imwatermark-dwtdct": (
        "markstress.methods.imwatermark_adapter",
        "InvisibleWatermark",
        {"method": "dwtDct"},
        "invisible-watermark DWT-DCT, the watermark of the Stable Diffusion XL pipelines "
        "(pip install invisible-watermark).",
    ),
    "imwatermark-dwtdctsvd": (
        "markstress.methods.imwatermark_adapter",
        "InvisibleWatermark",
        {"method": "dwtDctSvd"},
        "invisible-watermark DWT-DCT-SVD (pip install invisible-watermark).",
    ),
}


def list_methods() -> list[tuple[str, str, bool]]:
    """Return ``(name, description, available)`` for every built-in method."""
    rows = []
    for name, (module, _, _, description) in BUILTIN_METHODS.items():
        available = True
        if module.endswith("imwatermark_adapter"):
            from .imwatermark_adapter import imwatermark_available

            available = imwatermark_available()
        rows.append((name, description, available))
    return rows


def get_method(method: str, /, **kwargs) -> ImageWatermarker:
    """Instantiate a built-in method; ``kwargs`` override its defaults.

    ``kwargs`` may include ``name`` to change the name shown in reports.
    """
    if method not in BUILTIN_METHODS:
        raise KeyError(f"unknown method {method!r}; built-in methods: {', '.join(BUILTIN_METHODS)}")
    module, cls_name, defaults, _ = BUILTIN_METHODS[method]
    cls = getattr(importlib.import_module(module), cls_name)
    params = {**defaults, **kwargs}
    if "name" in inspect.signature(cls).parameters:
        params.setdefault("name", method)
    return cls(**params)


def _parse_params(text: str) -> dict:
    params = {}
    for item in filter(None, (p.strip() for p in text.split(","))):
        if "=" not in item:
            raise ValueError(f"expected key=value, got {item!r}")
        key, value = (s.strip() for s in item.split("=", 1))
        try:
            params[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            params[key] = value
    return params


def _import_object(target: str, attr: str):
    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        module_name = f"markstress_user_{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    if not hasattr(module, attr):
        raise AttributeError(f"{target} has no attribute {attr!r}")
    return getattr(module, attr)


def load_method(spec: str, **overrides) -> ImageWatermarker | VideoWatermarker:
    """Build a method from a command-line style specification.

    Accepted forms:

    * ``dct-qim`` - a built-in method;
    * ``dct-qim:step=32,num_bits=48`` - a built-in method with parameters;
    * ``path/to/my_method.py:MyWatermark`` - a class (or factory) from a file;
    * ``my_package.module:MyWatermark`` - a class (or factory) from an importable module.

    ``overrides`` (for example ``num_bits``) are passed only to methods
    whose constructor accepts them.
    """
    name, _, rest = spec.partition(":")
    if name in BUILTIN_METHODS:
        params = _parse_params(rest) if rest else {}
        module, cls_name, _, _ = BUILTIN_METHODS[name]
        cls = getattr(importlib.import_module(module), cls_name)
        accepted = inspect.signature(cls).parameters
        for key, value in overrides.items():
            if value is not None and key in accepted:
                params.setdefault(key, value)
        return get_method(name, **params)
    if not rest:
        raise KeyError(
            f"unknown method {spec!r}. Use a built-in name ({', '.join(BUILTIN_METHODS)}) "
            "or 'path/to/file.py:ClassName'."
        )
    target, attr = spec.rsplit(":", 1)
    obj = _import_object(target, attr)
    params = {}
    if callable(obj):
        try:
            accepted = inspect.signature(obj).parameters
        except (TypeError, ValueError):
            accepted = {}
        params = {k: v for k, v in overrides.items() if v is not None and k in accepted}
        method = obj(**params)
    else:
        method = obj
    if not isinstance(method, (ImageWatermarker, VideoWatermarker)):
        raise TypeError(f"{spec} did not produce an ImageWatermarker or VideoWatermarker")
    return method
