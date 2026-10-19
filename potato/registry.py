"""Experiment registry, typed parameters and plugin discovery.

Writing a new experiment takes one decorated function::

    from potato.registry import experiment, Int

    @experiment("my_thing", title="My Thing", category="Plugins",
                params=[Int("size", 256, 16, 4096, live=True)])
    def my_thing(ctx):
        while not ctx.stopped:
            ...
            ctx.image("frame", tensor)

Drop the file in ./plugins (or any directory listed in POTATO_PLUGINS) and it shows
up in the dashboard and the CLI automatically.
"""

import importlib
import importlib.util
import os
import pkgutil
import re
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class Param:
    name: str
    default: Any
    kind: str
    label: str = ""
    help: str = ""
    live: bool = False
    min: float = None
    max: float = None
    step: float = None
    log: bool = False
    options: list = None

    def coerce(self, value):
        if self.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if self.kind in ("int", "float"):
            cast = int if self.kind == "int" else float
            value = cast(float(value))
            if self.min is not None:
                value = max(cast(self.min), value)
            if self.max is not None:
                value = min(cast(self.max), value)
            return value
        if self.kind == "choice":
            value = str(value)
            if value not in self.options:
                raise ValueError(f"{self.name}: {value!r} is not one of {self.options}")
            return value
        return str(value)

    def to_json(self):
        data = {k: v for k, v in self.__dict__.items() if v is not None}
        data["label"] = self.label or self.name.replace("_", " ").capitalize()
        return data


def Int(name, default, min=None, max=None, step=1, **kw):
    return Param(name, default, "int", min=min, max=max, step=step, **kw)


def Float(name, default, min=None, max=None, step=None, **kw):
    return Param(name, default, "float", min=min, max=max, step=step, **kw)


def Choice(name, default, options, **kw):
    return Param(name, default, "choice", options=list(options), **kw)


def Bool(name, default, **kw):
    return Param(name, default, "bool", **kw)


def Text(name, default="", suggestions=None, **kw):
    """Free text; `suggestions` become autocomplete hints in the dashboard."""
    return Param(name, default, "text", options=list(suggestions) if suggestions else None, **kw)


@dataclass
class Experiment:
    name: str
    fn: Callable
    title: str
    description: str
    category: str
    params: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    source: str = "builtin"

    def resolve_params(self, overrides=None):
        """Defaults merged with overrides, validated; unknown keys raise."""
        overrides = dict(overrides or {})
        known = {p.name: p for p in self.params}
        unknown = set(overrides) - set(known)
        if unknown:
            raise ValueError(f"unknown parameter(s) for {self.name}: {', '.join(sorted(unknown))}")
        return {name: p.coerce(overrides.get(name, p.default)) for name, p in known.items()}

    def to_json(self):
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "tags": self.tags,
            "source": self.source,
            "params": [p.to_json() for p in self.params],
        }


REGISTRY = {}
LOAD_ERRORS = []
_current_source = "builtin"


def experiment(name, title=None, category="Misc", params=(), tags=(), description=None):
    def decorate(fn):
        # Unwrap docstring lines but keep blank-line paragraph breaks.
        paragraphs = re.split(r"\n\s*\n", (fn.__doc__ or "").strip())
        doc = "\n\n".join(" ".join(p.split()) for p in paragraphs)
        REGISTRY[name] = Experiment(
            name=name,
            fn=fn,
            title=title or name.replace("_", " ").title(),
            description=description or doc,
            category=category,
            params=list(params),
            tags=list(tags),
            source=_current_source,
        )
        return fn

    return decorate


def _plugin_dirs():
    dirs = [Path.cwd() / "plugins"]
    for entry in os.environ.get("POTATO_PLUGINS", "").split(os.pathsep):
        if entry:
            dirs.append(Path(entry).expanduser())
    seen, unique = set(), []
    for d in dirs:
        d = d.resolve()
        if d not in seen and d.is_dir():
            seen.add(d)
            unique.append(d)
    return unique


def _load_file(path):
    global _current_source
    _current_source = str(path)
    try:
        spec = importlib.util.spec_from_file_location(f"potato_plugin_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    except Exception:
        LOAD_ERRORS.append({"source": str(path), "error": traceback.format_exc(limit=3)})
    finally:
        _current_source = "builtin"


_discovered = False


def discover(extra_dirs=()):
    """Import built-in experiments and any plugin files. Safe to call repeatedly."""
    global _discovered
    if not _discovered:
        from potato import experiments

        for mod in pkgutil.iter_modules(experiments.__path__):
            try:
                importlib.import_module(f"potato.experiments.{mod.name}")
            except Exception:
                LOAD_ERRORS.append({"source": mod.name, "error": traceback.format_exc(limit=3)})
        for directory in _plugin_dirs():
            for path in sorted(directory.glob("*.py")):
                if not path.name.startswith("_"):
                    _load_file(path)
        _discovered = True
    for directory in extra_dirs:
        for path in sorted(Path(directory).glob("*.py")):
            _load_file(path)
    return REGISTRY


def get(name):
    discover()
    if name not in REGISTRY:
        raise KeyError(f"unknown experiment {name!r}; try: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name]
