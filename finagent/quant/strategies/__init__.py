"""Every trading strategy, one file each, in a folder named after its method.

To add one, copy ``rules/ma_cross.py`` into the folder of its method, then change the class name, ``name`` and
``weights``. It is found by itself: there is no list to update.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil

from finagent.quant.strategies.base import Strategy, WalkForward

__all__ = ["Strategy", "WalkForward", "available"]

logger = logging.getLogger(__name__)


def available() -> dict[str, type[Strategy]]:
    """Strategy classes by name. A file that cannot be loaded is reported and skipped."""
    found: dict[str, type[Strategy]] = {}
    for module in pkgutil.walk_packages(__path__, f"{__name__}."):
        parts = module.name.removeprefix(f"{__name__}.").split(".")
        if module.ispkg or len(parts) != 2:
            continue
        try:
            contents = vars(importlib.import_module(module.name)).values()
        except Exception as error:
            logger.error("%s cannot be loaded: %s: %s", "/".join(parts) + ".py", type(error).__name__, error)
            continue
        for item in contents:
            if not (isinstance(item, type) and issubclass(item, Strategy) and item.__module__ == module.name
                    and item.name):
                continue
            if item.name in found:
                raise ValueError(f"Two strategies are called {item.name}: rename one of them")
            item.method = parts[0]
            found[item.name] = item
    return dict(sorted(found.items(), key=lambda pair: (pair[1].method, pair[0])))
