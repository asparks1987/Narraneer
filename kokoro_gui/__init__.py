"""Import alias for plugins written for the previous package name."""

import importlib
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader

from kokoro_hf import APP_NAME, APP_VERSION


class _LegacyImports(MetaPathFinder, Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("kokoro_gui."):
            return spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = importlib.import_module("kokoro_hf" + name[len("kokoro_gui"):])


sys.meta_path.insert(0, _LegacyImports())
