"""Glimmer Turbo XT: a cross-platform Muse Glimmer 1.5 30B toolkit."""

import logging
from importlib.metadata import version

__all__ = ["__version__"]

__version__ = version("glimmer-turbo-xt")

# Libraries must not configure logging. A NullHandler keeps this package silent
# unless the application explicitly configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())
