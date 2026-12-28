"""Exceptions raised by glimmer-turbo-xt."""

__all__ = [
    "BuildError",
    "CleanError",
    "CommandError",
    "ConfigError",
    "DownloadError",
    "GlimmerTurboXtError",
    "ModelError",
    "PatchError",
    "PrebuiltError",
    "RunError",
    "SourceError",
    "StateError",
    "ToolError",
    "UserInputError",
]


class GlimmerTurboXtError(Exception):
    """Base class for all glimmer-turbo-xt errors."""


class ConfigError(GlimmerTurboXtError):
    """Invalid repository configuration, flags, or manifests."""


class StateError(GlimmerTurboXtError):
    """Invalid or unreadable persistent pipeline state."""


class ToolError(GlimmerTurboXtError):
    """A required build tool or GPU capability is missing or unusable."""


class SourceError(GlimmerTurboXtError):
    """llama.cpp source resolution or checkout failed."""


class PatchError(GlimmerTurboXtError):
    """Patch verification or application failed."""


class BuildError(GlimmerTurboXtError):
    """CMake configuration, compilation, or staging failed."""


class ModelError(GlimmerTurboXtError):
    """Model set resolution, validation, or download failed."""


class PrebuiltError(GlimmerTurboXtError):
    """Prebuilt release asset selection, download, or validation failed."""


class RunError(GlimmerTurboXtError):
    """Launching llama-server failed or its prerequisites are missing."""


class UserInputError(GlimmerTurboXtError):
    """Interactive input is required but unavailable or invalid."""


class CommandError(GlimmerTurboXtError):
    """A child process could not be started or failed unexpectedly."""


class DownloadError(GlimmerTurboXtError):
    """An HTTP download or archive extraction failed."""


class CleanError(GlimmerTurboXtError):
    """Removing managed directories failed."""
