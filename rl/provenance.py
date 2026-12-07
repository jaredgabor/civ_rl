"""Best-effort package version metadata for saved experiment reports."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

_MODULE_NAMES = {
    "stable-baselines3": "stable_baselines3",
    "sb3-contrib": "sb3_contrib",
}


def package_version(distribution_name: str) -> str:
    """Read installed metadata, falling back to the imported package version.

    Environments can contain an importable package without its distribution
    metadata (for example, after an interrupted editable or uv environment
    update). Report serialization must still complete in that case.
    """
    try:
        return version(distribution_name)
    except PackageNotFoundError:
        module_name = _MODULE_NAMES.get(
            distribution_name, distribution_name.replace("-", "_")
        )
        try:
            module = import_module(module_name)
        except ImportError:
            return "unavailable"
        module_version = getattr(module, "__version__", None)
        return "unavailable" if module_version is None else str(module_version)
