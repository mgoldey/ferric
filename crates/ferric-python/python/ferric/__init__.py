"""ferric: Rust-native quantum chemistry. The compiled extension is `ferric.ferric`."""

from . import ferric as _ext
from .ferric import *  # noqa: F403

__doc__ = _ext.__doc__
if hasattr(_ext, "__all__"):
    __all__ = _ext.__all__


def _register_terf_tables() -> None:
    """Use the tables of the ferric-terf-tables package, if it is installed."""
    try:
        from ferric_terf_tables import table_dir
    except ModuleNotFoundError:
        return
    _ext.set_default_terf_table_dir(table_dir())


_register_terf_tables()
