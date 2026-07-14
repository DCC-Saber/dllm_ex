__all__ = ["SEDD"]


def __getattr__(name):
    if name != "SEDD":
        raise AttributeError(name)
    from .transformer import SEDD
    return SEDD
