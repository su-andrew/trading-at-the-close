try:
    from .competition import make_env
except ModuleNotFoundError:
    from src.optiver_local import make_env

__all__ = ['make_env']
