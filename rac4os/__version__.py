from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("rac4os")
except PackageNotFoundError:
    __version__ = "0+unknown"
