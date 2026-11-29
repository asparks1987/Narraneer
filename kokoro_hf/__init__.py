APP_NAME = "KokoroHF"

try:
    from ._build_version import APP_VERSION
except ModuleNotFoundError as error:
    if error.name != f"{__name__}._build_version":
        raise
    APP_VERSION = "development"
