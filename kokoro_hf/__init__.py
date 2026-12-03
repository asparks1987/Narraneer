APP_NAME = "Narraneer"

# Install the networking policy before any engine imports Hugging Face,
# Transformers, requests, or gradio-client.  This also covers first-run model
# downloads, which happen before the user submits a render job.
from .network import configure_http_transport

configure_http_transport()

try:
    from ._build_version import APP_VERSION
except ModuleNotFoundError as error:
    if error.name != f"{__name__}._build_version":
        raise
    APP_VERSION = "development"
