"""MLflow tracing setup. Does nothing unless MLFLOW_TRACKING_URI is set."""
import logging
import os

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def setup_mlflow_tracing() -> None:
    settings = get_settings()
    if not settings.mlflow_tracking_uri:
        logger.info("MLFLOW_TRACKING_URI not set — MLflow tracing disabled.")
        return

    # MLflow waits and retries for minutes by default; give up quickly instead.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")

    # MLflow logs each streamed token as a span event. Responses-API tokens are lists of
    # dicts, which OpenTelemetry rejects (and warns about) for every token. Harmless:
    # only those per-token events are dropped. Silence just this logger.
    logging.getLogger("opentelemetry.attributes").setLevel(logging.ERROR)

    try:
        # Imported here so production does not need mlflow installed.
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        # run_tracer_inline keeps spans correctly nested in async LangGraph runs.
        mlflow.langchain.autolog(run_tracer_inline=True)
        logger.info(f"MLflow tracing enabled: {settings.mlflow_tracking_uri}")
    except Exception as e:
        # Tracing is optional: never stop the app because of it.
        logger.warning(f"MLflow tracing setup failed: {e}")
