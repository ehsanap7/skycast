"""Prefect flow that monitors forecasts and retrains on alert."""

import logging
from pathlib import Path

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from skycast.config import (
    DEFAULT_CONFIG_DIR,
    ModelSettings,
    MonitoringSettings,
    Settings,
    load_model_settings,
    load_monitoring_settings,
    load_settings,
)
from skycast.model.pipeline import TrainingRun, train_from_store
from skycast.monitoring.performance import MonitoringReport, run_monitoring
from skycast.prefect_logging import level_extra_loggers

logger = logging.getLogger(__name__)


@task(name="check-forecasts", cache_policy=NO_CACHE)
def monitor_task(
    settings: Settings, model_settings: ModelSettings, monitoring: MonitoringSettings
) -> MonitoringReport:
    """Score recent forecasts against observed weather."""
    return run_monitoring(settings, model_settings, monitoring)


@task(name="retrain-model", cache_policy=NO_CACHE)
def retrain_task(settings: Settings, model_settings: ModelSettings) -> TrainingRun:
    """Train again; the new model is registered only if it beats persistence."""
    run = train_from_store(settings, model_settings)
    logger.info("Retrained; registered version: %s", run.version or "none")
    return run


@flow(name="monitor-weather")
def monitor_weather(config_dir: str = str(DEFAULT_CONFIG_DIR)) -> MonitoringReport:
    """Check forecast accuracy and retrain when it raises an alert."""
    level_extra_loggers()
    folder = Path(config_dir)
    settings = load_settings(folder)
    model_settings = load_model_settings(folder)
    report = monitor_task(settings, model_settings, load_monitoring_settings(folder))
    if report.alert:
        retrain_task(settings, model_settings)
    return report
