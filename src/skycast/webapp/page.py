"""The SkyCast web page, run by Streamlit."""

import os
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from skycast.config import DEFAULT_CONFIG_DIR, City, load_settings
from skycast.errors import ServiceError
from skycast.webapp import client

CONFIG_DIR_ENV = "SKYCAST_CONFIG_DIR"


def _cities() -> tuple[City, ...]:
    """Load the configured cities."""
    config_dir = Path(os.environ.get(CONFIG_DIR_ENV, DEFAULT_CONFIG_DIR))
    return load_settings(config_dir).cities


def _show(view: client.ForecastView) -> None:
    """Show the forecast and what it is based on."""
    label = f"{client.describe_target(view.target)}: {view.target_date:%A %d %B %Y}"
    st.metric(label=label, value=f"{view.value:.1f} °C")
    st.caption(
        f"Based on weather up to {view.feature_date:%d %B %Y} · model {view.model_version} · "
        f"predicted {view.predicted_at:%Y-%m-%d %H:%M} UTC"
    )
    if view.target_date < datetime.now(UTC).date():
        st.info("This forecast is for a past day, so the weather data is not up to date.")


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="SkyCast")
    st.title("SkyCast")
    cities = {city.slug: city.name for city in _cities()}
    slug = st.selectbox("City", list(cities), format_func=cities.__getitem__)
    try:
        _show(client.fetch_forecast(client.api_url(), slug))
    except ServiceError as err:
        st.warning(str(err))


main()
