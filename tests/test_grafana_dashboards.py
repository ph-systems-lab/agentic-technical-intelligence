"""Tests of the provisioned Grafana dashboards in ``monitoring/grafana``."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRAFANA = ROOT / "monitoring" / "grafana"
DASHBOARDS = sorted((GRAFANA / "dashboards").glob("*.json"))
METRICS_SOURCES = [
    ROOT / "src" / "agentic_technical_intelligence" / "investigations" / "metrics.py",
    ROOT / "src" / "agentic_technical_intelligence" / "api" / "metrics.py",
]
# Scraped every 2 seconds (see monitoring/prometheus/prometheus.yml).
HIGH_RESOLUTION_METRICS = ("vllm:", "node_drm_", "DCGM_FI_")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _panels(dashboard: dict[str, Any]) -> list[dict[str, Any]]:
    return [panel for panel in dashboard["panels"] if panel["type"] != "row"]


def _expressions(panel: dict[str, Any]) -> list[str]:
    return [target["expr"] for target in panel["targets"]]


def test_both_dashboards_are_provisioned_from_the_mounted_directory() -> None:
    provider = (GRAFANA / "provisioning" / "dashboards" / "ati.yaml").read_text()
    compose = (ROOT / "compose.yaml").read_text()

    assert "path: /etc/grafana/dashboards" in provider
    assert "./monitoring/grafana/dashboards:/etc/grafana/dashboards:ro" in compose
    assert {_load(path)["uid"] for path in DASHBOARDS} == {"ati-investigations", "ati-inference"}


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda path: path.name)
def test_panels_query_the_provisioned_datasource(path: Path) -> None:
    datasource = (GRAFANA / "provisioning" / "datasources" / "prometheus.yaml").read_text()
    assert "uid: prometheus" in datasource

    for panel in _panels(_load(path)):
        assert panel["datasource"] == {"type": "prometheus", "uid": "prometheus"}
        assert panel["targets"], panel["title"]
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "prometheus"


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda path: path.name)
def test_panels_have_unique_ids_titles_descriptions_and_units(path: Path) -> None:
    panels = _load(path)["panels"]
    panel_ids = [panel["id"] for panel in panels]

    assert len(panel_ids) == len(set(panel_ids))
    for panel in _panels(_load(path)):
        assert panel["title"]
        assert panel["description"], panel["title"]
        assert panel["fieldConfig"]["defaults"]["unit"], panel["title"]


def test_inference_and_gpu_panels_keep_the_two_second_resolution() -> None:
    # The datasource's 15-second default interval would hide short bursts. Grafana derives
    # $__rate_interval from each query's own interval, not the panel's: with only the panel's,
    # it is 1 minute instead of 8 seconds.
    for path in DASHBOARDS:
        for panel in _panels(_load(path)):
            high_resolution = any(
                metric in expr for expr in _expressions(panel) for metric in HIGH_RESOLUTION_METRICS
            )
            expected = "2s" if high_resolution else None
            assert panel.get("interval") == expected, panel["title"]
            for target in panel["targets"]:
                assert target.get("interval") == expected, panel["title"]


def test_gauge_peaks_cover_only_each_points_interval() -> None:
    # A rate interval (8 seconds or more) would stretch a 2-second spike over several points.
    peaks = [
        expr
        for path in DASHBOARDS
        for panel in _panels(_load(path))
        for expr in _expressions(panel)
        if "max_over_time" in expr
    ]

    assert len(peaks) == 5
    for expr in peaks:
        assert re.search(r"max_over_time\([^\[]*\[\$__interval\]\)", expr), expr


def test_rates_and_histograms_use_scrape_aware_windows() -> None:
    dashboard = _load(GRAFANA / "dashboards" / "inference.json")

    for panel in _panels(dashboard):
        for expr in _expressions(panel):
            for window in re.findall(r"(?:rate|increase)\([^\[]*\[([^\]]+)\]", expr):
                assert window == "$__rate_interval", (panel["title"], expr)


def test_gpu_panels_select_amd_cards_without_hardcoding_one() -> None:
    dashboard = _load(GRAFANA / "dashboards" / "inference.json")
    variables = {variable["name"]: variable for variable in dashboard["templating"]["list"]}

    assert variables["card"]["includeAll"] and variables["card"]["multi"]
    for panel in _panels(dashboard):
        for expr in _expressions(panel):
            assert not re.search(r'card="card\d', expr)
            if "node_drm_" in expr:
                assert 'card=~"$card"' in expr


def test_application_metrics_in_queries_exist() -> None:
    sources = "".join(path.read_text() for path in METRICS_SOURCES)
    names = {
        re.sub(r"_(total|bucket|sum|count)$", "", name)
        for path in DASHBOARDS
        for panel in _panels(_load(path))
        for expr in _expressions(panel)
        for name in re.findall(r"\bati_[a-z_]+", expr)
    }

    assert names
    for name in names:
        assert f'"{name}"' in sources, name
