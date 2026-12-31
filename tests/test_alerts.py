
import pytest

from sensorguard.alerts import (
    add_alert_to_history,
    build_alert_record,
    filter_alert_history,
)


def sample_alert():
    return {
        "is_anomaly": True,
        "anomaly_score": 0.91,
        "threshold": 0.50,
        "severity": "critical",
        "fault_type": "dropout",
        "fault_title": "Signal Dropout",
        "primary_sensor": "Temperature",
        "message": "Signal dropout detected.",
        "recommended_action": "Inspect sensor connection.",
    }


def sample_health():
    return {
        "health_score": 35.0,
        "status": "Severe",
        "anomaly_risk": 0.8,
        "fault_risk": 0.7,
    }


def test_build_critical_alert():
    alert = build_alert_record(
        sample_alert(),
        sample_health(),
        "run_01",
        250,
    )

    assert alert["severity"] == "critical"
    assert alert["fault_type"] == "dropout"
    assert alert["sensor"] == "Temperature"
    assert alert["health_score"] == 35.0
    assert alert["sample_index"] == 250
    assert alert["timestamp"]


def test_negative_sample_index():
    with pytest.raises(ValueError):
        build_alert_record(
            sample_alert(),
            sample_health(),
            "run_01",
            -1,
        )


def test_add_alert_to_history():
    alert = build_alert_record(
        sample_alert(),
        sample_health(),
        "run_01",
        250,
    )

    history = add_alert_to_history([], alert)

    assert len(history) == 1


def test_duplicate_alert_is_not_added():
    alert = build_alert_record(
        sample_alert(),
        sample_health(),
        "run_01",
        250,
    )

    history = add_alert_to_history([], alert)
    updated = add_alert_to_history(history, alert)

    assert len(updated) == 1


def test_history_limit():
    history = [
        {"event_key": f"event_{i}"}
        for i in range(5)
    ]

    new_alert = {"event_key": "event_new"}

    updated = add_alert_to_history(
        history,
        new_alert,
        max_entries=3,
    )

    assert len(updated) == 3
    assert updated[-1]["event_key"] == "event_new"


def test_filter_by_severity():
    history = [
        {"severity": "critical", "fault_type": "dropout"},
        {"severity": "warning", "fault_type": "drift"},
        {"severity": "info", "fault_type": "healthy"},
    ]

    result = filter_alert_history(
        history,
        severity="critical",
    )

    assert len(result) == 1
    assert result[0]["fault_type"] == "dropout"


def test_filter_by_fault_type():
    history = [
        {"severity": "critical", "fault_type": "dropout"},
        {"severity": "warning", "fault_type": "drift"},
    ]

    result = filter_alert_history(
        history,
        fault_type="drift",
    )

    assert len(result) == 1
    assert result[0]["severity"] == "warning"


def test_invalid_severity_filter():
    with pytest.raises(ValueError):
        filter_alert_history(
            [],
            severity="unknown",
        )


def test_invalid_history_limit():
    with pytest.raises(ValueError):
        add_alert_to_history(
            [],
            {"event_key": "test"},
            max_entries=0,
        )
