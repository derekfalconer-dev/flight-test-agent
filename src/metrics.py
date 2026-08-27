"""Deterministic requirement evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


REQ_NAV_001_ID = "REQ-NAV-001"
GPS_LOST_FIX_TYPE_THRESHOLD = 3
_NOT_OBSERVED = object()


@dataclass(frozen=True)
class CriterionResult:
    """One deterministic acceptance criterion result."""

    name: str
    passed: bool
    observed: str
    expected: str


@dataclass(frozen=True)
class RequirementEvaluation:
    """Deterministic requirement evaluation result."""

    requirement_id: str
    passed: bool
    criteria: tuple[CriterionResult, ...]
    summary: str


def _observed_attribute(source: Any, attribute_name: str) -> Any:
    """Return an observed attribute value or a sentinel when unavailable."""
    if source is None:
        return _NOT_OBSERVED

    return getattr(source, attribute_name, _NOT_OBSERVED)


def _gps_loss_criterion(outage_result: Any) -> CriterionResult:
    """Evaluate whether GPS loss was observed."""
    observed_fix_type = _observed_attribute(outage_result, "observed_loss_fix_type")
    expected = f"fix_type < {GPS_LOST_FIX_TYPE_THRESHOLD}"

    if observed_fix_type is _NOT_OBSERVED:
        return CriterionResult("GPS loss observed", False, "not observed", expected)

    try:
        fix_type = int(observed_fix_type)
    except (TypeError, ValueError):
        return CriterionResult(
            "GPS loss observed",
            False,
            f"fix_type={observed_fix_type!r}",
            expected,
        )

    return CriterionResult(
        "GPS loss observed",
        fix_type < GPS_LOST_FIX_TYPE_THRESHOLD,
        f"fix_type={fix_type}",
        expected,
    )


def _outage_duration_criterion(outage_result: Any) -> CriterionResult:
    """Evaluate whether the requested outage duration was achieved."""
    requested_duration = _observed_attribute(outage_result, "requested_duration_seconds")
    actual_duration = _observed_attribute(
        outage_result,
        "actual_outage_duration_seconds",
    )

    if requested_duration is _NOT_OBSERVED or actual_duration is _NOT_OBSERVED:
        return CriterionResult(
            "Outage duration",
            False,
            "not observed",
            "actual outage duration >= requested outage duration",
        )

    try:
        requested = float(requested_duration)
        actual = float(actual_duration)
    except (TypeError, ValueError):
        return CriterionResult(
            "Outage duration",
            False,
            f"actual={actual_duration!r}, requested={requested_duration!r}",
            "actual outage duration >= requested outage duration",
        )

    return CriterionResult(
        "Outage duration",
        actual >= requested,
        f"{actual:.2f} s",
        f">= {requested:.2f} s",
    )


def _gps_recovery_criterion(outage_result: Any) -> CriterionResult:
    """Evaluate whether GPS recovered after restoration."""
    gps_restored = _observed_attribute(outage_result, "gps_restored")
    recovered_fix_type = _observed_attribute(outage_result, "recovered_fix_type")
    recovered_satellites = _observed_attribute(outage_result, "recovered_satellites")
    expected = (
        f"gps_restored is True, fix_type >= {GPS_LOST_FIX_TYPE_THRESHOLD}, "
        "and satellites > 0"
    )

    if (
        gps_restored is _NOT_OBSERVED
        or recovered_fix_type is _NOT_OBSERVED
        or recovered_satellites is _NOT_OBSERVED
    ):
        return CriterionResult("GPS recovery", False, "not observed", expected)

    try:
        fix_type = int(recovered_fix_type)
        satellites = int(recovered_satellites)
    except (TypeError, ValueError):
        return CriterionResult(
            "GPS recovery",
            False,
            (
                f"gps_restored={gps_restored!r}, "
                f"fix_type={recovered_fix_type!r}, "
                f"satellites={recovered_satellites!r}"
            ),
            expected,
        )

    passed = (
        gps_restored is True
        and fix_type >= GPS_LOST_FIX_TYPE_THRESHOLD
        and satellites > 0
    )
    return CriterionResult(
        "GPS recovery",
        passed,
        f"gps_restored={gps_restored}, fix_type={fix_type}, satellites={satellites}",
        expected,
    )


def _vehicle_remained_controlled_criterion(result: Any) -> CriterionResult:
    """Evaluate whether the vehicle was not lost during the outage."""
    remained_armed = _observed_attribute(result, "remained_armed_during_outage")
    expected = "True"

    if remained_armed is _NOT_OBSERVED:
        return CriterionResult(
            "Vehicle remained controlled",
            False,
            "not observed",
            expected,
        )

    return CriterionResult(
        "Vehicle remained controlled",
        remained_armed is True,
        f"remained armed={remained_armed}",
        expected,
    )


def _mission_resumed_criterion(result: Any) -> CriterionResult:
    """Evaluate whether mission progress resumed after GPS restoration."""
    trigger_sequence = _observed_attribute(result, "outage_trigger_sequence")
    post_recovery_sequences = _observed_attribute(
        result,
        "mission_progress_after_recovery",
    )

    if trigger_sequence is _NOT_OBSERVED or post_recovery_sequences is _NOT_OBSERVED:
        return CriterionResult(
            "Mission resumed",
            False,
            "not observed",
            "sequence > outage trigger sequence",
        )

    try:
        trigger = int(trigger_sequence)
        sequences = tuple(int(sequence) for sequence in post_recovery_sequences)
    except (TypeError, ValueError):
        return CriterionResult(
            "Mission resumed",
            False,
            (
                f"outage_trigger_sequence={trigger_sequence!r}, "
                f"post-recovery sequences={post_recovery_sequences!r}"
            ),
            "sequence > outage trigger sequence",
        )

    if not sequences:
        return CriterionResult(
            "Mission resumed",
            False,
            "not observed",
            f"sequence > {trigger}",
        )

    return CriterionResult(
        "Mission resumed",
        max(sequences) > trigger,
        f"post-recovery sequences={sequences}",
        f"sequence > {trigger}",
    )


def _safe_completion_criterion(result: Any) -> CriterionResult:
    """Evaluate whether safe terminal behavior was eventually observed."""
    eventually_disarmed = _observed_attribute(result, "eventually_disarmed")
    expected = "True"

    if eventually_disarmed is _NOT_OBSERVED:
        return CriterionResult("Safe completion", False, "not observed", expected)

    return CriterionResult(
        "Safe completion",
        eventually_disarmed is True,
        f"eventually_disarmed={eventually_disarmed}",
        expected,
    )


def _format_summary(requirement_id: str, criteria: tuple[CriterionResult, ...]) -> str:
    """Return a concise deterministic human-readable evaluation summary."""
    passed = all(criterion.passed for criterion in criteria)
    lines = [f"{requirement_id}: {'PASS' if passed else 'FAIL'}", ""]

    for criterion in criteria:
        lines.extend(
            [
                f"{criterion.name}: {'PASS' if criterion.passed else 'FAIL'}",
                f"  observed {criterion.observed}",
                f"  expected {criterion.expected}",
                "",
            ]
        )

    return "\n".join(lines).rstrip()


def evaluate_req_nav_001(result: Any) -> RequirementEvaluation:
    """Evaluate REQ-NAV-001 from completed GPS-outage mission result data only."""
    outage_result = _observed_attribute(result, "outage_result")
    if outage_result is _NOT_OBSERVED:
        outage_result = None

    criteria = (
        _gps_loss_criterion(outage_result),
        _outage_duration_criterion(outage_result),
        _gps_recovery_criterion(outage_result),
        _vehicle_remained_controlled_criterion(result),
        _mission_resumed_criterion(result),
        _safe_completion_criterion(result),
    )
    passed = all(criterion.passed for criterion in criteria)

    return RequirementEvaluation(
        requirement_id=REQ_NAV_001_ID,
        passed=passed,
        criteria=criteria,
        summary=_format_summary(REQ_NAV_001_ID, criteria),
    )
