"""Deterministic requirement evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


REQ_NAV_001_ID = "REQ-NAV-001"
GPS_LOST_FIX_TYPE_THRESHOLD = 3
MIN_PHASE_PROGRESS_ALTITUDE_DELTA_M = 1.0
TERMINAL_LANDING_ALTITUDE_THRESHOLD_M = 0.5
TRIGGER_MISSION_SEQUENCE = "mission_sequence"
TRIGGER_BETWEEN_WAYPOINTS = "between_waypoints"
TRIGGER_WAYPOINT_TRANSITION = "waypoint_transition"
TRIGGER_FLIGHT_PHASE = "flight_phase"
PHASE_TAKEOFF = "takeoff"
PHASE_CLIMB = "climb"
PHASE_CRUISE = "cruise"
PHASE_DESCENT = "descent"
PHASE_LANDING = "landing"
PHASE_RTL = "rtl"
_SEQUENCE_PROGRESS_TRIGGER_TYPES = frozenset(
    {
        TRIGGER_MISSION_SEQUENCE,
        TRIGGER_BETWEEN_WAYPOINTS,
        TRIGGER_WAYPOINT_TRANSITION,
    }
)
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


def resolve_trigger_mission_sequence(result: Any) -> Any:
    """Return authoritative trigger mission sequence evidence when available."""
    trigger_observation = _observed_attribute(result, "trigger_observation")
    if trigger_observation is not _NOT_OBSERVED and trigger_observation is not None:
        observed_sequence = _observed_attribute(trigger_observation, "mission_sequence")
        if observed_sequence is not _NOT_OBSERVED and observed_sequence is not None:
            return observed_sequence

    return _observed_attribute(result, "outage_trigger_sequence")


def _format_trigger_observation_detail(result: Any) -> tuple[str, ...]:
    """Return optional human-readable trigger evidence details."""
    trigger_observation = _observed_attribute(result, "trigger_observation")
    if trigger_observation is _NOT_OBSERVED or trigger_observation is None:
        return ()

    trigger_type = _observed_attribute(trigger_observation, "trigger_type")
    lines = [f"  {trigger_type}"] if trigger_type is not _NOT_OBSERVED else []

    mission_sequence = _observed_attribute(trigger_observation, "mission_sequence")
    if mission_sequence is not _NOT_OBSERVED and mission_sequence is not None:
        lines.append(f"  mission sequence: {mission_sequence}")

    progress_fraction = _observed_attribute(trigger_observation, "progress_fraction")
    if progress_fraction is not _NOT_OBSERVED and progress_fraction is not None:
        try:
            lines.append(f"  progress: {float(progress_fraction):.3f}")
        except (TypeError, ValueError):
            lines.append(f"  progress: {progress_fraction!r}")

    flight_phase = _observed_attribute(trigger_observation, "flight_phase")
    if flight_phase is not _NOT_OBSERVED and flight_phase is not None:
        lines.append(f"  flight phase: {flight_phase}")

    relative_altitude_m = _observed_attribute(
        trigger_observation,
        "relative_altitude_m",
    )
    if relative_altitude_m is not _NOT_OBSERVED and relative_altitude_m is not None:
        try:
            lines.append(f"  relative altitude: {float(relative_altitude_m):g} m")
        except (TypeError, ValueError):
            lines.append(f"  relative altitude: {relative_altitude_m!r}")

    mode = _observed_attribute(trigger_observation, "mode")
    if mode is not _NOT_OBSERVED and mode is not None:
        lines.append(f"  mode: {mode}")

    return tuple(lines)


def _gps_loss_criterion(
    outage_result: Any,
    gps_loss_fix_type_below: int = GPS_LOST_FIX_TYPE_THRESHOLD,
) -> CriterionResult:
    """Evaluate whether GPS loss was observed."""
    observed_fix_type = _observed_attribute(outage_result, "observed_loss_fix_type")
    expected = f"fix_type < {gps_loss_fix_type_below}"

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
        fix_type < gps_loss_fix_type_below,
        f"fix_type={fix_type}",
        expected,
    )


def _outage_duration_criterion(
    outage_result: Any,
    required_duration_seconds: Any = _NOT_OBSERVED,
) -> CriterionResult:
    """Evaluate whether the requested outage duration was achieved."""
    requested_duration = (
        required_duration_seconds
        if required_duration_seconds is not _NOT_OBSERVED
        else _observed_attribute(outage_result, "requested_duration_seconds")
    )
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


def _gps_recovery_criterion(
    outage_result: Any,
    gps_recovery_fix_type_at_least: int = GPS_LOST_FIX_TYPE_THRESHOLD,
    gps_recovery_satellites_greater_than: int = 0,
) -> CriterionResult:
    """Evaluate whether GPS recovered after restoration."""
    gps_restored = _observed_attribute(outage_result, "gps_restored")
    recovered_fix_type = _observed_attribute(outage_result, "recovered_fix_type")
    recovered_satellites = _observed_attribute(outage_result, "recovered_satellites")
    expected = (
        f"gps_restored is True, fix_type >= {gps_recovery_fix_type_at_least}, "
        f"and satellites > {gps_recovery_satellites_greater_than}"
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
        and fix_type >= gps_recovery_fix_type_at_least
        and satellites > gps_recovery_satellites_greater_than
    )
    return CriterionResult(
        "GPS recovery",
        passed,
        f"gps_restored={gps_restored}, fix_type={fix_type}, satellites={satellites}",
        expected,
    )


def _vehicle_remained_controlled_criterion(
    result: Any,
    required: bool = True,
) -> CriterionResult:
    """Evaluate whether the vehicle was not lost during the outage."""
    if not required:
        return CriterionResult(
            "Vehicle remained controlled",
            True,
            "not required",
            "not required",
        )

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


def _format_optional_altitude(value: Any) -> str:
    """Return a concise altitude rendering for deterministic summaries."""
    if value is _NOT_OBSERVED or value is None:
        return "not observed"

    try:
        return f"{float(value):g} m"
    except (TypeError, ValueError):
        return repr(value)


def _format_phase_progress_observed(
    phase: Any,
    trigger_altitude_m: Any,
    minimum_altitude_m: Any,
    maximum_altitude_m: Any,
    post_recovery_sequences: Any,
    landed_observed: Any,
    disarmed_observed: Any,
) -> str:
    """Return deterministic post-fault progress evidence details."""
    return (
        f"trigger phase={phase}, "
        f"trigger altitude={_format_optional_altitude(trigger_altitude_m)}, "
        f"minimum post-recovery altitude={_format_optional_altitude(minimum_altitude_m)}, "
        f"maximum post-recovery altitude={_format_optional_altitude(maximum_altitude_m)}, "
        f"post-recovery sequences={post_recovery_sequences!r}, "
        f"landed={landed_observed}, "
        f"disarmed={disarmed_observed}"
    )


def _sequence_progress_criterion(
    result: Any,
    required: bool = True,
    trigger_sequence_fallback: Any = _NOT_OBSERVED,
) -> CriterionResult:
    """Evaluate whether sequence-based mission progress resumed after GPS restoration."""
    if not required:
        return CriterionResult("Mission resumed", True, "not required", "not required")

    trigger_sequence = resolve_trigger_mission_sequence(result)
    if (
        (trigger_sequence is _NOT_OBSERVED or trigger_sequence is None)
        and trigger_sequence_fallback is not _NOT_OBSERVED
        and trigger_sequence_fallback is not None
    ):
        trigger_sequence = trigger_sequence_fallback

    post_recovery_sequences = _observed_attribute(
        result,
        "mission_progress_after_recovery",
    )

    if post_recovery_sequences is _NOT_OBSERVED:
        return CriterionResult(
            "Mission resumed",
            False,
            "post-recovery sequences not observed",
            "post-recovery sequence > trigger mission sequence",
        )

    if trigger_sequence is _NOT_OBSERVED or trigger_sequence is None:
        return CriterionResult(
            "Mission resumed",
            False,
            (
                "trigger mission sequence not observed, "
                f"post-recovery sequences={post_recovery_sequences!r}"
            ),
            "post-recovery sequence > trigger mission sequence",
        )

    try:
        trigger = int(trigger_sequence)
        sequences = tuple(int(sequence) for sequence in post_recovery_sequences)
    except (TypeError, ValueError):
        return CriterionResult(
            "Mission resumed",
            False,
            (
                f"trigger mission sequence={trigger_sequence!r}, "
                f"post-recovery sequences={post_recovery_sequences!r}"
            ),
            "post-recovery sequence > trigger mission sequence",
        )

    observed = (
        f"trigger mission sequence={trigger}, "
        f"post-recovery sequences={sequences}"
    )
    if not sequences:
        return CriterionResult(
            "Mission resumed",
            False,
            observed,
            f"post-recovery sequence > {trigger}",
        )

    return CriterionResult(
        "Mission resumed",
        max(sequences) > trigger,
        observed,
        f"post-recovery sequence > {trigger}",
    )


def _phase_progress_criterion(result: Any) -> CriterionResult:
    """Evaluate phase-appropriate deterministic post-recovery progress."""
    trigger_observation = _observed_attribute(result, "trigger_observation")
    if trigger_observation is _NOT_OBSERVED or trigger_observation is None:
        return CriterionResult(
            "Post-fault progress",
            False,
            "trigger observation not observed",
            "phase-specific post-recovery evidence",
        )

    phase = _observed_attribute(trigger_observation, "flight_phase")
    if phase is _NOT_OBSERVED or phase is None:
        return CriterionResult(
            "Post-fault progress",
            False,
            "trigger phase not observed",
            "supported flight phase",
        )

    evidence = _observed_attribute(result, "recovery_progress_evidence")
    post_recovery_sequences = _observed_attribute(
        evidence,
        "post_recovery_sequences",
    )
    if post_recovery_sequences is _NOT_OBSERVED:
        post_recovery_sequences = _observed_attribute(
            result,
            "mission_progress_after_recovery",
        )

    trigger_sequence = resolve_trigger_mission_sequence(result)
    trigger_altitude_m = _observed_attribute(trigger_observation, "relative_altitude_m")
    if trigger_altitude_m is _NOT_OBSERVED:
        trigger_altitude_m = _observed_attribute(evidence, "trigger_altitude_m")

    minimum_altitude_m = _observed_attribute(
        evidence,
        "minimum_post_recovery_altitude_m",
    )
    maximum_altitude_m = _observed_attribute(
        evidence,
        "maximum_post_recovery_altitude_m",
    )
    landed_observed = _observed_attribute(evidence, "landed_observed")
    disarmed_observed = _observed_attribute(evidence, "disarmed_observed")

    try:
        sequences = (
            ()
            if post_recovery_sequences is _NOT_OBSERVED
            else tuple(int(sequence) for sequence in post_recovery_sequences)
        )
    except (TypeError, ValueError):
        sequences = ()

    sequence_advanced = False
    if trigger_sequence is not _NOT_OBSERVED and trigger_sequence is not None:
        try:
            sequence_advanced = bool(sequences) and max(sequences) > int(trigger_sequence)
        except (TypeError, ValueError):
            sequence_advanced = False

    observed = _format_phase_progress_observed(
        phase,
        trigger_altitude_m,
        minimum_altitude_m,
        maximum_altitude_m,
        sequences if post_recovery_sequences is not _NOT_OBSERVED else "not observed",
        landed_observed if landed_observed is not _NOT_OBSERVED else "not observed",
        disarmed_observed if disarmed_observed is not _NOT_OBSERVED else "not observed",
    )

    if phase in {PHASE_TAKEOFF, PHASE_CLIMB}:
        altitude_increased = False
        if (
            trigger_altitude_m is not _NOT_OBSERVED
            and trigger_altitude_m is not None
            and maximum_altitude_m is not _NOT_OBSERVED
            and maximum_altitude_m is not None
        ):
            try:
                altitude_increased = (
                    float(maximum_altitude_m) - float(trigger_altitude_m)
                    >= MIN_PHASE_PROGRESS_ALTITUDE_DELTA_M
                )
            except (TypeError, ValueError):
                altitude_increased = False

        remained_armed = _observed_attribute(result, "remained_armed_during_outage")
        return CriterionResult(
            "Post-fault progress",
            remained_armed is True and (altitude_increased or sequence_advanced),
            observed,
            (
                "vehicle remains armed and altitude increases by at least "
                f"{MIN_PHASE_PROGRESS_ALTITUDE_DELTA_M:g} m or mission sequence advances"
            ),
        )

    if phase == PHASE_CRUISE:
        return CriterionResult(
            "Post-fault progress",
            sequence_advanced,
            observed,
            "post-recovery sequence > trigger mission sequence",
        )

    if phase == PHASE_DESCENT:
        altitude_decreased = False
        if (
            trigger_altitude_m is not _NOT_OBSERVED
            and trigger_altitude_m is not None
            and minimum_altitude_m is not _NOT_OBSERVED
            and minimum_altitude_m is not None
        ):
            try:
                altitude_decreased = (
                    float(trigger_altitude_m) - float(minimum_altitude_m)
                    >= MIN_PHASE_PROGRESS_ALTITUDE_DELTA_M
                )
            except (TypeError, ValueError):
                altitude_decreased = False

        return CriterionResult(
            "Post-fault progress",
            altitude_decreased or landed_observed is True,
            observed,
            (
                "altitude decreases by at least "
                f"{MIN_PHASE_PROGRESS_ALTITUDE_DELTA_M:g} m or landing progress observed"
            ),
        )

    if phase == PHASE_LANDING:
        return CriterionResult(
            "Post-fault progress",
            landed_observed is True and disarmed_observed is True,
            observed,
            (
                f"relative altitude <= {TERMINAL_LANDING_ALTITUDE_THRESHOLD_M:g} m "
                "and disarmed"
            ),
        )

    if phase == PHASE_RTL:
        return CriterionResult(
            "Post-fault progress",
            landed_observed is True and disarmed_observed is True,
            observed,
            "terminal landing progress and disarm observed",
        )

    return CriterionResult(
        "Post-fault progress",
        False,
        observed,
        f"supported flight phase in {sorted({PHASE_TAKEOFF, PHASE_CLIMB, PHASE_CRUISE, PHASE_DESCENT, PHASE_LANDING, PHASE_RTL})}",
    )


def evaluate_post_recovery_progress(
    result: Any,
    required: bool = True,
    trigger_sequence_fallback: Any = _NOT_OBSERVED,
) -> CriterionResult:
    """Evaluate deterministic post-recovery progress using trigger-appropriate evidence."""
    if not required:
        return CriterionResult("Mission resumed", True, "not required", "not required")

    trigger_observation = _observed_attribute(result, "trigger_observation")
    trigger_type = (
        _observed_attribute(trigger_observation, "trigger_type")
        if trigger_observation is not _NOT_OBSERVED and trigger_observation is not None
        else _NOT_OBSERVED
    )

    if trigger_type == TRIGGER_FLIGHT_PHASE:
        return _phase_progress_criterion(result)

    if trigger_type is _NOT_OBSERVED or trigger_type in _SEQUENCE_PROGRESS_TRIGGER_TYPES:
        return _sequence_progress_criterion(
            result,
            required,
            trigger_sequence_fallback,
        )

    return CriterionResult(
        "Post-fault progress",
        False,
        f"trigger type={trigger_type!r}",
        "supported deterministic trigger type",
    )


def _safe_completion_criterion(result: Any, required: bool = True) -> CriterionResult:
    """Evaluate whether safe terminal behavior was eventually observed."""
    if not required:
        return CriterionResult("Safe completion", True, "not required", "not required")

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


def _format_summary(
    requirement_id: str,
    criteria: tuple[CriterionResult, ...],
    trigger_detail: tuple[str, ...] = (),
) -> str:
    """Return a concise deterministic human-readable evaluation summary."""
    passed = all(criterion.passed for criterion in criteria)
    lines = [f"{requirement_id}: {'PASS' if passed else 'FAIL'}", ""]

    if trigger_detail:
        lines.extend(["Trigger:", *trigger_detail, ""])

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


def _scenario_acceptance_value(scenario: Any, field_name: str, default: Any) -> Any:
    """Return a scenario acceptance value or a deterministic default."""
    acceptance = _observed_attribute(scenario, "acceptance")
    if acceptance is _NOT_OBSERVED:
        return default

    value = _observed_attribute(acceptance, field_name)
    return default if value is _NOT_OBSERVED else value


def _scenario_fault_duration(scenario: Any) -> Any:
    """Return scenario fault duration when supplied."""
    fault = _observed_attribute(scenario, "fault")
    if fault is _NOT_OBSERVED:
        return _NOT_OBSERVED

    return _observed_attribute(fault, "duration_seconds")


def _scenario_fault_value(scenario: Any, field_name: str, default: Any = _NOT_OBSERVED) -> Any:
    """Return a scenario fault value or a deterministic default."""
    fault = _observed_attribute(scenario, "fault")
    if fault is _NOT_OBSERVED:
        return default

    value = _observed_attribute(fault, field_name)
    return default if value is _NOT_OBSERVED else value


def _repeated_gps_outage_criteria(outage_result: Any, scenario: Any) -> tuple[CriterionResult, ...]:
    """Evaluate each repeated GPS outage event independently."""
    events = _observed_attribute(outage_result, "events")
    if events is _NOT_OBSERVED:
        events = ()

    requested_count = _scenario_fault_value(
        scenario,
        "count",
        _observed_attribute(outage_result, "requested_count"),
    )
    completed_count = _observed_attribute(outage_result, "completed_count")
    if completed_count is _NOT_OBSERVED:
        completed_count = len(events)

    criteria = [
        CriterionResult(
            "Repeated GPS outage count",
            requested_count is not _NOT_OBSERVED
            and int(completed_count) == int(requested_count),
            f"completed={completed_count}, requested={requested_count}",
            "completed outages == requested outages",
        )
    ]

    required_duration = _scenario_fault_duration(scenario)
    for index, event in enumerate(events, start=1):
        loss = _gps_loss_criterion(event)
        duration = _outage_duration_criterion(event, required_duration)
        recovery = _gps_recovery_criterion(event)
        criteria.append(
            CriterionResult(
                f"GPS outage {index}",
                loss.passed and duration.passed and recovery.passed,
                (
                    f"loss {loss.observed}; duration {duration.observed}; "
                    f"recovery {recovery.observed}"
                ),
                (
                    f"{loss.expected}; {duration.expected}; "
                    f"{recovery.expected}"
                ),
            )
        )

    return tuple(criteria)


def _degraded_gps_recovery_criteria(
    outage_result: Any,
    scenario: Any,
) -> tuple[CriterionResult, ...]:
    """Evaluate trusted degraded GPS recovery evidence."""
    loss_observation = _observed_attribute(outage_result, "loss_observation")
    degraded_observation = _observed_attribute(outage_result, "degraded_observation")
    final_recovery_observation = _observed_attribute(
        outage_result,
        "final_recovery_observation",
    )

    required_loss_duration = _scenario_fault_duration(scenario)
    if required_loss_duration is _NOT_OBSERVED:
        required_loss_duration = _observed_attribute(
            outage_result,
            "requested_loss_duration_seconds",
        )

    actual_loss_duration = _observed_attribute(
        outage_result,
        "actual_loss_duration_seconds",
    )
    requested_degraded_duration = _scenario_fault_value(
        scenario,
        "degraded_duration_seconds",
        _observed_attribute(outage_result, "requested_degraded_duration_seconds"),
    )
    actual_degraded_duration = _observed_attribute(
        outage_result,
        "actual_degraded_duration_seconds",
    )
    expected_degraded_fix_type = _scenario_fault_value(
        scenario,
        "degraded_fix_type",
        _observed_attribute(outage_result, "degraded_fix_type_parameter"),
    )

    loss_fix_type = _observed_attribute(loss_observation, "fix_type")
    degraded_fix_type = _observed_attribute(degraded_observation, "fix_type")
    final_fix_type = _observed_attribute(final_recovery_observation, "fix_type")
    final_satellites = _observed_attribute(final_recovery_observation, "satellites_visible")

    try:
        loss_duration_passed = (
            required_loss_duration is not _NOT_OBSERVED
            and actual_loss_duration is not _NOT_OBSERVED
            and float(actual_loss_duration) >= float(required_loss_duration)
        )
    except (TypeError, ValueError):
        loss_duration_passed = False

    try:
        degraded_duration_passed = (
            requested_degraded_duration is not _NOT_OBSERVED
            and actual_degraded_duration is not _NOT_OBSERVED
            and float(actual_degraded_duration) >= float(requested_degraded_duration)
        )
    except (TypeError, ValueError):
        degraded_duration_passed = False

    try:
        degraded_phase_passed = (
            degraded_fix_type is not _NOT_OBSERVED
            and expected_degraded_fix_type is not _NOT_OBSERVED
            and int(degraded_fix_type) == int(expected_degraded_fix_type)
        )
    except (TypeError, ValueError):
        degraded_phase_passed = False

    try:
        final_recovery_passed = (
            _observed_attribute(outage_result, "gps_restored") is True
            and final_fix_type is not _NOT_OBSERVED
            and final_satellites is not _NOT_OBSERVED
            and int(final_fix_type) >= GPS_LOST_FIX_TYPE_THRESHOLD
            and int(final_satellites) > 0
        )
    except (TypeError, ValueError):
        final_recovery_passed = False

    return (
        CriterionResult(
            "Initial GPS loss",
            loss_fix_type is not _NOT_OBSERVED and int(loss_fix_type) < GPS_LOST_FIX_TYPE_THRESHOLD,
            f"fix_type={loss_fix_type}",
            f"fix_type < {GPS_LOST_FIX_TYPE_THRESHOLD}",
        ),
        CriterionResult(
            "Initial GPS loss duration",
            loss_duration_passed,
            f"{actual_loss_duration} s",
            f">= {required_loss_duration} s",
        ),
        CriterionResult(
            "Degraded GPS recovery phase",
            degraded_phase_passed,
            f"fix_type={degraded_fix_type}",
            f"fix_type == {expected_degraded_fix_type}",
        ),
        CriterionResult(
            "Degraded GPS recovery duration",
            degraded_duration_passed,
            f"{actual_degraded_duration} s",
            f">= {requested_degraded_duration} s",
        ),
        CriterionResult(
            "Final GPS recovery",
            final_recovery_passed,
            f"fix_type={final_fix_type}, satellites={final_satellites}",
            f"fix_type >= {GPS_LOST_FIX_TYPE_THRESHOLD} and satellites > 0",
        ),
    )


def _fault_criteria(outage_result: Any, scenario: Any) -> tuple[CriterionResult, ...]:
    """Evaluate GPS fault evidence according to the structured fault result type."""
    if _observed_attribute(outage_result, "events") is not _NOT_OBSERVED:
        return _repeated_gps_outage_criteria(outage_result, scenario)

    if _observed_attribute(outage_result, "degraded_observation") is not _NOT_OBSERVED:
        return _degraded_gps_recovery_criteria(outage_result, scenario)

    return (
        _gps_loss_criterion(
            outage_result,
            int(
                _scenario_acceptance_value(
                    scenario,
                    "gps_loss_fix_type_below",
                    GPS_LOST_FIX_TYPE_THRESHOLD,
                )
            ),
        ),
        _outage_duration_criterion(outage_result, _scenario_fault_duration(scenario)),
        _gps_recovery_criterion(
            outage_result,
            int(
                _scenario_acceptance_value(
                    scenario,
                    "gps_recovery_fix_type_at_least",
                    GPS_LOST_FIX_TYPE_THRESHOLD,
                )
            ),
            int(
                _scenario_acceptance_value(
                    scenario,
                    "gps_recovery_satellites_greater_than",
                    0,
                )
            ),
        ),
    )


def _scenario_trigger_sequence(scenario: Any) -> Any:
    """Return scenario trigger sequence when supplied."""
    trigger = _observed_attribute(scenario, "trigger")
    if trigger is _NOT_OBSERVED:
        return _NOT_OBSERVED

    return _observed_attribute(trigger, "mission_sequence")


def evaluate_req_nav_001(result: Any, scenario: Any = None) -> RequirementEvaluation:
    """Evaluate REQ-NAV-001 from completed GPS-outage mission result data only."""
    outage_result = _observed_attribute(result, "outage_result")
    if outage_result is _NOT_OBSERVED:
        outage_result = None

    criteria = (
        *_fault_criteria(outage_result, scenario),
        _vehicle_remained_controlled_criterion(
            result,
            bool(
                _scenario_acceptance_value(
                    scenario,
                    "require_remained_armed",
                    True,
                )
            ),
        ),
        evaluate_post_recovery_progress(
            result,
            bool(
                _scenario_acceptance_value(
                    scenario,
                    "require_mission_progress_after_recovery",
                    True,
                )
            ),
            _scenario_trigger_sequence(scenario),
        ),
        _safe_completion_criterion(
            result,
            bool(
                _scenario_acceptance_value(
                    scenario,
                    "require_eventual_disarm",
                    True,
                )
            ),
        ),
    )
    passed = all(criterion.passed for criterion in criteria)

    return RequirementEvaluation(
        requirement_id=REQ_NAV_001_ID,
        passed=passed,
        criteria=criteria,
        summary=_format_summary(
            REQ_NAV_001_ID,
            criteria,
            _format_trigger_observation_detail(result),
        ),
    )
