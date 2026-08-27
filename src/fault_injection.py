"""SITL-specific MAVLink fault injection helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


SIM_GPS_FIXTYPE_PARAMETER = "SIM_GPS1_FIXTYPE"
SIM_GPS_LOSS_FIXTYPE = 1.0
MAV_PARAM_TYPE_REAL32 = 9
DEFAULT_PARAMETER_TIMEOUT_SECONDS = 10.0
GPS_LOST_FIX_TYPE_THRESHOLD = 3


class SimParameterTimeoutError(TimeoutError):
    """Raised when a SIM parameter change is not confirmed before timeout."""


class GpsTelemetryTimeoutError(TimeoutError):
    """Raised when expected GPS telemetry state is not observed before timeout."""


@dataclass(frozen=True)
class GpsTelemetryObservation:
    """Observed GPS_RAW_INT state."""

    fix_type: int
    satellites_visible: int


@dataclass(frozen=True)
class GpsOutageResult:
    """Result from a controlled simulated GPS outage."""

    requested_duration_seconds: float
    original_fix_type_parameter: float
    injected_fix_type_parameter: float
    restored_fix_type_parameter: float
    observed_loss_fix_type: int
    observed_loss_satellites: int
    recovered_fix_type: int
    recovered_satellites: int
    gps_restored: bool
    actual_outage_duration_seconds: float


def _deadline(timeout_seconds: float, *, time_provider: Any = time) -> float:
    """Return a monotonic deadline for a bounded wait."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than 0.")

    return time_provider.monotonic() + timeout_seconds


def _remaining_seconds(deadline: float, timeout_message: str, *, time_provider: Any = time) -> float:
    """Return remaining time or raise a clear timeout exception."""
    remaining = deadline - time_provider.monotonic()
    if remaining <= 0:
        raise SimParameterTimeoutError(timeout_message)

    return remaining


def _target_system(connection: Any) -> int:
    """Return the MAVLink target system ID from a connection."""
    target_system = getattr(connection, "target_system", None)
    if target_system is None:
        raise RuntimeError("MAVLink connection is missing target_system.")

    return int(target_system)


def _target_component(connection: Any) -> int:
    """Return the MAVLink target component ID from a connection."""
    target_component = getattr(connection, "target_component", None)
    if target_component is None:
        raise RuntimeError("MAVLink connection is missing target_component.")

    return int(target_component)


def _mav_sender(connection: Any) -> Any:
    """Return the connection's MAVLink sender object."""
    mav = getattr(connection, "mav", None)
    if mav is None:
        raise RuntimeError("MAVLink connection is missing mav sender.")

    return mav


def _parameter_id_matches(message: Any, parameter_name: str) -> bool:
    """Return whether a PARAM_VALUE message confirms the requested parameter."""
    parameter_id = getattr(message, "param_id", None)
    if parameter_id is None:
        return False

    if isinstance(parameter_id, bytes):
        observed_name = parameter_id.decode("ascii", errors="ignore")
    else:
        observed_name = str(parameter_id)

    return observed_name.rstrip("\x00") == parameter_name


def _parameter_value_matches(message: Any, requested_value: float) -> bool:
    """Return whether a PARAM_VALUE message reports the requested value."""
    parameter_value = getattr(message, "param_value", None)
    if parameter_value is None:
        return False

    return abs(float(parameter_value) - float(requested_value)) <= 1e-6


def read_sim_parameter(
    connection: Any,
    parameter_name: str,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    time_provider: Any = time,
) -> float:
    """Read a SITL simulation parameter with PARAM_REQUEST_READ confirmation."""
    if not parameter_name:
        raise ValueError("parameter_name must not be empty.")
    if len(parameter_name.encode("ascii")) > 16:
        raise ValueError("MAVLink parameter names must be 16 ASCII bytes or fewer.")

    timeout_message = (
        f"SIM parameter {parameter_name} could not be read within "
        f"{timeout_seconds:g} seconds."
    )

    mav = _mav_sender(connection)
    target_system = _target_system(connection)
    target_component = _target_component(connection)
    parameter_id = parameter_name.encode("ascii")
    deadline = _deadline(timeout_seconds, time_provider=time_provider)

    while True:
        timeout = _remaining_seconds(
            deadline,
            timeout_message,
            time_provider=time_provider,
        )

        mav.param_request_read_send(
            target_system,
            target_component,
            parameter_id,
            -1,
        )

        message = connection.recv_match(
            type="PARAM_VALUE",
            blocking=True,
            timeout=timeout,
        )
        if message is None:
            raise SimParameterTimeoutError(timeout_message)

        if _parameter_id_matches(message, parameter_name):
            parameter_value = getattr(message, "param_value", None)
            if parameter_value is None:
                raise RuntimeError(
                    f"MAVLink PARAM_VALUE for {parameter_name} missing param_value."
                )

            return float(parameter_value)


def set_sim_parameter(
    connection: Any,
    parameter_name: str,
    value: float,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    time_provider: Any = time,
) -> None:
    """Set a SITL simulation parameter and wait for PARAM_VALUE confirmation."""
    if not parameter_name:
        raise ValueError("parameter_name must not be empty.")
    if len(parameter_name.encode("ascii")) > 16:
        raise ValueError("MAVLink parameter names must be 16 ASCII bytes or fewer.")

    timeout_message = (
        f"SIM parameter {parameter_name} was not confirmed as {value:g} "
        f"within {timeout_seconds:g} seconds."
    )

    mav = _mav_sender(connection)
    target_system = _target_system(connection)
    target_component = _target_component(connection)
    parameter_id = parameter_name.encode("ascii")

    mav.param_set_send(
        target_system,
        target_component,
        parameter_id,
        float(value),
        MAV_PARAM_TYPE_REAL32,
    )

    deadline = _deadline(timeout_seconds, time_provider=time_provider)

    while True:
        timeout = _remaining_seconds(
            deadline,
            timeout_message,
            time_provider=time_provider,
        )

        mav.param_request_read_send(
            target_system,
            target_component,
            parameter_id,
            -1,
        )

        message = connection.recv_match(
            type="PARAM_VALUE",
            blocking=True,
            timeout=timeout,
        )
        if message is None:
            raise SimParameterTimeoutError(timeout_message)

        if _parameter_id_matches(message, parameter_name) and _parameter_value_matches(
            message,
            value,
        ):
            return


def disable_simulated_gps(
    connection: Any,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    time_provider: Any = time,
) -> None:
    """Degrade SITL GPS by forcing SIM_GPS1_FIXTYPE to the loss value."""
    if progress_callback is not None:
        progress_callback(f"Injecting GPS fix type: {SIM_GPS_LOSS_FIXTYPE:g}")

    set_sim_parameter(
        connection,
        SIM_GPS_FIXTYPE_PARAMETER,
        SIM_GPS_LOSS_FIXTYPE,
        timeout_seconds,
        time_provider=time_provider,
    )


def restore_simulated_gps(
    connection: Any,
    fix_type_parameter: float,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    time_provider: Any = time,
) -> None:
    """Restore SITL GPS by returning SIM_GPS1_FIXTYPE to its saved value."""
    if progress_callback is not None:
        progress_callback(
            f"Restoring {SIM_GPS_FIXTYPE_PARAMETER} to {fix_type_parameter:g}"
        )

    set_sim_parameter(
        connection,
        SIM_GPS_FIXTYPE_PARAMETER,
        fix_type_parameter,
        timeout_seconds,
        time_provider=time_provider,
    )


def _gps_observation(message: Any) -> GpsTelemetryObservation:
    """Return GPS telemetry values from GPS_RAW_INT."""
    fix_type = getattr(message, "fix_type", None)
    satellites_visible = getattr(message, "satellites_visible", None)
    if fix_type is None:
        raise RuntimeError("MAVLink GPS_RAW_INT message missing fix_type.")
    if satellites_visible is None:
        raise RuntimeError("MAVLink GPS_RAW_INT message missing satellites_visible.")

    return GpsTelemetryObservation(
        fix_type=int(fix_type),
        satellites_visible=int(satellites_visible),
    )


def wait_for_gps_loss(
    connection: Any,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    time_provider: Any = time,
) -> GpsTelemetryObservation:
    """Wait until GPS_RAW_INT telemetry confirms GPS loss."""
    timeout_message = (
        f"GPS loss was not observed in GPS_RAW_INT within {timeout_seconds:g} seconds."
    )
    deadline = _deadline(timeout_seconds, time_provider=time_provider)

    while True:
        remaining = deadline - time_provider.monotonic()
        if remaining <= 0:
            raise GpsTelemetryTimeoutError(timeout_message)

        message = connection.recv_match(
            type="GPS_RAW_INT",
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            raise GpsTelemetryTimeoutError(timeout_message)

        observation = _gps_observation(message)
        if observation.fix_type < GPS_LOST_FIX_TYPE_THRESHOLD:
            if progress_callback is not None:
                progress_callback(
                    f"GPS loss confirmed: fix_type={observation.fix_type}, "
                    f"satellites={observation.satellites_visible}"
                )
            return observation


def wait_for_gps_recovery(
    connection: Any,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    time_provider: Any = time,
) -> GpsTelemetryObservation:
    """Wait until GPS_RAW_INT telemetry confirms GPS recovery."""
    timeout_message = (
        f"GPS recovery was not observed in GPS_RAW_INT within {timeout_seconds:g} seconds."
    )
    deadline = _deadline(timeout_seconds, time_provider=time_provider)

    while True:
        remaining = deadline - time_provider.monotonic()
        if remaining <= 0:
            raise GpsTelemetryTimeoutError(timeout_message)

        message = connection.recv_match(
            type="GPS_RAW_INT",
            blocking=True,
            timeout=remaining,
        )
        if message is None:
            raise GpsTelemetryTimeoutError(timeout_message)

        observation = _gps_observation(message)
        if (
            observation.fix_type >= GPS_LOST_FIX_TYPE_THRESHOLD
            and observation.satellites_visible > 0
        ):
            if progress_callback is not None:
                progress_callback(
                    f"GPS recovery confirmed: fix_type={observation.fix_type}, "
                    f"satellites={observation.satellites_visible}"
                )
            return observation


def inject_gps_outage(
    connection: Any,
    duration_seconds: float = 5.0,
    timeout_seconds: float = DEFAULT_PARAMETER_TIMEOUT_SECONDS,
    *,
    progress_callback: Optional[Callable[[str], None]] = None,
    time_provider: Any = time,
    sleeper: Callable[[float], None] = time.sleep,
) -> GpsOutageResult:
    """Force degraded GPS fix type for a bounded duration, then restore and verify."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than 0.")

    original_fix_type_parameter: Optional[float] = None
    restored_fix_type_parameter: Optional[float] = None
    outage_started_at = 0.0
    loss_observation: Optional[GpsTelemetryObservation] = None

    try:
        original_fix_type_parameter = read_sim_parameter(
            connection,
            SIM_GPS_FIXTYPE_PARAMETER,
            timeout_seconds,
            time_provider=time_provider,
        )
        if progress_callback is not None:
            progress_callback(
                f"Original {SIM_GPS_FIXTYPE_PARAMETER}: {original_fix_type_parameter:g}"
            )

        disable_simulated_gps(
            connection,
            timeout_seconds,
            progress_callback=progress_callback,
            time_provider=time_provider,
        )

        loss_observation = wait_for_gps_loss(
            connection,
            timeout_seconds,
            progress_callback=progress_callback,
            time_provider=time_provider,
        )

        outage_started_at = time_provider.monotonic()
        if progress_callback is not None:
            progress_callback(f"Holding GPS outage for {duration_seconds:.1f} seconds")

        outage_deadline = outage_started_at + duration_seconds
        while time_provider.monotonic() < outage_deadline:
            sleeper(max(0.0, outage_deadline - time_provider.monotonic()))

        restore_simulated_gps(
            connection,
            original_fix_type_parameter,
            timeout_seconds,
            progress_callback=progress_callback,
            time_provider=time_provider,
        )
        restored_fix_type_parameter = original_fix_type_parameter

        recovery_observation = wait_for_gps_recovery(
            connection,
            timeout_seconds,
            progress_callback=progress_callback,
            time_provider=time_provider,
        )

        return GpsOutageResult(
            requested_duration_seconds=duration_seconds,
            original_fix_type_parameter=original_fix_type_parameter,
            injected_fix_type_parameter=SIM_GPS_LOSS_FIXTYPE,
            restored_fix_type_parameter=restored_fix_type_parameter,
            observed_loss_fix_type=loss_observation.fix_type,
            observed_loss_satellites=loss_observation.satellites_visible,
            recovered_fix_type=recovery_observation.fix_type,
            recovered_satellites=recovery_observation.satellites_visible,
            gps_restored=True,
            actual_outage_duration_seconds=time_provider.monotonic() - outage_started_at,
        )
    finally:
        if (
            original_fix_type_parameter is not None
            and restored_fix_type_parameter is None
        ):
            restore_simulated_gps(
                connection,
                original_fix_type_parameter,
                timeout_seconds,
                progress_callback=progress_callback,
                time_provider=time_provider,
            )
