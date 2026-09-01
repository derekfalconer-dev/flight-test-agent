import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import yaml

from src import campaign


REQUIREMENT_ID = "REQ-NAV-001"
REQUIREMENT_TEXT = (
    "During an autonomous mission, a 5-second GPS loss shall not cause loss of "
    "the vehicle and the mission shall resume after GPS restoration."
)


def direct_executable_case_data(**overrides):
    data = {
        "id": "direct-5s-gps-loss",
        "title": "Direct 5-second GPS loss verification",
        "category": campaign.VERIFICATION_CASE,
        "trigger": {
            "type": campaign.TRUSTED_TRIGGER_MISSION_SEQUENCE,
            "mission_sequence": 2,
            "description": "Inject during the configured mission sequence.",
        },
        "fault": {
            "type": campaign.TRUSTED_FAULT_GPS_FIX_LOSS,
            "duration_seconds": 5.0,
            "injected_fix_type": 1,
            "description": "Simulate GPS fix loss for five seconds.",
        },
        "acceptance": {
            "capabilities": [
                campaign.ACCEPTANCE_GPS_LOSS_OBSERVED,
                campaign.ACCEPTANCE_GPS_RECOVERY,
                campaign.ACCEPTANCE_REMAINED_ARMED,
                campaign.ACCEPTANCE_MISSION_PROGRESS_AFTER_RECOVERY,
                campaign.ACCEPTANCE_EVENTUAL_DISARM,
            ]
        },
        "rationale": "Directly verifies the requirement with trusted primitives.",
    }
    data.update(overrides)
    return data


def mid_leg_case_data(**overrides):
    data = direct_executable_case_data(
        id="mid-leg-outage",
        title="Mid-leg GPS outage",
        category=campaign.CHARACTERIZATION_CASE,
        trigger={
            "type": campaign.TRUSTED_TRIGGER_MISSION_SEQUENCE,
            "mission_sequence": 3,
            "description": "Approximate a mid-leg outage using a mission sequence.",
        },
        rationale="Characterizes behavior away from waypoint boundaries.",
    )
    data.update(overrides)
    return data


def longer_duration_case_data(**overrides):
    data = direct_executable_case_data(
        id="longer-duration-outage",
        title="Longer-duration GPS outage",
        category=campaign.CHARACTERIZATION_CASE,
        fault={
            "type": campaign.TRUSTED_FAULT_GPS_FIX_LOSS,
            "duration_seconds": 15.0,
            "injected_fix_type": 1,
            "description": "Simulate a longer GPS fix loss.",
        },
        rationale="Characterizes margin beyond the required five seconds.",
    )
    data.update(overrides)
    return data


def flight_phase_case_data(phase, **overrides):
    data = direct_executable_case_data(
        id=f"{phase}-outage",
        title=f"GPS loss during {phase}",
        category=campaign.CHARACTERIZATION_CASE,
        trigger={
            "type": campaign.PROPOSED_TRIGGER_FLIGHT_PHASE,
            "mission_sequence": None,
            "phase": phase,
            "description": f"Inject during {phase}.",
        },
        rationale=f"Characterizes behavior during {phase}.",
    )
    data.update(overrides)
    return data


def between_waypoints_case_data(**overrides):
    data = direct_executable_case_data(
        id="mid-leg-outage",
        title="Mid-leg GPS outage",
        category=campaign.CHARACTERIZATION_CASE,
        trigger={
            "type": campaign.PROPOSED_TRIGGER_BETWEEN_WAYPOINTS,
            "from_sequence": 2,
            "to_sequence": 3,
            "progress_fraction": 0.5,
            "description": "Inject halfway between waypoints.",
        },
        rationale="Characterizes true mid-leg behavior.",
    )
    data.update(overrides)
    return data


def unsupported_trigger_case_data(**overrides):
    data = {
        "id": "waypoint-transition-outage",
        "title": "Waypoint-transition GPS outage",
        "category": campaign.CHARACTERIZATION_CASE,
        "trigger": {
            "type": campaign.PROPOSED_TRIGGER_WAYPOINT_TRANSITION,
            "mission_sequence": None,
            "description": "Inject exactly while transitioning between waypoints.",
        },
        "fault": {
            "type": campaign.TRUSTED_FAULT_GPS_FIX_LOSS,
            "duration_seconds": 5.0,
            "injected_fix_type": 1,
            "description": "Simulate GPS fix loss.",
        },
        "acceptance": {
            "capabilities": [
                campaign.ACCEPTANCE_GPS_LOSS_OBSERVED,
                campaign.ACCEPTANCE_GPS_RECOVERY,
                campaign.ACCEPTANCE_MISSION_PROGRESS_AFTER_RECOVERY,
            ]
        },
        "rationale": "Characterizes timing sensitivity near waypoint changes.",
    }
    data.update(overrides)
    return data


def repeated_fault_case_data(**overrides):
    data = unsupported_fault_case_data(
        campaign.TRUSTED_FAULT_REPEATED_GPS_LOSS,
        id="repeated-outage",
        title="Repeated GPS outage",
        rationale="Characterizes robustness to repeated outages.",
    )
    data["fault"] = {
        "type": campaign.TRUSTED_FAULT_REPEATED_GPS_LOSS,
        "duration_seconds": 5.0,
        "injected_fix_type": None,
        "count": 3,
        "recovery_interval_seconds": 30.0,
        "degraded_fix_type": None,
        "degraded_duration_seconds": None,
        "description": "Inject three GPS outages.",
    }
    data.update(overrides)
    return data


def degraded_fault_case_data(**overrides):
    data = unsupported_fault_case_data(
        campaign.TRUSTED_FAULT_DEGRADED_GPS_RECOVERY,
        id="degraded-recovery",
        title="Degraded GPS recovery",
        rationale="Characterizes degraded GPS recovery behavior.",
    )
    data["fault"] = {
        "type": campaign.TRUSTED_FAULT_DEGRADED_GPS_RECOVERY,
        "duration_seconds": 5.0,
        "injected_fix_type": None,
        "count": None,
        "recovery_interval_seconds": None,
        "degraded_fix_type": 2,
        "degraded_duration_seconds": 5.0,
        "description": "Restore through a trusted degraded fix type.",
    }
    data.update(overrides)
    return data


def unsupported_fault_case_data(fault_type=campaign.PROPOSED_FAULT_STEADY_WIND, **overrides):
    data = {
        "id": "steady-wind",
        "title": "Steady wind disturbance",
        "category": campaign.CHARACTERIZATION_CASE,
        "trigger": {
            "type": campaign.TRUSTED_TRIGGER_MISSION_SEQUENCE,
            "mission_sequence": 3,
            "description": "Inject after the mission has progressed.",
        },
        "fault": {
            "type": fault_type,
            "duration_seconds": 5.0,
            "injected_fix_type": None,
            "count": None,
            "recovery_interval_seconds": None,
            "description": "Apply an unsupported wind disturbance.",
        },
        "acceptance": {
            "capabilities": [
                campaign.ACCEPTANCE_GPS_LOSS_OBSERVED,
                campaign.ACCEPTANCE_GPS_RECOVERY,
            ]
        },
        "rationale": "Characterizes behavior under an unsupported fault concept.",
    }
    data.update(overrides)
    return data


def model_data_with_cases(*cases):
    return {"test_cases": list(cases)}


class FakePlanner:
    def __init__(self, campaign_definition):
        self.campaign_definition = campaign_definition
        self.calls = []

    def generate(self, requirement_id, requirement_text):
        self.calls.append((requirement_id, requirement_text))
        return self.campaign_definition


class FailPlanner:
    def generate(self, requirement_id, requirement_text):
        raise AssertionError("provider must not be invoked when --input-json is used")


class CampaignTests(unittest.TestCase):
    def test_build_campaign_separates_verification_and_characterization_cases(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                direct_executable_case_data(),
                unsupported_trigger_case_data(),
            ),
        )

        self.assertEqual(REQUIREMENT_ID, result.requirement_id)
        self.assertEqual(REQUIREMENT_TEXT, result.requirement_text)
        self.assertEqual(1, len(result.verification_cases))
        self.assertEqual(1, len(result.characterization_cases))
        self.assertEqual(
            "direct-5s-gps-loss",
            result.verification_cases[0].case_id,
        )
        self.assertEqual(
            "waypoint-transition-outage",
            result.characterization_cases[0].case_id,
        )

    def test_req_nav_001_style_campaign_can_include_executable_and_blocked_cases(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                direct_executable_case_data(),
                mid_leg_case_data(),
                unsupported_trigger_case_data(),
                unsupported_trigger_case_data(
                    id="takeoff-climb-outage",
                    title="Takeoff/climb GPS outage",
                    trigger={
                        "type": "takeoff_climb",
                        "mission_sequence": None,
                        "description": "Inject during takeoff and climb.",
                    },
                ),
                unsupported_trigger_case_data(
                    id="landing-outage",
                    title="Landing GPS outage",
                    trigger={
                        "type": "landing_phase",
                        "mission_sequence": None,
                        "description": "Inject during landing.",
                    },
                ),
                unsupported_trigger_case_data(
                    id="rtl-outage",
                    title="RTL GPS outage",
                    trigger={
                        "type": "rtl_phase",
                        "mission_sequence": None,
                        "description": "Inject during return-to-launch.",
                    },
                ),
                longer_duration_case_data(),
                repeated_fault_case_data(),
                direct_executable_case_data(
                    id="degraded-recovery",
                    title="Degraded GPS recovery",
                    category=campaign.CHARACTERIZATION_CASE,
                    acceptance={
                        "capabilities": [
                            campaign.ACCEPTANCE_GPS_LOSS_OBSERVED,
                            "degraded_recovery",
                        ]
                    },
                    rationale="Characterizes degraded recovery behavior.",
                ),
            ),
        )

        all_cases = result.verification_cases + result.characterization_cases
        self.assertEqual(9, len(all_cases))
        self.assertEqual(campaign.EXECUTABLE, all_cases[0].executable_status)
        self.assertEqual(campaign.EXECUTABLE, all_cases[1].executable_status)
        self.assertEqual(campaign.EXECUTABLE, all_cases[6].executable_status)
        self.assertEqual(campaign.EXECUTABLE, all_cases[7].executable_status)

        blocked_case_ids = {
            case.case_id
            for case in all_cases
            if case.executable_status == campaign.BLOCKED
        }
        self.assertEqual(
            {
                "waypoint-transition-outage",
                "takeoff-climb-outage",
                "landing-outage",
                "rtl-outage",
                "degraded-recovery",
            },
            blocked_case_ids,
        )

    def test_local_classification_marks_trusted_case_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(direct_executable_case_data()),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.EXECUTABLE, case.executable_status)
        self.assertEqual((), case.missing_capabilities)
        self.assertEqual((), result.capability_gaps)

    def test_unknown_trigger_is_blocked_with_missing_capability(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(unsupported_trigger_case_data()),
        )

        case = result.characterization_cases[0]
        self.assertEqual(campaign.BLOCKED, case.executable_status)
        self.assertEqual(("waypoint_transition mission_sequence",), case.missing_capabilities)
        self.assertEqual(
            "waypoint_transition mission_sequence",
            result.capability_gaps[0].capability,
        )
        self.assertEqual(
            ("waypoint-transition-outage",),
            result.capability_gaps[0].case_ids,
        )

    def test_unknown_fault_is_blocked_with_missing_capability(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(unsupported_fault_case_data()),
        )

        case = result.characterization_cases[0]
        self.assertEqual(campaign.BLOCKED, case.executable_status)
        self.assertEqual(("steady_wind fault",), case.missing_capabilities)

    def test_unknown_acceptance_capability_is_blocked(self):
        data = direct_executable_case_data(
            acceptance={
                "capabilities": [
                    campaign.ACCEPTANCE_GPS_LOSS_OBSERVED,
                    "cross_track_error_bound",
                ]
            }
        )

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(data),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.BLOCKED, case.executable_status)
        self.assertEqual(
            ("cross_track_error_bound acceptance",),
            case.missing_capabilities,
        )

    def test_model_cannot_supply_or_override_executable_status(self):
        data = direct_executable_case_data()
        data["status"] = campaign.BLOCKED

        with self.assertRaisesRegex(
            campaign.CampaignModelOutputValidationError,
            "Unsupported field.*status",
        ):
            campaign.build_campaign_definition_from_model_data(
                REQUIREMENT_ID,
                REQUIREMENT_TEXT,
                model_data_with_cases(data),
            )

    def test_duplicate_case_ids_are_rejected(self):
        with self.assertRaisesRegex(
            campaign.CampaignModelOutputValidationError,
            "unique",
        ):
            campaign.build_campaign_definition_from_model_data(
                REQUIREMENT_ID,
                REQUIREMENT_TEXT,
                model_data_with_cases(
                    direct_executable_case_data(id="duplicate"),
                    unsupported_trigger_case_data(id="duplicate"),
                ),
            )

    def test_missing_required_mission_sequence_blocks_trusted_trigger_case(self):
        data = direct_executable_case_data(
            trigger={
                "type": campaign.TRUSTED_TRIGGER_MISSION_SEQUENCE,
                "mission_sequence": None,
                "description": "Missing concrete mission sequence.",
            }
        )

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(data),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.BLOCKED, case.executable_status)
        self.assertEqual(
            ("mission_sequence value",),
            case.missing_capabilities,
        )

    def test_missing_required_duration_blocks_trusted_gps_fix_loss_case(self):
        data = direct_executable_case_data(
            fault={
                "type": campaign.TRUSTED_FAULT_GPS_FIX_LOSS,
                "duration_seconds": None,
                "injected_fix_type": 1,
                "description": "Missing concrete duration.",
            }
        )

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(data),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.BLOCKED, case.executable_status)
        self.assertEqual(
            ("gps_fix_loss duration_seconds",),
            case.missing_capabilities,
        )

    def test_summarize_capability_gaps_counts_cases(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                unsupported_trigger_case_data(id="transition-a"),
                unsupported_trigger_case_data(id="transition-b"),
                unsupported_fault_case_data(id="wind-a"),
            ),
        )

        gaps = {gap.capability: gap for gap in result.capability_gaps}
        self.assertEqual(2, gaps["waypoint_transition mission_sequence"].count)
        self.assertEqual(
            ("transition-a", "transition-b"),
            gaps["waypoint_transition mission_sequence"].case_ids,
        )
        self.assertEqual(1, gaps["steady_wind fault"].count)
        self.assertEqual(("wind-a",), gaps["steady_wind fault"].case_ids)

    def test_executable_case_to_scenario_converts_only_executable_trusted_case(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(direct_executable_case_data()),
        )

        scenario = campaign.executable_case_to_scenario(
            result.verification_cases[0],
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
        )

        self.assertEqual(REQUIREMENT_ID, scenario.requirement_id)
        self.assertEqual(campaign.TRUSTED_MISSION_PATH, scenario.mission.path)
        self.assertEqual(2, scenario.trigger.mission_sequence)
        self.assertEqual(campaign.TRUSTED_FAULT_GPS_FIX_LOSS, scenario.fault.type)
        self.assertEqual(5.0, scenario.fault.duration_seconds)
        self.assertEqual(1, scenario.fault.injected_fix_type)
        self.assertTrue(scenario.acceptance.require_remained_armed)
        self.assertTrue(scenario.acceptance.require_mission_progress_after_recovery)
        self.assertTrue(scenario.acceptance.require_eventual_disarm)

    def test_executable_case_to_scenario_defaults_optional_injected_fix_type(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                direct_executable_case_data(
                    fault={
                        "type": campaign.TRUSTED_FAULT_GPS_FIX_LOSS,
                        "duration_seconds": 5.0,
                        "injected_fix_type": None,
                        "description": "Use the trusted default injected fix type.",
                    }
                )
            ),
        )

        scenario = campaign.executable_case_to_scenario(
            result.verification_cases[0],
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
        )

        self.assertEqual(campaign.DEFAULT_INJECTED_FIX_TYPE, scenario.fault.injected_fix_type)

    def test_blocked_case_cannot_be_converted_to_scenario(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(unsupported_trigger_case_data()),
        )

        with self.assertRaisesRegex(ValueError, "EXECUTABLE"):
            campaign.executable_case_to_scenario(
                result.characterization_cases[0],
                REQUIREMENT_ID,
                REQUIREMENT_TEXT,
            )

    def test_write_proposed_campaign_outputs_safe_yaml_for_human_review(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                direct_executable_case_data(),
                unsupported_trigger_case_data(),
            ),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "req_nav_001.proposed.yaml"
            campaign.write_proposed_campaign(result, output_path)

            written = yaml.safe_load(output_path.read_text(encoding="utf-8"))

        self.assertEqual(REQUIREMENT_ID, written["campaign"]["requirement_id"])
        self.assertTrue(written["campaign"]["human_review_required"])
        self.assertFalse(written["campaign"]["executed"])
        self.assertEqual(
            campaign.EXECUTABLE,
            written["verification_cases"][0]["status"],
        )
        self.assertEqual(
            campaign.BLOCKED,
            written["characterization_cases"][0]["status"],
        )
        self.assertEqual(
            "waypoint_transition mission_sequence",
            written["capability_backlog"][0]["capability"],
        )
        self.assertNotIn("execution_status", written["verification_cases"][0])

    def test_write_proposed_campaign_uses_human_review_card_format(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                direct_executable_case_data(),
                unsupported_trigger_case_data(),
            ),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "req_nav_001.proposed.yaml"
            campaign.write_proposed_campaign(result, output_path)
            serialized = output_path.read_text(encoding="utf-8")
            written = yaml.safe_load(serialized)

        self.assertEqual(REQUIREMENT_TEXT, written["campaign"]["requirement_text"])
        self.assertEqual(
            {
                "total_cases": 2,
                "executable": 1,
                "blocked": 1,
            },
            written["campaign"]["summary"],
        )

        executable_case = written["verification_cases"][0]
        blocked_case = written["characterization_cases"][0]
        self.assertNotIn("execution_status", executable_case)
        self.assertNotIn("execution_status", blocked_case)
        self.assertNotIn("blocked_by", executable_case)
        self.assertEqual(["waypoint_transition mission_sequence"], blocked_case["blocked_by"])

        self.assertIsInstance(executable_case["acceptance"], list)
        self.assertIn(campaign.ACCEPTANCE_GPS_LOSS_OBSERVED, executable_case["acceptance"])
        self.assertNotIn("from_sequence", executable_case["trigger"])
        self.assertNotIn("to_sequence", executable_case["trigger"])
        self.assertNotIn("progress_fraction", executable_case["trigger"])
        self.assertNotIn("phase", executable_case["trigger"])
        self.assertNotIn("description", executable_case["trigger"])
        self.assertNotIn("recovery_interval_seconds", executable_case["fault"])
        self.assertNotIn("description", executable_case["fault"])

        backlog_item = written["capability_backlog"][0]
        self.assertEqual("waypoint_transition mission_sequence", backlog_item["capability"])
        self.assertEqual(1, backlog_item["unlocks_cases"])
        self.assertEqual(["waypoint-transition-outage"], backlog_item["cases"])
        self.assertNotIn("count", backlog_item)
        self.assertNotIn("case_ids", backlog_item)

        self.assertIn("\n\nverification_cases:\n\n  - id:", serialized)
        self.assertIn("\n\ncharacterization_cases:\n\n  - id:", serialized)
        self.assertIn("\n\ncapability_backlog:\n\n  - capability:", serialized)

        self.assertEqual(
            campaign.EXECUTABLE,
            result.verification_cases[0].executable_status,
        )
        self.assertEqual(
            campaign.BLOCKED,
            result.characterization_cases[0].executable_status,
        )
        self.assertEqual(
            ("waypoint_transition mission_sequence",),
            result.characterization_cases[0].missing_capabilities,
        )

    def test_write_proposed_campaign_refuses_to_overwrite_without_flag(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(direct_executable_case_data()),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "req_nav_001.proposed.yaml"
            output_path.write_text("existing: true\n", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                campaign.write_proposed_campaign(result, output_path)

    def test_cli_input_json_generates_campaign_without_invoking_provider(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "external_plan.json"
            output_path = Path(temp_dir) / "gps_loss.proposed.yaml"
            input_path.write_text(
                json.dumps(model_data_with_cases(direct_executable_case_data())),
                encoding="utf-8",
            )

            exit_code = campaign.main(
                [
                    "--requirement-id",
                    REQUIREMENT_ID,
                    "--requirement-text",
                    REQUIREMENT_TEXT,
                    "--input-json",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                planner=FailPlanner(),
            )
            written = yaml.safe_load(output_path.read_text(encoding="utf-8"))

        self.assertEqual(campaign.EXIT_CAMPAIGN_PROPOSED, exit_code)
        self.assertEqual(
            campaign.EXECUTABLE,
            written["verification_cases"][0]["status"],
        )
        self.assertFalse(written["campaign"]["executed"])
        self.assertTrue(written["campaign"]["human_review_required"])

    def test_input_json_gps_case_is_locally_classified_executable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "external_plan.json"
            input_path.write_text(
                json.dumps(model_data_with_cases(direct_executable_case_data())),
                encoding="utf-8",
            )

            result = campaign.build_campaign_definition_from_model_data(
                REQUIREMENT_ID,
                REQUIREMENT_TEXT,
                campaign._load_model_data_from_input_json(input_path),
            )

        self.assertEqual(campaign.EXECUTABLE, result.verification_cases[0].executable_status)
        self.assertEqual((), result.verification_cases[0].missing_capabilities)

    def test_cli_input_json_invalid_json_returns_validation_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "invalid.json"
            output_path = Path(temp_dir) / "gps_loss.proposed.yaml"
            input_path.write_text("{not valid json", encoding="utf-8")

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = campaign.main(
                    [
                        "--requirement-id",
                        REQUIREMENT_ID,
                        "--requirement-text",
                        REQUIREMENT_TEXT,
                        "--input-json",
                        str(input_path),
                        "--output",
                        str(output_path),
                    ],
                    planner=FailPlanner(),
                )

        self.assertEqual(campaign.EXIT_INVALID_MODEL_OUTPUT, exit_code)
        self.assertIn("validation failure", output.getvalue())
        self.assertFalse(output_path.exists())

    def test_cli_input_json_missing_file_returns_validation_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "missing.json"
            output_path = Path(temp_dir) / "gps_loss.proposed.yaml"

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = campaign.main(
                    [
                        "--requirement-id",
                        REQUIREMENT_ID,
                        "--requirement-text",
                        REQUIREMENT_TEXT,
                        "--input-json",
                        str(input_path),
                        "--output",
                        str(output_path),
                    ],
                    planner=FailPlanner(),
                )

        self.assertEqual(campaign.EXIT_INVALID_MODEL_OUTPUT, exit_code)
        self.assertIn("Could not read input JSON file", output.getvalue())
        self.assertFalse(output_path.exists())

    def test_cli_input_json_schema_invalid_proposal_is_rejected(self):
        data = direct_executable_case_data()
        data["execution_status"] = campaign.EXECUTABLE

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "schema_invalid.json"
            output_path = Path(temp_dir) / "gps_loss.proposed.yaml"
            input_path.write_text(
                json.dumps(model_data_with_cases(data)),
                encoding="utf-8",
            )

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = campaign.main(
                    [
                        "--requirement-id",
                        REQUIREMENT_ID,
                        "--requirement-text",
                        REQUIREMENT_TEXT,
                        "--input-json",
                        str(input_path),
                        "--output",
                        str(output_path),
                    ],
                    planner=FailPlanner(),
                )

        self.assertEqual(campaign.EXIT_INVALID_MODEL_OUTPUT, exit_code)
        self.assertIn("Unsupported field", output.getvalue())
        self.assertFalse(output_path.exists())

    def test_cli_generates_campaign_without_executing_scenarios(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(direct_executable_case_data()),
        )
        planner = FakePlanner(result)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "req_nav_001.proposed.yaml"
            exit_code = campaign.main(
                [
                    "--requirement-id",
                    REQUIREMENT_ID,
                    "--requirement-text",
                    REQUIREMENT_TEXT,
                    "--output",
                    str(output_path),
                ],
                planner=planner,
            )
            written = yaml.safe_load(output_path.read_text(encoding="utf-8"))

        self.assertEqual(campaign.EXIT_CAMPAIGN_PROPOSED, exit_code)
        self.assertEqual([(REQUIREMENT_ID, REQUIREMENT_TEXT)], planner.calls)
        self.assertFalse(written["campaign"]["executed"])
        self.assertTrue(written["campaign"]["human_review_required"])

    def test_campaign_planner_uses_openai_response_and_local_classification(self):
        class FakeResponse:
            output_text = (
                '{"test_cases": ['
                '{"id": "direct", '
                '"title": "Direct", '
                '"category": "verification", '
                '"trigger": {'
                '"type": "mission_sequence", '
                '"mission_sequence": 2, '
                '"from_sequence": null, '
                '"to_sequence": null, '
                '"progress_fraction": null, '
                '"phase": null, '
                '"description": ""'
                '}, '
                '"fault": {'
                '"type": "gps_fix_loss", '
                '"duration_seconds": 5, '
                '"injected_fix_type": 1, '
                '"count": null, '
                '"recovery_interval_seconds": null, '
                '"description": ""'
                '}, '
                '"acceptance": {'
                '"capabilities": ["gps_loss_observed", "gps_recovery"]'
                '}, '
                '"rationale": "direct"'
                '}'
                ']}'
            )

        class FakeResponses:
            def __init__(self):
                self.created_requests = []

            def create(self, **kwargs):
                self.created_requests.append(kwargs)
                return FakeResponse()

        class FakeClient:
            def __init__(self, api_key):
                self.api_key = api_key
                self.responses = FakeResponses()

        created_clients = []

        def client_factory(api_key):
            client = FakeClient(api_key)
            created_clients.append(client)
            return client

        planner = campaign.OpenAICampaignPlanner(
            api_key="test-key",
            client_factory=client_factory,
        )
        result = planner.generate(REQUIREMENT_ID, REQUIREMENT_TEXT)

        self.assertEqual("test-key", created_clients[0].api_key)
        self.assertEqual(1, len(created_clients[0].responses.created_requests))
        self.assertEqual(
            campaign.EXECUTABLE,
            result.verification_cases[0].executable_status,
        )

    def test_flight_phase_takeoff_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(flight_phase_case_data("takeoff")),
        )

        case = result.characterization_cases[0]
        self.assertEqual(campaign.EXECUTABLE, case.executable_status)
        self.assertEqual((), case.missing_capabilities)

    def test_flight_phase_landing_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(flight_phase_case_data("landing")),
        )

        self.assertEqual(campaign.EXECUTABLE, result.characterization_cases[0].executable_status)

    def test_flight_phase_rtl_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(flight_phase_case_data("rtl")),
        )

        self.assertEqual(campaign.EXECUTABLE, result.characterization_cases[0].executable_status)

    def test_between_waypoints_trigger_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(between_waypoints_case_data()),
        )

        case = result.characterization_cases[0]
        self.assertEqual(campaign.EXECUTABLE, case.executable_status)
        self.assertEqual((), case.missing_capabilities)

    def test_repeated_gps_loss_fault_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(repeated_fault_case_data()),
        )

        self.assertEqual(campaign.EXECUTABLE, result.characterization_cases[0].executable_status)

    def test_degraded_gps_recovery_fault_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(degraded_fault_case_data()),
        )

        self.assertEqual(campaign.EXECUTABLE, result.characterization_cases[0].executable_status)

    def test_steady_wind_fault_is_blocked(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                unsupported_fault_case_data(
                    campaign.PROPOSED_FAULT_STEADY_WIND,
                    id="steady-wind",
                )
            ),
        )

        self.assertEqual(("steady_wind fault",), result.characterization_cases[0].missing_capabilities)

    def test_landing_description_does_not_change_structured_mission_sequence_semantics(self):
        data = direct_executable_case_data(
            trigger={
                "type": campaign.TRUSTED_TRIGGER_MISSION_SEQUENCE,
                "mission_sequence": 2,
                "description": "GPS loss during landing",
            }
        )

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(data),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.EXECUTABLE, case.executable_status)
        self.assertNotIn("flight_phase trigger", case.missing_capabilities)

    def test_repeated_outages_description_does_not_change_structured_gps_fix_loss_semantics(self):
        data = direct_executable_case_data(
            fault={
                "type": campaign.TRUSTED_FAULT_GPS_FIX_LOSS,
                "duration_seconds": 5.0,
                "injected_fix_type": 1,
                "description": "multiple repeated outages",
            }
        )

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(data),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.EXECUTABLE, case.executable_status)
        self.assertNotIn("repeated_gps_loss fault", case.missing_capabilities)

    def test_model_provided_execution_status_is_rejected(self):
        data = direct_executable_case_data()
        data["execution_status"] = campaign.EXECUTABLE

        with self.assertRaisesRegex(
            campaign.CampaignModelOutputValidationError,
            "Unsupported field.*execution_status",
        ):
            campaign.build_campaign_definition_from_model_data(
                REQUIREMENT_ID,
                REQUIREMENT_TEXT,
                model_data_with_cases(data),
            )

    def test_mission_sequence_outside_mission_range_is_blocked(self):
        data = direct_executable_case_data(
            trigger={
                "type": campaign.TRUSTED_TRIGGER_MISSION_SEQUENCE,
                "mission_sequence": 7,
                "description": "Sequence not present in trusted mission.",
            }
        )

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(data),
        )

        case = result.verification_cases[0]
        self.assertEqual(campaign.BLOCKED, case.executable_status)
        self.assertEqual(("mission_sequence_not_present",), case.missing_capabilities)

    def test_verification_five_second_duration_is_preserved(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(direct_executable_case_data()),
        )

        self.assertEqual(5.0, result.verification_cases[0].fault.duration_seconds)

    def test_characterization_duration_may_differ(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(longer_duration_case_data()),
        )

        self.assertEqual(15.0, result.characterization_cases[0].fault.duration_seconds)

    def test_capability_gap_summary_sorting_is_count_descending_then_alphabetical(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                unsupported_fault_case_data(id="wind-a"),
                unsupported_fault_case_data(id="wind-b"),
                flight_phase_case_data("landing", id="landing-a"),
                flight_phase_case_data("rtl", id="rtl-a"),
                unsupported_trigger_case_data(id="transition-a"),
            ),
        )

        self.assertEqual(
            [
                "steady_wind fault",
                "waypoint_transition mission_sequence",
            ],
            [gap.capability for gap in result.capability_gaps],
        )
        self.assertEqual([2, 1], [gap.count for gap in result.capability_gaps])

    def test_cli_output_prints_human_reviewable_campaign(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                direct_executable_case_data(),
                unsupported_trigger_case_data(),
                longer_duration_case_data(),
                flight_phase_case_data("landing"),
                unsupported_fault_case_data(),
            ),
        )
        planner = FakePlanner(result)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "req_nav_001.proposed.yaml"
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = campaign.main(
                    [
                        "--requirement-id",
                        REQUIREMENT_ID,
                        "--requirement-text",
                        REQUIREMENT_TEXT,
                        "--output",
                        str(output_path),
                    ],
                    planner=planner,
                )

        printed = output.getvalue()
        self.assertEqual(campaign.EXIT_CAMPAIGN_PROPOSED, exit_code)
        self.assertIn("VERIFICATION CASES", printed)
        self.assertIn("CHARACTERIZATION CASES", printed)
        self.assertIn("V1 — Direct 5-second GPS loss verification", printed)
        self.assertIn("C1 — Waypoint-transition GPS outage", printed)
        self.assertIn("EXECUTABLE", printed)
        self.assertIn("BLOCKED", printed)
        self.assertIn("Missing:", printed)
        self.assertIn("waypoint_transition mission_sequence", printed)
        self.assertIn("CAPABILITY BACKLOG", printed)
        self.assertIn("SUMMARY", printed)
        self.assertIn("Total cases: 5", printed)
        self.assertIn("Executable now: 3", printed)
        self.assertIn("Blocked: 2", printed)
        self.assertIn("NOT EXECUTED", printed)

    def test_planning_does_not_invoke_mission_execution(self):
        import sys
        import types

        fake_mission_runner = types.SimpleNamespace(called=False)

        def fail_if_called(*args, **kwargs):
            fake_mission_runner.called = True
            raise AssertionError("mission execution must not run during planning")

        fake_mission_runner.execute_auto_mission_with_gps_outage = fail_if_called
        original = sys.modules.get("src.mission_runner")
        sys.modules["src.mission_runner"] = fake_mission_runner
        self.addCleanup(lambda: sys.modules.pop("src.mission_runner", None))
        if original is not None:
            self.addCleanup(lambda: sys.modules.__setitem__("src.mission_runner", original))

        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(direct_executable_case_data()),
        )

        self.assertFalse(fake_mission_runner.called)
        self.assertEqual(campaign.EXECUTABLE, result.verification_cases[0].executable_status)

    def test_waypoint_transition_with_sequence_is_executable(self):
        result = campaign.build_campaign_definition_from_model_data(
            REQUIREMENT_ID,
            REQUIREMENT_TEXT,
            model_data_with_cases(
                unsupported_trigger_case_data(
                    trigger={
                        "type": campaign.PROPOSED_TRIGGER_WAYPOINT_TRANSITION,
                        "mission_sequence": 3,
                        "description": "Trigger entering sequence 3.",
                    }
                )
            ),
        )

        case = result.characterization_cases[0]
        self.assertEqual(campaign.EXECUTABLE, case.executable_status)
        self.assertEqual((), case.missing_capabilities)

    def test_executable_case_to_scenario_supports_new_trigger_types(self):
        for trigger_data, expected_type in (
            (
                {
                    "type": campaign.PROPOSED_TRIGGER_FLIGHT_PHASE,
                    "mission_sequence": None,
                    "phase": "landing",
                    "description": "Landing.",
                },
                campaign.PROPOSED_TRIGGER_FLIGHT_PHASE,
            ),
            (
                {
                    "type": campaign.PROPOSED_TRIGGER_BETWEEN_WAYPOINTS,
                    "from_sequence": 2,
                    "to_sequence": 3,
                    "progress_fraction": 0.5,
                    "description": "Halfway.",
                },
                campaign.PROPOSED_TRIGGER_BETWEEN_WAYPOINTS,
            ),
            (
                {
                    "type": campaign.PROPOSED_TRIGGER_WAYPOINT_TRANSITION,
                    "mission_sequence": 3,
                    "description": "Transition.",
                },
                campaign.PROPOSED_TRIGGER_WAYPOINT_TRANSITION,
            ),
        ):
            with self.subTest(expected_type=expected_type):
                result = campaign.build_campaign_definition_from_model_data(
                    REQUIREMENT_ID,
                    REQUIREMENT_TEXT,
                    model_data_with_cases(
                        direct_executable_case_data(
                            category=campaign.CHARACTERIZATION_CASE,
                            trigger=trigger_data,
                        )
                    ),
                )

                scenario_definition = campaign.executable_case_to_scenario(
                    result.characterization_cases[0],
                    REQUIREMENT_ID,
                    REQUIREMENT_TEXT,
                )

                self.assertEqual(expected_type, scenario_definition.trigger.type)

    def test_executable_case_to_scenario_supports_new_fault_types(self):
        for case_data, expected_type in (
            (repeated_fault_case_data(), campaign.TRUSTED_FAULT_REPEATED_GPS_LOSS),
            (degraded_fault_case_data(), campaign.TRUSTED_FAULT_DEGRADED_GPS_RECOVERY),
        ):
            with self.subTest(expected_type=expected_type):
                result = campaign.build_campaign_definition_from_model_data(
                    REQUIREMENT_ID,
                    REQUIREMENT_TEXT,
                    model_data_with_cases(case_data),
                )

                scenario_definition = campaign.executable_case_to_scenario(
                    result.characterization_cases[0],
                    REQUIREMENT_ID,
                    REQUIREMENT_TEXT,
                )

                self.assertEqual(expected_type, scenario_definition.fault.type)

    def test_planner_request_includes_trusted_mission_context(self):
        class FakeResponse:
            output_text = (
                '{"test_cases": ['
                '{"id": "transition", "title": "Transition", '
                '"category": "characterization", '
                '"trigger": {"type": "waypoint_transition", "mission_sequence": 3, '
                '"from_sequence": null, "to_sequence": null, "progress_fraction": null, '
                '"phase": null, "description": ""}, '
                '"fault": {"type": "gps_fix_loss", "duration_seconds": 5, '
                '"injected_fix_type": 1, "count": null, "recovery_interval_seconds": null, '
                '"degraded_fix_type": null, "degraded_duration_seconds": null, '
                '"description": ""}, '
                '"acceptance": {"capabilities": ["gps_loss_observed", "gps_recovery"]}, '
                '"rationale": "transition"}]}'
            )

        class FakeResponses:
            def __init__(self):
                self.created_requests = []

            def create(self, **kwargs):
                self.created_requests.append(kwargs)
                return FakeResponse()

        class FakeClient:
            def __init__(self, api_key):
                self.responses = FakeResponses()

        planner = campaign.OpenAICampaignPlanner(
            api_key="test-key",
            client_factory=lambda api_key: FakeClient(api_key),
        )
        result = planner.generate(REQUIREMENT_ID, REQUIREMENT_TEXT)
        request = planner._client.responses.created_requests[0]

        self.assertIn("seq 3: waypoint", request["input"][1]["content"])
        self.assertEqual(campaign.EXECUTABLE, result.characterization_cases[0].executable_status)
        self.assertEqual(3, result.characterization_cases[0].trigger.mission_sequence)

    def test_maximum_campaign_size_is_enforced(self):
        cases = [
            direct_executable_case_data(id=f"case-{index}")
            for index in range(campaign.MAX_CAMPAIGN_CASES + 1)
        ]

        with self.assertRaisesRegex(
            campaign.CampaignModelOutputValidationError,
            "at most",
        ):
            campaign.build_campaign_definition_from_model_data(
                REQUIREMENT_ID,
                REQUIREMENT_TEXT,
                model_data_with_cases(*cases),
            )


if __name__ == "__main__":
    unittest.main()
