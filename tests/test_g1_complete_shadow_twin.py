import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "g1_complete_shadow_twin.py"
SPEC = importlib.util.spec_from_file_location("g1_complete_shadow_twin", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_required_live_configuration_rejects_missing_environment():
    with pytest.raises(MODULE.CompleteStackError, match="ROBOT_CAMERA_CONFIG"):
        MODULE.required_live_configuration({})


def test_required_live_configuration_resolves_all_inputs(tmp_path):
    environment = {"DREAM_HOST_IP": "192.0.2.1"}
    for name in MODULE.REQUIRED_CONFIG_ENV:
        path = tmp_path / f"{name}.json"
        path.write_text("{}", encoding="utf-8")
        environment[name] = str(path)
    target_path = tmp_path / "TARGET_CONFIG.json"
    environment["TARGET_CONFIG"] = str(target_path)
    header = tmp_path / "real_relay_header.json"
    header.write_text(
        '{"magic":"G1RGBD_COMPRESSED_V1","operation_stream_active":true,'
        '"source_topics":{"rgb":"/rgb","depth":"/depth",'
        '"camera_info":"/camera_info"}}',
        encoding="utf-8",
    )
    target_path.write_text(
        '{"initialization_frame":{"relay_header_path":"real_relay_header.json"}}',
        encoding="utf-8",
    )
    result = MODULE.required_live_configuration(environment)
    assert set(result) == {*MODULE.REQUIRED_CONFIG_ENV, "TARGET_CONFIG"}
    assert all(path.is_absolute() for path in result.values())


def test_required_live_configuration_allows_dynamic_target_discovery(tmp_path):
    camera = tmp_path / "camera.yaml"
    camera.write_text("{}", encoding="utf-8")
    result = MODULE.required_live_configuration(
        {"DREAM_HOST_IP": "192.0.2.1", "ROBOT_CAMERA_CONFIG": str(camera)}
    )
    assert result == {"ROBOT_CAMERA_CONFIG": camera.resolve()}


def test_live_target_provenance_rejects_simulated_bootstrap(tmp_path):
    header = tmp_path / "sim.json"
    header.write_text(
        '{"schema_version":"dream/simulated-operation-rgbd-frame/v1"}',
        encoding="utf-8",
    )
    target = tmp_path / "targets.json"
    target.write_text(
        '{"initialization_frame":{"relay_header_path":"sim.json"}}',
        encoding="utf-8",
    )
    with pytest.raises(MODULE.CompleteStackError, match="real G1"):
        MODULE.validate_live_target_provenance(target)


def test_complete_launcher_is_zero_motion_by_construction():
    source = MODULE_PATH.read_text(encoding="utf-8")
    assert '"zero_motion": True' in source
    assert '"frontier_would_send_shadow_only"' in source
    assert '"ADD_TABLE": environment.get("ADD_TABLE", "0")' in source
    assert "run_g1_semantic_mapping_from_operation.sh" in source
    assert "live_semantic_mapping_and_scene_graph" in source
    assert "run_token_navigation_adapter" not in source
    assert "run_nx_sonic_navigation" not in source
    assert "g1_deploy_onnx_ref" not in source
    assert "create_publisher" not in source
    assert "ros2 topic pub" not in source


def test_semantic_operation_consumer_uses_navigation_domain_without_motion():
    source = (
        ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"
    ).read_text(encoding="utf-8")
    assert "ROS_DOMAIN_ID=50" in source
    assert "/g1_operation/color/image_raw" in source
    assert "LIVE_MAP_SESSION_CONTRACT" in source
    assert 'navigation_pose_topic' in source
    assert "--auto-navigation-handoff" in source
    assert "--auto-scene-graph-every" in source
    assert "G1_COARSE_QUERIES:-floor,table,chair,fridge,cabinet,fan,television" in source
    assert "G1_INSPECTION_SUPPORT_CLASSES:-table" in source
    assert "cmd_vel" not in source
    assert "ros2 topic pub" not in source


def test_complete_launcher_integrates_parameter_free_multiview_fine_inspection():
    source = MODULE_PATH.read_text(encoding="utf-8")
    fine_source = (ROOT / "tools" / "run_g1_fine_inspection_demo.sh").read_text(
        encoding="utf-8"
    )
    assert "run_g1_visual_support_surface_service.py" in source
    assert "run_g1_fine_inspection_demo.sh" in source
    assert "continuous_multiview_coke_can_inspection" in source
    assert '"G1_ALLOWED_PARENT_CLASSES": "table"' in source
    assert '"G1_CAPTURE_CONTROL_PORT": environment.get(' in source
    assert 'G1_CAPTURE_CONTROL_PORT="${G1_CAPTURE_CONTROL_PORT:-56121}"' in fine_source
    assert '--capture-control-port "$G1_CAPTURE_CONTROL_PORT"' in fine_source
