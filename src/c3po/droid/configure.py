"""Generate a workstation profile from existing beyond-pick-real calibration (offline)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .geometry import PandaKinematics, pose7, transform


def handeye_document(matrix, *, parent: str, serial: str, eye_on_hand: bool) -> dict:
    """Convert camera-to-parent SE(3) to RPent's existing easy_handeye format."""
    pose = pose7(matrix)
    return {
        "parameters": {
            "eye_on_hand": eye_on_hand,
            "robot_base_frame": "panda_link0",
            "robot_effector_frame": parent,
            "tracking_base_frame": f"{serial}_left",
        },
        "transformation": dict(
            zip(("x", "y", "z", "qx", "qy", "qz", "qw"), map(float, pose))
        ),
    }


def create_profile(source: Path, output: Path, *, tcp_z: float = 0.174) -> Path:
    """Write explicit local paths, converted camera transforms, and station settings.

    Source files are read only. The default TCP offset is nominal Robotiq geometry,
    as in the prior workstation example; it is not a new physical calibration.
    """
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    if not np.isfinite(tcp_z) or not 0 <= tcp_z <= 0.3:
        raise ValueError("tcp_z must be finite in [0,.3] metres")
    wrist_info = json.loads((source / "config/wrist-camera.json").read_text())
    scene_info = json.loads((source / "config/scene-camera.json").read_text())
    wrist_serial, exterior_serial = (
        str(wrist_info["camera_serial"]),
        str(scene_info["camera_serial"]),
    )
    if wrist_info["extrinsics"]["parent_frame"] != "panda_link8":
        raise ValueError("Wrist calibration must explicitly use panda_link8")
    flange_to_tcp = np.eye(4)
    flange_to_tcp[2, 3] = tcp_z
    flange_to_camera = transform(wrist_info["extrinsics"]["T_attachment_camera"])
    if scene_info["extrinsics"]["parent_frame"] != "panda_link0":
        raise ValueError("Exterior calibration must explicitly use panda_link0")
    exterior = transform(scene_info["extrinsics"]["T_base_camera"])
    urdf = source / "config/robots/droid_2f85/panda_robotiq_2f_85.urdf"
    robot_calibration = json.loads((urdf.parent / "calibration.json").read_text())[
        "calibration"
    ]
    if (
        robot_calibration["base_frame"] != "panda_link0"
        or robot_calibration["tool_frame"] != "panda_link8"
        or not np.allclose(robot_calibration["native_to_curobo_joint_offset_rad"], 0)
    ):
        raise ValueError("Expected the DROID base/flange model with zero joint offsets")
    PandaKinematics(urdf, flange_to_tcp)
    home = json.loads((source / "config/droid-reset-pose.json").read_text())["joints"]
    workspace = json.loads((source / "config/real-workspace.json").read_text())
    # z_max is an explicit workstation bound; the previous profile only specified z_min.
    bounds = {
        k: float(workspace[k]) for k in ("x_min", "x_max", "y_min", "y_max", "z_min")
    }
    bounds["z_max"] = 0.8
    table_height = json.loads((source / "config/real-constructor.json").read_text())[
        "table_height_m"
    ]
    endpoints = yaml.safe_load((source / "config/endpoints.yaml").read_text())[
        "endpoints"
    ]
    config = {
        "c3po": {
            "host": "10.42.0.1",
            "port": 9090,
            "policy_config": "pi05_droid",
            "execute_horizon": 10,
            "urdf": str(urdf),
            "flange_to_tcp": flange_to_tcp.tolist(),
            "tcp_source": "nominal Robotiq +local-z offset; physical acceptance pending",
            "home_joints": home,
            "workspace": bounds,
            "cameras": {
                "wrist": {
                    "name": wrist_info["camera_name"],
                    "serial": wrist_serial,
                    "mask": str(source / "config/gripper-masks/wrist-mask.png"),
                },
                "exterior": {
                    "name": scene_info["camera_name"],
                    "serial": exterior_serial,
                },
            },
            "fastfs": dict(endpoints["fastfs"]),
            "curobo": {
                **endpoints["curobo"],
                "robot_config": Path(robot_calibration["robot_config"]).name,
                "max_velocity": 0.25,
                "table": {
                    "pose": [
                        (bounds["x_min"] + bounds["x_max"]) / 2,
                        (bounds["y_min"] + bounds["y_max"]) / 2,
                        table_height - 0.05,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    "dims": [
                        bounds["x_max"] - bounds["x_min"],
                        bounds["y_max"] - bounds["y_min"],
                        0.1,
                    ],
                },
            },
        },
        "perception": {
            "calibration": {
                role: str(output / f"{role}.yaml") for role in ("external", "wrist")
            }
        },
    }
    files = {
        "external.yaml": handeye_document(
            exterior, parent="panda_link0", serial=exterior_serial, eye_on_hand=False
        ),
        "wrist.yaml": handeye_document(
            np.linalg.inv(flange_to_tcp) @ flange_to_camera,
            parent="tcp",
            serial=wrist_serial,
            eye_on_hand=True,
        ),
        "robot.yaml": config,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        # Avoid partial overwrite of an operator-edited calibration.
        if (output / name).exists():
            raise FileExistsError(
                f"Profile exists: {output / name}; choose a new output directory"
            )
    for name, data in files.items():
        (output / name).write_text(yaml.safe_dump(data, sort_keys=False))
    return output / "robot.yaml"


def main() -> None:
    """Generate local configuration without opening a robot or model connection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beyond-pick-root", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--tcp-z", type=float, default=0.174)
    args = parser.parse_args()
    print(
        create_profile(args.beyond_pick_root, args.output_directory, tcp_z=args.tcp_z)
    )


if __name__ == "__main__":
    main()
