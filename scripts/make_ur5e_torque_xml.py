from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


PROJECT_ROOT = Path(__file__).resolve().parents[1]

UR5E_DIR = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "universal_robots_ur5e"
)

SOURCE_ROBOT_XML = UR5E_DIR / "ur5e.xml"
SOURCE_SCENE_XML = UR5E_DIR / "scene.xml"

TARGET_ROBOT_XML = UR5E_DIR / "ur5e_torque.xml"
TARGET_SCENE_XML = UR5E_DIR / "scene_torque.xml"


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


ACTUATOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]


TORQUE_LIMITS_NM = [
    150.0,
    150.0,
    150.0,
    28.0,
    28.0,
    28.0,
]


def remove_existing_actuators(root: ET.Element) -> None:
    """Remove all top-level <actuator> sections from the robot XML."""
    actuator_sections = list(root.findall("actuator"))

    if not actuator_sections:
        print("No existing <actuator> block found.")
        return

    for actuator in actuator_sections:
        root.remove(actuator)

    print(f"Removed {len(actuator_sections)} existing <actuator> block(s).")


def add_torque_actuators(root: ET.Element) -> None:
    """Add direct torque motor actuators.

    A MuJoCo <motor> actuator is a direct-drive actuator. With gear='1',
    control input approximately maps directly to generalised joint force/torque
    for a scalar hinge joint.
    """
    actuator = ET.SubElement(root, "actuator")

    for actuator_name, joint_name, tau_max in zip(
        ACTUATOR_NAMES,
        JOINT_NAMES,
        TORQUE_LIMITS_NM,
    ):
        ET.SubElement(
            actuator,
            "motor",
            {
                "name": f"tau_{actuator_name}",
                "joint": joint_name,
                "gear": "1",
                "ctrllimited": "true",
                "ctrlrange": f"{-tau_max:g} {tau_max:g}",
                "forcelimited": "true",
                "forcerange": f"{-tau_max:g} {tau_max:g}",
            },
        )

    print("Added direct torque <motor> actuators.")


def write_torque_robot_xml() -> None:
    if not SOURCE_ROBOT_XML.exists():
        raise FileNotFoundError(f"Could not find source robot XML: {SOURCE_ROBOT_XML}")

    tree = ET.parse(SOURCE_ROBOT_XML)
    root = tree.getroot()

    remove_existing_actuators(root)
    add_torque_actuators(root)

    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        # ET.indent exists in modern Python. Ignore on older versions.
        pass

    tree.write(
        TARGET_ROBOT_XML,
        encoding="utf-8",
        xml_declaration=True,
    )

    print(f"Wrote torque robot XML:\n  {TARGET_ROBOT_XML}")


def write_torque_scene_xml() -> None:
    """Create scene_torque.xml that includes ur5e_torque.xml instead of ur5e.xml."""
    if not SOURCE_SCENE_XML.exists():
        raise FileNotFoundError(f"Could not find source scene XML: {SOURCE_SCENE_XML}")

    tree = ET.parse(SOURCE_SCENE_XML)
    root = tree.getroot()

    changed = 0

    for include in root.findall("include"):
        if include.attrib.get("file") == "ur5e.xml":
            include.set("file", "ur5e_torque.xml")
            changed += 1

    if changed == 0:
        raise RuntimeError(
            "Could not find <include file='ur5e.xml'> in scene.xml. "
            "Open the scene XML and check the include name."
        )

    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass

    tree.write(
        TARGET_SCENE_XML,
        encoding="utf-8",
        xml_declaration=True,
    )

    print(f"Wrote torque scene XML:\n  {TARGET_SCENE_XML}")


def validate_generated_model() -> None:
    """Load the generated model and print actuator information."""
    model = mujoco.MjModel.from_xml_path(str(TARGET_SCENE_XML))

    print()
    print("Validation")
    print("----------")
    print("Loaded:", TARGET_SCENE_XML)
    print("nq:", model.nq)
    print("nv:", model.nv)
    print("nu:", model.nu)

    if model.nu != len(JOINT_NAMES):
        raise RuntimeError(f"Expected {len(JOINT_NAMES)} actuators, got {model.nu}")

    print()
    print("Generated actuators")
    print("-------------------")

    for i in range(model.nu):
        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            i,
        )

        print(
            f"{i}: {name:20s} "
            f"ctrllimited={model.actuator_ctrllimited[i]} "
            f"ctrlrange={model.actuator_ctrlrange[i]} "
            f"forcelimited={model.actuator_forcelimited[i]} "
            f"forcerange={model.actuator_forcerange[i]} "
            f"gear={model.actuator_gear[i]}"
        )

    print()
    print("Torque model generation completed successfully.")


def main() -> None:
    print("Project root:")
    print(" ", PROJECT_ROOT)
    print()
    print("UR5e directory:")
    print(" ", UR5E_DIR)
    print()

    write_torque_robot_xml()
    write_torque_scene_xml()
    validate_generated_model()


if __name__ == "__main__":
    main()