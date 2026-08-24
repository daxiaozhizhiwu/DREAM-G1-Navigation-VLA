#!/usr/bin/env python3
"""Build a visual-only S2 base + LANSI dual-arm URDF for simulation."""

from __future__ import annotations

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path


DEFAULT_S2 = Path("/opt/dream-workspace/S2_3DURDF/urdf/S2_3DURDF.urdf")
DEFAULT_LANSI = Path(
    "/opt/dream-workspace/LANSI_urdf/蓝思/URDF/urdf/lens_dual_arm_description.urdf"
)


def _root_link(root: ET.Element) -> str:
    links = {link.attrib["name"] for link in root.findall("link")}
    children = {
        child.attrib["link"]
        for child in root.findall("./joint/child")
        if "link" in child.attrib
    }
    roots = sorted(links - children)
    if len(roots) != 1:
        raise ValueError(f"expected one URDF root link, found {roots}")
    return roots[0]


def _resolve_meshes(root: ET.Element, mesh_dir: Path) -> None:
    for mesh in root.findall(".//mesh"):
        source = mesh.attrib.get("filename", "")
        candidate = mesh_dir / Path(source).name
        if not candidate.is_file():
            raise FileNotFoundError(f"missing mesh for {source!r}: {candidate}")
        mesh.set("filename", str(candidate.resolve()))


def _make_visual_only(root: ET.Element) -> None:
    for link in root.findall("link"):
        for tag in ("collision", "inertial"):
            for child in list(link.findall(tag)):
                link.remove(child)
    for joint in root.findall("joint"):
        joint.set("type", "fixed")
        for tag in ("axis", "limit", "dynamics", "safety_controller", "calibration", "mimic"):
            for child in list(joint.findall(tag)):
                joint.remove(child)
    for child in list(root):
        if child.tag in {"gazebo", "transmission", "ros2_control"}:
            root.remove(child)


def _prefix_model(root: ET.Element, prefix: str) -> None:
    link_names = {link.attrib["name"] for link in root.findall("link")}
    joint_names = {joint.attrib["name"] for joint in root.findall("joint")}
    for link in root.findall("link"):
        link.set("name", prefix + link.attrib["name"])
    for joint in root.findall("joint"):
        joint.set("name", prefix + joint.attrib["name"])
        for tag in ("parent", "child"):
            node = joint.find(tag)
            if node is not None and node.attrib.get("link") in link_names:
                node.set("link", prefix + node.attrib["link"])
        mimic = joint.find("mimic")
        if mimic is not None and mimic.attrib.get("joint") in joint_names:
            mimic.set("joint", prefix + mimic.attrib["joint"])


def build_combined_urdf(
    s2_path: Path,
    lansi_path: Path,
    output_path: Path,
    mount_xyz: tuple[float, float, float],
    mount_rpy: tuple[float, float, float],
) -> Path:
    s2_root = ET.parse(s2_path).getroot()
    lansi_root = ET.parse(lansi_path).getroot()
    s2_base = _root_link(s2_root)
    lansi_base = _root_link(lansi_root)

    _resolve_meshes(s2_root, s2_path.parent.parent / "meshes")
    _resolve_meshes(lansi_root, lansi_path.parent.parent / "meshes")
    _make_visual_only(s2_root)
    _make_visual_only(lansi_root)
    _prefix_model(lansi_root, "lansi_")

    for child in list(lansi_root):
        if child.tag in {"link", "joint", "material"}:
            s2_root.append(copy.deepcopy(child))

    mount = ET.Element("joint", {"name": "s2_to_lansi_mount", "type": "fixed"})
    ET.SubElement(
        mount,
        "origin",
        {
            "xyz": " ".join(f"{value:.8g}" for value in mount_xyz),
            "rpy": " ".join(f"{value:.8g}" for value in mount_rpy),
        },
    )
    ET.SubElement(mount, "parent", {"link": s2_base})
    ET.SubElement(mount, "child", {"link": "lansi_" + lansi_base})
    s2_root.append(mount)
    s2_root.set("name", "s2_lansi_visual")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(s2_root, space="  ")
    ET.ElementTree(s2_root).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-urdf", default=str(DEFAULT_S2))
    parser.add_argument("--lansi-urdf", default=str(DEFAULT_LANSI))
    parser.add_argument("--output", required=True)
    parser.add_argument("--mount-xyz", default="0,0,0.42")
    parser.add_argument("--mount-rpy", default="0,0,0")
    args = parser.parse_args()

    def triple(value: str) -> tuple[float, float, float]:
        result = tuple(float(item.strip()) for item in value.split(","))
        if len(result) != 3:
            raise ValueError(f"expected x,y,z triple, got {value!r}")
        return result  # type: ignore[return-value]

    output = build_combined_urdf(
        Path(args.s2_urdf).expanduser().resolve(),
        Path(args.lansi_urdf).expanduser().resolve(),
        Path(args.output).expanduser().resolve(),
        triple(args.mount_xyz),
        triple(args.mount_rpy),
    )
    print(output)


if __name__ == "__main__":
    main()
