#!/usr/bin/env python3
"""
DAG config generator from a folder of screen images using numeric hierarchy naming.

Naming convention:
  1.png         — root node (start of flow)
  1.1.png       — first branch of root
  1.2.png       — second branch of root
  1.1.1.png     — first child of 1.1
  1.1.2.png     — second child of 1.1
  1.2.1.png     — only child of 1.2

Node type inference:
  0 children → TERMINAL
  1 child    → LINEAR
  2+ children → BRANCH

Optional sidecar: dag_meta.json in the same folder (see --help for schema).

Usage:
  python3 scripts/generate_dag_config.py product_flow/meant2be/dater_onboarding/
  python3 scripts/generate_dag_config.py <folder> --flow-id meant2be_v1 --dry-run
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_numeric_path(stem: str) -> Optional[Tuple[int, ...]]:
    """Parse a filename stem like '1.1.2' into (1, 1, 2). Returns None if invalid."""
    if re.fullmatch(r"\d+(\.\d+)*", stem):
        return tuple(int(x) for x in stem.split("."))
    return None


def _path_to_node_id(numeric_path: Tuple[int, ...]) -> str:
    """Convert (1, 1, 2) → 'n_1_1_2'."""
    return "n_" + "_".join(str(x) for x in numeric_path)


def _is_direct_child(parent: Tuple[int, ...], candidate: Tuple[int, ...]) -> bool:
    """Return True if candidate is a direct child of parent (one segment longer)."""
    return len(candidate) == len(parent) + 1 and candidate[: len(parent)] == parent


def _numeric_sort_key(path: Tuple[int, ...]) -> List[int]:
    """Pad to fixed length for proper numeric sort."""
    return list(path)


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def generate_dag_config(
    flow_dir: Path,
    flow_id: Optional[str] = None,
    flow_name: Optional[str] = None,
    allow_drop_off: bool = True,
) -> dict:
    """
    Scan flow_dir for screen images, infer DAG structure from filenames,
    merge optional dag_meta.json, and return a dag_config dict.
    """
    # 1. Discover images
    image_extensions = {".png", ".jpg", ".jpeg"}
    candidates = []
    for f in flow_dir.iterdir():
        if f.suffix.lower() in image_extensions:
            numeric_path = _parse_numeric_path(f.stem)
            if numeric_path is not None:
                candidates.append((numeric_path, f))

    if not candidates:
        raise ValueError(f"No valid screen images found in {flow_dir}. "
                         "Filenames must match pattern: 1.png, 1.1.png, 1.1.2.png, ...")

    # 2. Sort numerically
    candidates.sort(key=lambda x: _numeric_sort_key(x[0]))
    all_paths = [c[0] for c in candidates]
    path_to_file: Dict[Tuple[int, ...], Path] = {c[0]: c[1] for c in candidates}

    # 3. Load optional dag_meta.json sidecar
    meta = {}
    meta_path = flow_dir / "dag_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as e:
            print(f"Warning: could not parse dag_meta.json: {e}", file=sys.stderr)

    flow_id = flow_id or meta.get("flow_id") or flow_dir.name
    flow_name = flow_name or meta.get("flow_name") or flow_dir.name
    allow_drop_off = meta.get("allow_drop_off", allow_drop_off)
    meta_nodes: Dict[str, dict] = meta.get("nodes", {})

    # 4. Build nodes
    nodes: Dict[str, dict] = {}
    for numeric_path, img_file in candidates:
        node_id = _path_to_node_id(numeric_path)

        # Find direct children
        children = [p for p in all_paths if _is_direct_child(numeric_path, p)]
        n_children = len(children)

        # Node type
        if n_children == 0:
            node_type = "TERMINAL"
        elif n_children == 1:
            node_type = "LINEAR"
        else:
            node_type = "BRANCH"

        # Choices
        choices = []
        numeric_path_str = ".".join(str(x) for x in numeric_path)

        # Check for choice label overrides in dag_meta.json
        node_meta = meta_nodes.get(numeric_path_str, {})
        choices_override = node_meta.get("choices_override", {})

        if node_type == "TERMINAL":
            choices = [
                {"label": "COMPLETE", "next_node_id": None, "description": "Complete the flow"},
            ]
            if allow_drop_off:
                choices.append({"label": "DROP_OFF", "next_node_id": None, "description": "Leave the flow"})
        elif node_type == "LINEAR":
            child_id = _path_to_node_id(children[0])
            continue_label = choices_override.get("PATH_1", "CONTINUE")
            choices = [
                {"label": continue_label, "next_node_id": child_id, "description": "Proceed to next screen"},
            ]
            if allow_drop_off:
                choices.append({"label": "DROP_OFF", "next_node_id": None, "description": "Leave the flow"})
        else:  # BRANCH
            for i, child_path in enumerate(children):
                child_id = _path_to_node_id(child_path)
                default_label = f"PATH_{i + 1}"
                label = choices_override.get(default_label, default_label)
                choices.append({"label": label, "next_node_id": child_id, "description": f"Branch path {i + 1}"})
            if allow_drop_off:
                choices.append({"label": "DROP_OFF", "next_node_id": None, "description": "Leave the flow"})

        # View name and context hint from dag_meta.json or defaults
        view_name = node_meta.get("view_name") or f"Node {numeric_path_str}"
        context_hint = node_meta.get("context_hint") or ""
        step_type = node_meta.get("step_type") or "MANDATORY"

        nodes[node_id] = {
            "node_id": node_id,
            "image_path": str(img_file),
            "view_name": view_name,
            "step_type": step_type,
            "node_type": node_type,
            "choices": choices,
            "context_hint": context_hint,
            "metadata": {},
        }

    # 5. Identify start node (shortest numeric path)
    start_numeric = min(all_paths, key=lambda p: (len(p), p))
    start_node_id = _path_to_node_id(start_numeric)

    config = {
        "flow_id": flow_id,
        "flow_name": flow_name,
        "start_node_id": start_node_id,
        "allow_drop_off": allow_drop_off,
        "nodes": nodes,
    }

    return config


def validate_dag_config(config: dict) -> List[str]:
    """
    Validate a dag_config dict. Returns list of validation error strings.
    Empty list = valid.
    """
    errors = []
    nodes = config.get("nodes", {})
    valid_node_ids = set(nodes.keys())
    start_node_id = config.get("start_node_id")

    if start_node_id not in valid_node_ids:
        errors.append(f"start_node_id '{start_node_id}' not found in nodes")

    for node_id, node in nodes.items():
        for choice in node.get("choices", []):
            next_id = choice.get("next_node_id")
            if next_id is not None and next_id not in valid_node_ids:
                errors.append(f"Node '{node_id}' choice '{choice['label']}' references unknown node '{next_id}'")
        if node.get("node_type") != "TERMINAL":
            non_drop_choices = [c for c in node.get("choices", []) if c.get("label") != "DROP_OFF"]
            if not non_drop_choices:
                errors.append(f"Non-terminal node '{node_id}' has no non-DROP_OFF choices")

    return errors


def print_flow_summary(config: dict) -> None:
    nodes = config.get("nodes", {})
    n_branch = sum(1 for n in nodes.values() if n["node_type"] == "BRANCH")
    n_linear = sum(1 for n in nodes.values() if n["node_type"] == "LINEAR")
    n_terminal = sum(1 for n in nodes.values() if n["node_type"] == "TERMINAL")
    print(f"\nFlow summary: {len(nodes)} nodes total")
    print(f"  LINEAR: {n_linear} | BRANCH: {n_branch} | TERMINAL: {n_terminal}")
    print(f"  Start node: {config['start_node_id']}")
    print(f"  Flow ID: {config['flow_id']}")
    print(f"  Flow name: {config['flow_name']}")
    print(f"  Allow drop-off: {config.get('allow_drop_off', True)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate a dag_config.json from screen images using numeric hierarchy naming.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 scripts/generate_dag_config.py product_flow/meant2be/dater_onboarding/
  python3 scripts/generate_dag_config.py product_flow/meant2be/dater_onboarding/ \\
    --flow-id meant2be_dater_v1 --flow-name "Meant2Be – Dater Onboarding"
  python3 scripts/generate_dag_config.py /tmp/test_flow --dry-run

Naming convention (files in the folder):
  1.png         — root node (start of flow)
  1.1.png       — first branch of root
  1.2.png       — second branch of root
  1.1.1.png     — first child of node 1.1
  1.2.1.png     — only child of node 1.2

Optional dag_meta.json sidecar (placed in same folder):
  {
    "flow_id": "meant2be_dater_v1",
    "flow_name": "Meant2Be – Dater Onboarding",
    "allow_drop_off": true,
    "nodes": {
      "1":   {"view_name": "Landing Page", "context_hint": "First impression..."},
      "1.1": {"view_name": "Account Setup", "step_type": "MANDATORY"},
      "1.2": {"choices_override": {"PATH_1": "MALE", "PATH_2": "FEMALE", "PATH_3": "OTHER"}}
    }
  }
""",
    )
    parser.add_argument("flow_dir", help="Path to folder containing screen images")
    parser.add_argument("--flow-id", help="Override flow_id (default: folder name)")
    parser.add_argument("--flow-name", help="Override flow_name (default: folder name)")
    parser.add_argument("--no-drop-off", action="store_true", help="Disable DROP_OFF choices (B2B mandatory flows)")
    parser.add_argument("--dry-run", action="store_true", help="Print JSON without writing to disk")
    parser.add_argument("--output", help="Output file path (default: <flow_dir>/dag_config.json)")
    args = parser.parse_args()

    flow_dir = Path(args.flow_dir).resolve()
    if not flow_dir.is_dir():
        print(f"Error: '{flow_dir}' is not a directory", file=sys.stderr)
        sys.exit(1)

    try:
        config = generate_dag_config(
            flow_dir=flow_dir,
            flow_id=args.flow_id,
            flow_name=args.flow_name,
            allow_drop_off=not args.no_drop_off,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Validate
    errors = validate_dag_config(config)
    if errors:
        print("Validation errors:", file=sys.stderr)
        for err in errors:
            print(f"  ✗ {err}", file=sys.stderr)
        sys.exit(1)

    print_flow_summary(config)

    config_json = json.dumps(config, indent=2)

    if args.dry_run:
        print("\n--- dag_config.json (dry run) ---")
        print(config_json)
        return

    output_path = Path(args.output) if args.output else flow_dir / "dag_config.json"
    if output_path.exists():
        resp = input(f"\n{output_path} already exists. Overwrite? [y/N] ").strip().lower()
        if resp != "y":
            print("Aborted.")
            sys.exit(0)

    output_path.write_text(config_json)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
