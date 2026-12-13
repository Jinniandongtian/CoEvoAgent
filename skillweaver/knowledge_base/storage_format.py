"""The only supported on-disk skill library format."""

import ast

from skillweaver.knowledge_base.skill_card import extract_skill_dependencies, infer_skill_layer, topological_sort_skills

SKILL_SCHEMA_VERSION = 1


def validate_library_metadata(code: str, metadata: dict) -> None:
    if metadata.get("schema_version") != SKILL_SCHEMA_VERSION:
        raise ValueError("Unsupported skill library format. Rebuild the library with the current code.")
    required = {"layer", "dependencies", "version", "test_count", "references", "events"}
    names = {n.name for n in ast.parse(code).body if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))}
    functions = metadata.get("functions")
    if not isinstance(functions, dict) or set(functions) != names or "global_version" not in metadata:
        raise ValueError("Invalid skill library metadata: function index does not match source.")
    sources = {
        n.name: ast.get_source_segment(code, n) for n in ast.parse(code).body
        if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))
    }
    _, cycles = topological_sort_skills(sources)
    if cycles:
        raise ValueError(f"Circular skill dependency: {cycles}")
    for name, entry in functions.items():
        if not required <= entry.keys() or entry["layer"] not in ("atomic", "composite"):
            raise ValueError(f"Invalid layered metadata for skill '{name}'. Rebuild the library.")
        if not isinstance(entry["dependencies"], list) or not set(entry["dependencies"]) <= names:
            raise ValueError(f"Invalid dependencies for skill '{name}'.")
        if entry["dependencies"] != extract_skill_dependencies(sources[name], names):
            raise ValueError(f"Dependency metadata does not match skill '{name}'.")
        # Frozen KBs pin their declared tool layer. New submissions are checked
        # separately for naming and dependency conflicts before admission.
        inferred = infer_skill_layer(sources[name], names)
        if entry["layer"] != inferred and not (
            entry["layer"] == "atomic" and entry["dependencies"]
            and infer_skill_layer(sources[name]) == "atomic" and name.startswith("prim_")
        ):
            raise ValueError(f"Layer metadata does not match skill '{name}'.")
