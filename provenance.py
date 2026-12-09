"""Verify the reversible readability refactor against the executed source hashes.

No second runnable learner is shipped. Reverse edits reconstruct original bytes
in memory; their SHA-256 values must match the immutable archived protocol.
"""
import ast
import hashlib

from run import ROOT, bound_protocol, read_json


class RestoreLocalNames(ast.NodeTransformer):
    """Reverse only local identifiers, not attribute names or string keys."""

    def __init__(self, mapping):
        self.mapping = mapping

    def visit_Name(self, node):
        node.id = self.mapping.get(node.id, node.id)
        return node

    def visit_arg(self, node):
        node.arg = self.mapping.get(node.arg, node.arg)
        return node


def verify_refactor():
    records = read_json(ROOT / "data/source_provenance.json")
    expected_paths = set(bound_protocol(False)["code_sha256"])
    if set(records) != expected_paths:
        raise ValueError("Incomplete source provenance")
    executed_hashes = {}
    for relative, record in records.items():
        current = (ROOT / relative).read_bytes()
        if hashlib.sha256(current).hexdigest() != record["readable_sha256"]:
            raise ValueError(f"Readable source changed: {relative}")

        original_lines = current.decode("utf-8").splitlines(keepends=True)
        for edit in reversed(record["reverse_edits"]):
            original_lines[edit["start"]:edit["end"]] = edit["original"]
        original = "".join(original_lines).encode("utf-8")
        executed_hash = hashlib.sha256(original).hexdigest()
        if executed_hash != record["executed_sha256"]:
            raise ValueError(f"Original source reconstruction failed: {relative}")

        readable_tree = ast.parse(current)
        for function in readable_tree.body:
            if isinstance(function, ast.FunctionDef):
                forward = record["local_renames"].get(function.name, {})
                inverse = {new: old for old, new in forward.items()}
                RestoreLocalNames(inverse).visit(function)
        if ast.dump(readable_tree) != ast.dump(ast.parse(original)):
            raise ValueError(f"Non-readability AST change: {relative}")
        executed_hashes[relative] = executed_hash

    print(f"{len(executed_hashes)} executed source hashes reconstructed; AST equivalence verified.")
    return executed_hashes


def result_protocol(directory):
    """Accept current-source results or the exact provenanced original protocol."""
    recorded = read_json(directory / "protocol.json")
    current = bound_protocol(recorded["smoke"])
    if recorded == current:
        return recorded

    # Only the code hash field can differ for the archived full campaign.
    if recorded["smoke"]:
        raise ValueError("Smoke protocol does not match current source")
    current["code_sha256"] = verify_refactor()
    if recorded != current:
        raise ValueError("Result protocol does not match verified executed source")
    return recorded


if __name__ == "__main__":
    verify_refactor()
