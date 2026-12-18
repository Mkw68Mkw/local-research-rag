"""Create a Qwen3-Reranker GGUF copy with a replaced rerank instruction.

Reads the original file, writes a new file, and checks that only
tokenizer.chat_template.rerank changed. The original file is never opened
for writing. Requires gguf==0.19.0.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

REQUIRED_GGUF_VERSION = "0.19.0"
RERANK_TEMPLATE_KEY = "tokenizer.chat_template.rerank"
DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
V1_INSTRUCTION = (
    "Given a user question, retrieve document passages that contain "
    "information needed to answer the question. Match the specific entity "
    "and requested attribute. For comparisons, retrieve information relevant "
    "to any of the entities being compared."
)
PLACEHOLDERS = ("{query}", "{document}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy a Qwen3-Reranker GGUF and replace only the rerank instruction."
    )
    parser.add_argument("input", type=Path, help="Original GGUF. This file is not modified.")
    parser.add_argument("output", type=Path, help="New GGUF path. Must not already exist.")
    parser.add_argument(
        "--instruction",
        default=V1_INSTRUCTION,
        help="Replacement instruction. Defaults to the V1 instruction.",
    )
    args = parser.parse_args()

    try:
        rewrite(args.input, args.output, args.instruction)
    except RewriteError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


class RewriteError(Exception):
    pass


def rewrite(input_path: Path, output_path: Path, instruction: str) -> None:
    _require_gguf_version()
    import gguf

    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if not input_path.is_file():
        raise RewriteError(f"input file not found: {input_path}")
    if input_path == output_path:
        raise RewriteError("output path must differ from the original GGUF")
    if output_path.exists():
        raise RewriteError(f"output already exists: {output_path}")
    if not instruction.strip():
        raise RewriteError("instruction must not be empty")
    if "{query}" in instruction or "{document}" in instruction:
        raise RewriteError("instruction must not contain rerank placeholders")

    original_digest = _sha256(input_path)
    reader = gguf.GGUFReader(input_path, "r")
    template = _rerank_template(reader)
    new_template = _replace_instruction(template, instruction)

    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    if arch_field is None:
        raise RewriteError("GGUF is missing general.architecture")
    arch = arch_field.contents()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(output_path, arch=arch, endianess=reader.endianess)
    alignment = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()

    try:
        _copy_metadata(reader, writer, new_template)
        for tensor in reader.tensors:
            writer.add_tensor_info(
                tensor.name,
                tensor.data.shape,
                tensor.data.dtype,
                tensor.data.nbytes,
                tensor.tensor_type,
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for tensor in reader.tensors:
            writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
        writer.close()
    except Exception:
        writer.close()
        if output_path.exists():
            output_path.unlink()
        raise

    try:
        _verify(input_path, output_path, template, new_template, original_digest)
    except Exception:
        if output_path.exists():
            output_path.unlink()
        raise

    print(f"wrote {output_path}")
    print(f"changed {RERANK_TEMPLATE_KEY}")
    print("verified metadata and tensor data")


def _require_gguf_version() -> None:
    try:
        installed = version("gguf")
    except PackageNotFoundError as exc:
        raise RewriteError(
            f"gguf=={REQUIRED_GGUF_VERSION} is required"
        ) from exc
    if installed != REQUIRED_GGUF_VERSION:
        raise RewriteError(
            f"gguf=={REQUIRED_GGUF_VERSION} is required, found {installed}"
        )


def _rerank_template(reader: object) -> str:
    field = reader.get_field(RERANK_TEMPLATE_KEY)
    if field is None:
        raise RewriteError(f"GGUF is missing {RERANK_TEMPLATE_KEY}")
    template = field.contents()
    if not isinstance(template, str):
        raise RewriteError(f"{RERANK_TEMPLATE_KEY} is not a string")
    return template


def _replace_instruction(template: str, instruction: str) -> str:
    count = template.count(DEFAULT_INSTRUCTION)
    if count != 1:
        raise RewriteError(
            "rerank template does not contain the default instruction exactly once"
        )
    for placeholder in PLACEHOLDERS:
        if placeholder not in template:
            raise RewriteError(f"rerank template is missing {placeholder}")
    new_template = template.replace(DEFAULT_INSTRUCTION, instruction, 1)
    if new_template.replace(instruction, DEFAULT_INSTRUCTION, 1) != template:
        raise RewriteError("instruction replacement changed more than the instruction")
    for placeholder in PLACEHOLDERS:
        if new_template.count(placeholder) != template.count(placeholder):
            raise RewriteError(f"placeholder {placeholder} was not preserved")
    if DEFAULT_INSTRUCTION in new_template:
        raise RewriteError("default instruction is still present after replacement")
    if instruction not in new_template:
        raise RewriteError("replacement instruction is missing after replacement")
    return new_template


def _copy_metadata(reader: object, writer: object, new_template: str) -> None:
    import gguf

    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        value = new_template if field.name == RERANK_TEMPLATE_KEY else field.contents()
        value_type = field.types[0]
        sub_type = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, value, value_type, sub_type=sub_type)


def _verify(
    input_path: Path,
    output_path: Path,
    original_template: str,
    expected_template: str,
    original_digest: str,
) -> None:
    import gguf

    if _sha256(input_path) != original_digest:
        raise RewriteError("original GGUF changed during the rewrite")

    source = gguf.GGUFReader(input_path, "r")
    copied = gguf.GGUFReader(output_path, "r")
    source_meta = _metadata(source)
    copied_meta = _metadata(copied)

    if set(source_meta) != set(copied_meta):
        missing = sorted(set(source_meta) - set(copied_meta))
        extra = sorted(set(copied_meta) - set(source_meta))
        raise RewriteError(f"metadata keys differ: missing={missing} extra={extra}")

    changed = [
        key
        for key in source_meta
        if source_meta[key] != copied_meta[key]
    ]
    if changed != [RERANK_TEMPLATE_KEY]:
        raise RewriteError(f"unexpected metadata changes: {changed}")
    if source_meta[RERANK_TEMPLATE_KEY][1] != original_template:
        raise RewriteError("original rerank template changed while verifying")
    if copied_meta[RERANK_TEMPLATE_KEY][1] != expected_template:
        raise RewriteError("copied rerank template does not match the replacement")

    if len(source.tensors) != len(copied.tensors):
        raise RewriteError("tensor count differs")
    for source_tensor, copied_tensor in zip(source.tensors, copied.tensors):
        if source_tensor.name != copied_tensor.name:
            raise RewriteError(
                f"tensor order differs: {source_tensor.name} != {copied_tensor.name}"
            )
        if source_tensor.tensor_type != copied_tensor.tensor_type:
            raise RewriteError(f"tensor type differs: {source_tensor.name}")
        if source_tensor.n_bytes != copied_tensor.n_bytes:
            raise RewriteError(f"tensor size differs: {source_tensor.name}")
        if source_tensor.data.shape != copied_tensor.data.shape:
            raise RewriteError(f"tensor shape differs: {source_tensor.name}")
        if source_tensor.data.dtype != copied_tensor.data.dtype:
            raise RewriteError(f"tensor dtype differs: {source_tensor.name}")
        if not np.array_equal(source_tensor.data, copied_tensor.data):
            raise RewriteError(f"tensor data differs: {source_tensor.name}")


def _metadata(reader: object) -> dict[str, tuple[tuple[object, ...], object]]:
    metadata = {}
    for field in reader.fields.values():
        if field.name.startswith("GGUF."):
            continue
        metadata[field.name] = (tuple(field.types), field.contents())
    return metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
