"""Append trained native MTP4 hidden FC factors to the W16 Qwen4 artifact."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorObject, TensorSpec
from tools.convert.qwen4_35b_a3b.hcx_w16 import DESTINATION as SOURCE
from tools.convert.qwen4_35b_a3b.w8g128 import original_payload


DESTINATION = ArtifactIdentity(SOURCE.model_id, SOURCE.weights_id + "-fc32")
PREFIX = "experimental/mtp4-fc-delta/"
RANK = 32
WIDTH = 2048


def factor_objects(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"down", "up", "step_gain"}:
            raise ValueError("expected down, up and step_gain arrays from the native FC fit")
        down, up, gains = arrays["down"], arrays["up"], arrays["step_gain"]
    if down.shape != (RANK, WIDTH) or up.shape != (WIDTH, RANK) or gains.shape != (3,):
        raise ValueError("expected rank-32 H2048 factors and three proposal gains")
    tensors = {PREFIX + "down": down, PREFIX + "up_transposed": up.T, PREFIX + "proposal_gains": gains}
    for name, values in tensors.items():
        if values.dtype.kind != "f" or values.dtype.itemsize != 4 or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite FP32 words")
    return tensors


def convert(source: Path, factors: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    tensors = factor_objects(factors)
    with Artifact(source) as artifact, TemporaryDirectory(prefix=".qwen4-mtp-fc32-", dir=output.parent) as pending:
        if artifact.identity != SOURCE:
            raise ValueError(f"expected {SOURCE.weights_id}, received {artifact.identity.weights_id}")
        filesystem = os.statvfs(output.parent)
        if filesystem.f_bavail * filesystem.f_frsize < artifact.file_bytes + 2**20:
            raise OSError("insufficient space for the converted Qwen4 artifact")
        specs = [TensorSpec(obj.name, obj.shape, obj.format, obj.layout, obj.bytes)
                 if isinstance(obj, TensorObject) else ResourceSpec(obj.name, obj.encoding, obj.bytes)
                 for obj in artifact.objects]
        specs.extend(TensorSpec(name, values.shape, "FP32", "contiguous-le-v1") for name, values in tensors.items())
        staged = Path(pending) / output.name
        with ArtifactWriter(staged, DESTINATION, specs) as writer:
            for obj in artifact.objects:
                writer.write(obj.name, original_payload(artifact, obj))
            for name, values in tensors.items():
                writer.write(name, values.astype("<f4", copy=False).tobytes(order="C"))
        with Artifact(staged) as converted:
            for name, values in tensors.items():
                with converted.payload(name) as payload:
                    if payload != values.astype("<f4", copy=False).tobytes(order="C"):
                        raise ValueError(f"{name} differs after conversion")
        os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("factors", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.factors, args.output)
