"""Checkpoint representation shared by training, calibration and export."""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import helper

from funkbild_train.export_onnx import _pack_weights
from funkbild_train.weights import decode_weights, encode_weights


@pytest.mark.parametrize("shape", [(256, 256), (128, 512, 1, 1)])
def test_compact_projections_round_trip_with_one_scale_per_input(shape) -> None:
    weight = torch.randn(shape, generator=torch.Generator().manual_seed(74))
    weight[:, 0] = 0.0
    weight[:, 1] *= 0.001
    key = "backbone.projection.weight"
    original = {
        key: weight,
        "backbone.depthwise.weight": torch.randn(2048, 1, 7, 7),
        "backbone.norm.weight": torch.randn(1024),
        "backbone.bn.num_batches_tracked": torch.tensor(5),
        "head.weight": weight.clone(),
    }
    packed, scales = encode_weights(original, "int8")
    assert set(scales) == {key}
    assert packed[key].dtype == torch.int8
    assert packed["backbone.depthwise.weight"].dtype == packed["head.weight"].dtype == torch.float16
    assert packed["backbone.norm.weight"].dtype == torch.float32
    assert packed["backbone.bn.num_batches_tracked"].dtype == torch.long
    assert torch.all(scales[key] > 0)

    decoded = decode_weights({"model_state_dict": packed, "weight_scales": scales})
    assert decoded[key].dtype == torch.float32
    assert decoded[key].shape == weight.shape
    assert torch.all((decoded[key] - weight).abs() <= 0.5001 * scales[key])
    assert torch.count_nonzero(decoded[key][:, 0]) == 0
    assert packed[key].dtype == torch.int8  # Reusable for export.

    full, scales = encode_weights(original, "fp32")
    assert not scales
    assert torch.equal(decode_weights({"model_state_dict": full})[key], weight)


@pytest.mark.parametrize("shared", [False, True])
def test_export_folds_only_exclusive_projection_transposes(tmp_path, shared) -> None:
    name = "backbone.fc.weight"
    weight = torch.randn((384, 192), generator=torch.Generator().manual_seed(74))
    packed, scales = encode_weights({name: weight}, "int8")
    checkpoint = {"model_state_dict": packed, "weight_scales": scales}
    expected = decode_weights(checkpoint)[name].numpy()
    nodes = [helper.make_node("Transpose", [name], ["transposed"], perm=[1, 0])]
    outputs = [helper.make_tensor_value_info("transposed", onnx.TensorProto.FLOAT, expected.T.shape)]
    if shared:
        nodes.append(helper.make_node("Identity", [name], ["original"]))
        outputs.append(helper.make_tensor_value_info("original", onnx.TensorProto.FLOAT, expected.shape))
    graph = helper.make_graph(nodes, "layout", [], outputs, [onnx.numpy_helper.from_array(expected, name)])
    path = tmp_path / "weights.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), path)

    _pack_weights(path, checkpoint, dynamo=False)
    ops = [n.op_type for n in onnx.load(path).graph.node]
    assert ("Transpose" in ops) == shared
    assert ("DequantizeLinear" in ops) != shared
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = session.run(None, {})
    np.testing.assert_array_equal(result[0], expected.T)
    if shared:
        np.testing.assert_array_equal(result[1], expected)
