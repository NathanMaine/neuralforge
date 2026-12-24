"""The download script folds pooling into the model (needs the onnx package)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_model.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("download_model", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _identity_model(path: Path) -> None:
    """A stand-in encoder whose hidden state is an input the test controls."""
    helper = onnx.helper
    hidden = helper.make_tensor_value_info("hidden", onnx.TensorProto.FLOAT, ["b", "s", 2])
    mask = helper.make_tensor_value_info("attention_mask", onnx.TensorProto.INT64, ["b", "s"])
    out = helper.make_tensor_value_info("last_hidden_state", onnx.TensorProto.FLOAT, ["b", "s", 2])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["hidden"], ["last_hidden_state"])],
        "g", [hidden, mask], [out],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def test_pooling_averages_real_tokens_only_and_normalizes(tmp_path):
    source, target = tmp_path / "in.onnx", tmp_path / "out.onnx"
    _identity_model(source)

    _load_script().add_pooling(source, target)

    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == ["sentence_embedding"]
    hidden = np.array([[[3, 0], [3, 8], [100, 100]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]], dtype=np.int64)
    result = session.run(None, {"hidden": hidden, "attention_mask": mask})[0]
    np.testing.assert_allclose(result, [[0.6, 0.8]], rtol=1e-6)


def test_the_cpu_config_drops_the_gpu_memory_settings():
    # One of them names a GPU, which a CPU session does not have.
    config = (SCRIPT.parent.parent / "triton/models/embedding/config.pbtxt").read_text()

    cpu = _load_script().cpu_config(config)

    assert "kind: KIND_CPU" in cpu
    assert "parameters" not in cpu and "gpus" not in cpu
