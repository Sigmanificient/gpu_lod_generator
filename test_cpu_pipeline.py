import torch

from gpu_lod_generator.preprocessing import PreprocessingPipeline


def test_preprocess_mesh_on_cpu(tmp_path):
    mesh_path = tmp_path / "tetrahedron.obj"
    mesh_path.write_text(
        "v -1 -1 -1\nv 1 -1 -1\nv 0 1 -1\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
    )

    result = PreprocessingPipeline(N=8, device="cpu").run(str(mesh_path))

    assert result.vertices_grid.device.type == "cpu"
    assert result.tri_min.shape == (4, 3)
    assert result.tri_max.shape == (4, 3)
    assert result.n_candidates.shape == (4,)
    assert result.vertices_grid.min().item() >= 2.0
    assert result.vertices_grid.max().item() <= 6.0


def test_auto_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    pipeline = PreprocessingPipeline(device="auto")

    assert pipeline.device == torch.device("cpu")
