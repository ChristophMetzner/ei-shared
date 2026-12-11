from conftest import load_config


def test_config_composes():
    cfg = load_config()
    assert cfg.project_id
    assert cfg.task.name == "example"
    assert {"paths", "tracking", "seed"} <= set(cfg)


def test_override():
    cfg = load_config(["seed=7", "task.n_subjects=3"])
    assert cfg.seed == 7
    assert cfg.task.n_subjects == 3
