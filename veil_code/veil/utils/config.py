"""Carga de configs YAML con omegaconf."""
from pathlib import Path
from omegaconf import OmegaConf, DictConfig


def load_config(path: str | Path) -> DictConfig:
    path = Path(path)
    cfg = OmegaConf.load(path)
    cfg.config_name = path.stem
    return cfg


def save_config(cfg: DictConfig, path: str | Path) -> None:
    OmegaConf.save(cfg, path)
