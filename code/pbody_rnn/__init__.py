"""Linear p-body task-trained RNN (Clark et al. 2026, SI.7 generalization)."""

from .config import ModelConfig, TrainConfig
from .model import PBodyRNN
from .dynamics import rollout, project_sphere
from .tasks import sine_wave_target, TASKS
from .train import train, train_langevin, train_gd, energy, mse

__all__ = [
    "ModelConfig",
    "TrainConfig",
    "PBodyRNN",
    "rollout",
    "project_sphere",
    "sine_wave_target",
    "TASKS",
    "train",
    "train_langevin",
    "train_gd",
    "energy",
    "mse",
]
