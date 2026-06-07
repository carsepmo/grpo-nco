import math

import lightning as L


class TemperatureAnnealingCallback(L.Callback):
    """Anneal rollout sampling temperature from T_init to T_final over anneal_epochs."""

    def __init__(
        self,
        T_init: float = 2.0,
        T_final: float = 1.0,
        anneal_epochs: int = 50,
        schedule: str = "linear",
    ):
        super().__init__()
        self.T_init = float(T_init)
        self.T_final = float(T_final)
        self.anneal_epochs = max(1, int(anneal_epochs))
        self.schedule = schedule

    def _compute_temperature(self, epoch: int) -> float:
        progress = min(1.0, epoch / self.anneal_epochs)

        if self.schedule == "linear":
            return self.T_init + (self.T_final - self.T_init) * progress

        if self.schedule == "cosine":
            return self.T_final + 0.5 * (self.T_init - self.T_final) * (1 + math.cos(math.pi * progress))

        if self.schedule == "exponential":
            ratio = self.T_final / max(self.T_init, 1e-8)
            return self.T_init * (ratio ** progress)

        return self.T_final

    def on_train_epoch_start(self, trainer, pl_module):
        epoch = trainer.current_epoch
        temp = self._compute_temperature(epoch)
        pl_module._current_temperature = temp
        pl_module.log("train/temperature", temp, prog_bar=True, logger=True)
