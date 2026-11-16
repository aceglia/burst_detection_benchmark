from abc import ABC, abstractmethod
import numpy as np


class BurstDetectionMethod(ABC):
    def __init__(self):
        self.event_file = None
        self.frequency_band = None
        self.fs = None
        self.bursts = None
        self.data = None

    @abstractmethod
    def detect_bursts(self, *args, **kwargs):
        self.frequency_band = kwargs.get("frequency_band", self.frequency_band)
        step = kwargs.get("step", None)
        self.log_freqs = kwargs.get("log_freqs", False)
        n_freqs_steps = kwargs.get("n_freqs_steps", None)
        fmin, fmax = self.frequency_band
        if step is not None and n_freqs_steps is not None:
            raise ValueError("Specify either 'step' or 'n_freqs_steps', not both.")
        self.step = step
        n_freqs_steps_tmp = int((fmax - fmin) / self.step) + 1 if self.step is not None else 100
        self.n_freqs_steps = n_freqs_steps if n_freqs_steps is not None else n_freqs_steps_tmp
        freq_funct = np.logspace if self.log_freqs else np.linspace
        self.frequency_vector = (
            freq_funct(np.log10(fmin), np.log10(fmax), self.n_freqs_steps)
            if self.log_freqs
            else np.linspace(fmin, fmax, self.n_freqs_steps)
        )

    @abstractmethod
    def plot_bursts(self, *args, **kwargs):
        pass

    @abstractmethod
    def get_bursts_features(self, *args, **kwargs):
        pass
