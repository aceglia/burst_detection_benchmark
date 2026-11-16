import numpy as np
import pandas as pd


class BurstGroup:
    """
    A class to represent a group of bursts, meaning for a single channel or trial. It provides methods to compute burst characteristics such as burst rate and total burst volume.

    """

    def __init__(
        self,
        bursts: list,
        signal: np.ndarray = None,
        fs: float = None,
        tfr: np.ndarray = None,
        freq_range: tuple = None,
    ):
        self.bursts = bursts
        self.signal = signal
        self.freq_range = freq_range
        self.fs = fs
        self.tfr = tfr
        self.condition = None
        self.epoch_idx = None
        self.channel_idx = None

    def get_burst_rate(self, time_range: tuple) -> float:
        """
        Calculate the burst rate for a given time range.

        Parameters:
        fs: float
            Sampling frequency of the signal.
        signal: np.ndarray
            The signal data.
        time_range: tuple
            A tuple specifying the start and end times for the burst rate calculation

        Returns:
        float: The burst rate.
        """
        return len([burst for burst in self.bursts if burst.is_bursting(time_range)]) / (time_range[1] - time_range[0])

    def get_burst_count(self, time_range: tuple) -> int:
        """
        Calculate the number of bursts for a given time range.

        Parameters:
        time_range: tuple
            A tuple specifying the start and end times for the burst count calculation

        Returns:
        int: The number of bursts.
        """
        return len([burst for burst in self.bursts if burst.is_bursting(time_range)])

    def get_burst_volume(self, tfr=None, time_range=None, threshold=None):
        """
        tfr: (epochs, channels, freqs, times)
        """
        if tfr is None:
            return None
        if time_range is None:
            start_idx = 0
            end_idx = tfr.shape[-1]
        else:
            start_idx = int(time_range[0] * self.fs)
            end_idx = int(time_range[1] * self.fs)
            
        tfr_window = tfr[..., start_idx:end_idx]
        threshold = np.median(tfr_window, axis=-1) * threshold
        burst_power = np.where(tfr_window >= np.asarray(threshold)[..., None, None], tfr_window, 0)
        burst_volume = np.trapezoid(burst_power, axis=-1).sum(axis=-1)

        return burst_volume

    def append_burst(self, burst):
        self.bursts.append(burst)

    def get_pd(self):
        dict_tmp = {
            "burst_rate": self.get_burst_rate((0, len(self.signal) / self.fs)),
            "burst_volume": self.get_burst_volume(),
            "condition": self.condition,
            "epoch_idx": self.epoch_idx,
            "channel_idx": self.channel_idx,
        }
        return pd.DataFrame(dict_tmp, index=[0])

    def get_features(self, tfr=None, time_range=None):
        dict_features = {
            "burst_count": self.get_burst_count(time_range),
            "burst_rate": self.get_burst_rate(time_range),
            "burst_volume": self.get_burst_volume(tfr),
        }
        return dict_features


class Burst:
    def __init__(
        self, start_time, end_time, peak_freq=None, peak_time=None, peak_amplitude=None, low_freq=None, high_freq=None
    ):
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.start_time = start_time
        self.end_time = end_time
        self.peak_freq = peak_freq
        self.peak_time = peak_time
        self.peak_amplitude = peak_amplitude
        self.threshold = None  # Initialize threshold to None

    def to_dict(self):
        return {
            "low_freq": self.low_freq,
            "high_freq": self.high_freq,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "freq_span": self.freq_span,
            "duration": self.duration,
            "peak_freq": self.peak_freq,
            "peak_time": self.peak_time,
            "peak_amplitude": self.peak_amplitude,
            "threshold": self.threshold,
        }

    @property
    def freq_span(self):
        if self.low_freq is not None and self.high_freq is not None:
            return self.high_freq - self.low_freq
        else:
            return None

    @property
    def duration(self):
        return self.end_time - self.start_time

    def is_bursting(self, time_range):
        if self.peak_time is None:
            return False
        return time_range[0] <= self.peak_time <= time_range[1]

    @property
    def volume(self):
        if self.freq_span is not None and self.duration is not None:
            mean_centered_signal = self.amplitude_vector - np.mean(self.amplitude_vector)
            return np.trapz(mean_centered_signal, dx=1.0) * self.freq_span * self.duration

        else:
            return None

    def __repr__(self):
        return (
            f"FrequencyBurst(low_freq={self.low_freq:.3f}, high_freq={self.high_freq:.3f}, "
            f"start_time={self.start_time:.3f}, end_time={self.end_time:.3f}, freq_span={self.freq_span:.3f}, duration={self.duration:.3f}, peak_freq={self.peak_freq:.3f}, peak_time={self.peak_time:.3f}, peak_amplitude={self.peak_amplitude:.3f})"
        )

    @classmethod
    def from_dict(cls, burst_dict):
        return cls(
            low_freq=burst_dict["low_freq"],
            high_freq=burst_dict["high_freq"],
            start_time=burst_dict["start_time"],
            end_time=burst_dict["end_time"],
            peak_freq=burst_dict["peak_freq"],
            peak_time=burst_dict["peak_time"],
            peak_amplitude=burst_dict["peak_amplitude"],
        )


def get_burst_features(bursts, tfr, frequency_vector, fs):
    features = []
    for burst in bursts:
        features.append(burst.to_dict())
    return pd.DataFrame(features)