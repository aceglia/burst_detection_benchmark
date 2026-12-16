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
        self.above_threshold_tfr = None
        self.tfr = tfr
        self.condition = None
        self.epoch_idx = None
        self.channel_idx = None

    def _check_time_range(self, time_range):
        if self.signal is not None and self.fs is not None:
            time_range = time_range if time_range is not None else (0, self.signal.shape[-1] / self.fs)
        elif self.tfr is not None and self.fs is not None:
            time_range = time_range if time_range is not None else (0, self.tfr.shape[-1] / self.fs)
        else:
            time_range = time_range if time_range is not None else (0, 1)
        return time_range

    def _check_freq_range(self, freq_range):
        if self.freq_range is not None:
            freq_range = freq_range if freq_range is not None else self.freq_range
        elif self.tfr is not None:
            freq_range = freq_range if freq_range is not None else (0, self.tfr.shape[-2])
        else:
            freq_range = freq_range if freq_range is not None else (0, 1) # this case should not happen, but just in case
        return freq_range

    def get_burst_rate(self, time_range: tuple, freq_range: tuple = None) -> float:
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
        time_range = self._check_time_range(time_range)
        return self.get_burst_count(time_range, freq_range) / (time_range[1] - time_range[0])

    def get_burst_count(self, time_range: tuple, freq_range: tuple = None) -> int:
        """
        Calculate the number of bursts for a given time range.

        Parameters:
        time_range: tuple
            A tuple specifying the start and end times for the burst count calculation

        Returns:
        int: The number of bursts.
        """
        time_range = self._check_time_range(time_range)
        freq_range = self._check_freq_range(freq_range)
        return len([burst for burst in self.bursts if burst.is_bursting(time_range, freq_range)])

    def append_burst(self, burst):
        self.bursts.append(burst)

    def substract_window_start(self, window_start_bursts):
        for burst in self.bursts:
            burst.substract_window_start(window_start_bursts)

    def get_statistics(self, time_range=None, freq_range=None, window_init_time=0):
        if self.bursts is None or len(self.bursts) == 0:
            return pd.DataFrame({
                "burst_rate": [None],
                "burst_volume": [None],
                "burst_count": [0],
                "bursts_duration": [None],
                "burst_onsets": [None],
                "bursts_freq_span": [None],
                "burst_amplitude": [None],
                "condition": [self.condition],
                "epoch_idx": [self.epoch_idx],
                "channel_idx": [self.channel_idx],
            })
        time_range = self._check_time_range(time_range)
        freq_range = self._check_freq_range(freq_range)
        burst_in_time_range = [burst for burst in self.bursts if burst.is_bursting(time_range, freq_range)]
        dict_tmp = {
            "burst_rate": [self.get_burst_rate(time_range, freq_range) for _ in range(len(burst_in_time_range))],
            "burst_count": [self.get_burst_count(time_range, freq_range) for _ in range(len(burst_in_time_range))],
            "burst_volume": [burst.get_volume(self.tfr, self.fs) for burst in burst_in_time_range],
            "burst_amplitude": [burst.peak_amplitude for burst in burst_in_time_range],
            "burst_onsets": [burst.start_time + window_init_time for burst in burst_in_time_range],
            "burst_time_peaks": [burst.peak_time + window_init_time for burst in burst_in_time_range],
            "bursts_duration": [burst.duration for burst in burst_in_time_range],
            "bursts_freq_span": [burst.freq_span for burst in burst_in_time_range],
            "condition": [self.condition for _ in range(len(burst_in_time_range))],
            "epoch_idx": [self.epoch_idx for _ in range(len(burst_in_time_range))],
            "channel_idx": [self.channel_idx for _ in range(len(burst_in_time_range))],
        }
        return pd.DataFrame(dict_tmp)

    def merge_burst_groups(self, other_burst_group):
        if not isinstance(other_burst_group, BurstGroup):
            raise ValueError("The other object must be an instance of BurstGroup.")
        self.bursts.extend(other_burst_group.bursts)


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

    def substract_window_start(self, window_start):
        self.start_time -= window_start
        self.end_time -= window_start
        self.peak_time -= window_start
        return self

    @property
    def freq_span(self):
        if self.low_freq is not None and self.high_freq is not None:
            return self.high_freq - self.low_freq
        else:
            return None

    @property
    def duration(self):
        return self.end_time - self.start_time

    def is_bursting(self, time_range=None, freq_range=None):
        if self.peak_time is None:
            return False
        if time_range is None:
            time_range = (self.start_time, self.end_time)
        time_condition = time_range[0] <= self.peak_time <= time_range[1]
        if freq_range is not None and self.peak_freq is not None:
            freq_condition = freq_range[0] <= self.peak_freq <= freq_range[1]
            return time_condition and freq_condition
        return time_condition

    def get_volume(self, tfr, fs):
        if tfr is not None and fs is not None:
            tfr_window = tfr[..., int(self.start_time * fs):int(self.end_time * fs)]
            burst_power = np.where(tfr_window >= np.asarray(self.threshold)[..., None, None], tfr_window, 0)
            burst_volume = np.trapezoid(burst_power, axis=-1).sum(axis=-1)
            if isinstance(burst_volume, np.ndarray) and burst_volume.size == 1:
                return burst_volume.item()
            return burst_volume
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
