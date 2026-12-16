from abc import ABC, abstractmethod
from multiprocessing import Pool
import multiprocessing
import numpy as np
import pandas as pd
from itertools import chain

# Module-level worker state
_WORKER_GROUPS = None
_WORKER_FREQ_RANGE = None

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
    def window_based_burst_detection(self, time_windows, *args, **kwargs):
        """
        Detect bursts within specified time windows.

        Parameters:
        -----------
        windows : list of tuples
            List of time windows (start_time, end_time) for burst detection.
        *args, **kwargs : additional arguments
            Additional arguments to pass to the detect_bursts method.
        """
        pass

    def substract_window_start_bursts(self, window_start_bursts):
        """
        Align detected bursts to specified time windows.

        Parameters:
        -----------
        time_windows : list of tuples
            List of time windows (start_time, end_time) for aligning bursts.
        """
        if isinstance(window_start_bursts, (int, float)):
            window_start_bursts = [window_start_bursts] * len(self.bursts)
        elif len(window_start_bursts) != len(self.bursts):
            window_start_bursts = [window_start_bursts[0]] * len(self.bursts)
        if self.bursts is None:
            raise ValueError("Bursts have not been detected yet. Please run detect_bursts first.")
        for epoch in self.bursts.keys():
            bursts = self.bursts[epoch]
            for key, burst in bursts.items():
                if burst is not None:
                    burst.substract_window_start(window_start_bursts[epoch])

    @abstractmethod
    def plot_bursts(self, *args, **kwargs):
        pass

    @abstractmethod
    def get_bursts_statistics(self, name: str, time_range: float = None, freq_range: float = None, *args, **kwargs):
        if time_range is not None and (not isinstance(time_range, (tuple, list, np.ndarray)) and len(time_range) != len(self.bursts.keys()) and len(time_range) != 2):
            raise ValueError("time_range must be a tuple of length 2 or a list of tuples with length equal to the number of epochs.")
        elif time_range is not None and len(time_range) == 2:
            time_range = [time_range] * len(self.bursts.keys())
        else:
            time_range = [None] * len(self.bursts.keys())
        if freq_range is not None and (not isinstance(freq_range, (tuple, list, np.ndarray)) and len(freq_range) != len(self.bursts.keys()) and len(freq_range) != 2):
            raise ValueError("freq_range must be a tuple of length 2 or a list of tuples with length equal to the number of epochs.")
        elif freq_range is not None and len(freq_range) == 2:
            freq_range = [freq_range] * len(self.bursts.keys())
        else:
            freq_range = [None] * len(self.bursts.keys())
        burst_stats_pd = None
        for epoch in self.bursts.keys():
            bursts = self.bursts[epoch]
            for key, burst in bursts.items():
                if burst is not None:
                    pd_tmp = burst.get_statistics(time_range[epoch], freq_range=freq_range[epoch])
                    burst_stats_pd = pd.concat([burst_stats_pd, pd_tmp], ignore_index=True)
        return burst_stats_pd

    def get_moving_average_statistics(self, window_size, step_size, time_range=None, freq_range=None, n_jobs=1):
        """
        Compute moving average statistics of bursts over specified time windows.

        Parameters:
        -----------
        window_size : float
            Size of the moving window in seconds.
        step_size : float
            Step size for moving the window in seconds.
        time_range : tuple, optional
            Time range (start_time, end_time) for computing statistics. If None, uses the entire signal duration.

        Returns:
        --------
        pd.DataFrame
            DataFrame containing moving average statistics of bursts.
        """       
        if time_range is not None and (not isinstance(time_range, (tuple, list, np.ndarray)) and len(time_range) != len(self.bursts.keys()) and len(time_range) != 2):
            raise ValueError("time_range must be a tuple of length 2 or a list of tuples with length equal to the number of epochs.")
        elif time_range is not None and len(time_range) == 2:
            time_range = [time_range] * len(self.bursts.keys())
        else:
            time_range = [None] * len(self.bursts.keys())
        if freq_range is not None and (not isinstance(freq_range, (tuple, list, np.ndarray)) and len(freq_range) != len(self.bursts.keys()) and len(freq_range) != 2):
            raise ValueError("freq_range must be a tuple of length 2 or a list of tuples with length equal to the number of epochs.")
        elif freq_range is not None and len(freq_range) == 2:
            freq_range = [freq_range] * len(self.bursts.keys())
        else:
            freq_range = [None] * len(self.bursts.keys())

        burst_stats_pd = None
        merged = {
            ch: list(chain.from_iterable([epoch[ch]] for epoch in self.bursts.values()))
            for ch in (0, 1)
        }
        moving_avg_stats = None
        for chan, groups in merged.items():
            if groups is not None:
                fs = groups[0].fs if groups[0].fs is not None else self.fs
                min_possible_step_size = 1 / fs if fs is not None else 0.001
                if step_size < min_possible_step_size:
                    step_size = min_possible_step_size
                    print(f"Warning: step_size is smaller than the minimum possible step size based on the sampling frequency. Setting step_size to {min_possible_step_size}.")
                time_range_tmp = np.unique([group._check_time_range(time_range[g]) for g, group in enumerate(groups)])
                freq_range_tmp = np.unique([group._check_freq_range(freq_range[g]) for g, group in enumerate(groups)])
                if len(freq_range_tmp) != 2:
                    raise ValueError("Different frequency ranges detected across epochs. Please provide a consistent frequency range for all epochs.")
                if len(time_range_tmp) != 2:
                    raise ValueError("Different time ranges detected across epochs. Please provide a consistent time range for all epochs.")
                if n_jobs > 1:
                    stats = self._process_multiproc_window_stats(groups, window_size, step_size, time_range_tmp, freq_range_tmp, n_jobs=n_jobs)
                else:
                    stats = self._process_singleproc_window_stats(groups, window_size, step_size, time_range_tmp, freq_range_tmp)
                moving_avg_stats = pd.concat([moving_avg_stats, stats], ignore_index=True)

        return moving_avg_stats       

    @staticmethod
    def _init_window_worker(groups, freq_range):
        """Initialize data once in each worker process."""
        global _WORKER_GROUPS, _WORKER_FREQ_RANGE
        _WORKER_GROUPS = groups
        _WORKER_FREQ_RANGE = freq_range

    @staticmethod
    def _compute_window_stats_worker(window):
        """Compute statistics for one window using worker-local data."""
        start_time, end_time = window

        stats = [
            group.get_statistics(
                time_range=(start_time, end_time),
                freq_range=_WORKER_FREQ_RANGE
            )
            for group in _WORKER_GROUPS
        ]

        stats = pd.concat(stats, ignore_index=True)

        stats = stats[
            [
                'burst_rate',
                'burst_volume',
                'burst_count',
                'bursts_duration',
                'burst_amplitude',
                'bursts_freq_span',
                'channel_idx'
            ]
        ]

        stats.fillna(np.nan, inplace=True)
        stats = stats.groupby(['channel_idx']).mean().reset_index()
        stats['average_time'] = start_time + (end_time - start_time) / 2
        return stats

    @staticmethod
    def _compute_window_stats(groups, window, freq_range):
        start_time, end_time = window
        stats = [group.get_statistics(time_range=(start_time, end_time), freq_range=freq_range) for g, group in enumerate(groups)]
        stats = pd.concat(stats, ignore_index=True)
        stats = stats[['burst_rate', 'burst_volume', 'burst_count', 'bursts_duration', 'burst_amplitude', 'bursts_freq_span', 'channel_idx']]
        stats.fillna(np.nan, inplace=True)
        stats = stats.groupby(['channel_idx']).mean().reset_index()
        stats['average_time'] = start_time + (end_time - start_time) / 2
        return stats

    def _process_multiproc_window_stats(self, groups, window_size, step_size, time_range_tmp, freq_range_tmp, n_jobs=4):
        """Process window statistics in parallel."""
        all_windows_starts = np.arange(time_range_tmp[0], time_range_tmp[1] - window_size + step_size, step_size)
        all_windows = [(start_time, start_time + window_size) for start_time in all_windows_starts]
        n_jobs = min(n_jobs, len(all_windows), multiprocessing.cpu_count())
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(
            processes=n_jobs,
            initializer=self._init_window_worker,
            initargs=(groups, freq_range_tmp)
        ) as pool:
            results = pool.map(
                self._compute_window_stats_worker,
                all_windows,
                chunksize=max(1, len(all_windows) // (n_jobs * 4))
            )
        return pd.concat(results, ignore_index=True)

    def _process_singleproc_window_stats(self, groups, window_size, step_size, time_range_tmp, freq_range_tmp):
        moving_avg_stats = None
        for start_time in np.arange(time_range_tmp[0], time_range_tmp[1] - window_size + step_size, step_size):
            end_time = start_time + window_size
            stats = self._compute_window_stats(groups, (start_time, end_time), freq_range_tmp)
            moving_avg_stats = pd.concat([moving_avg_stats, stats], ignore_index=True)
        return moving_avg_stats
