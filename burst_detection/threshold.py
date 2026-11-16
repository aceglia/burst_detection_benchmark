from .enums import FrequencyBand, ThresholdMethod, TFRMethod
from .process_utils import bandpass_filter, amplitude_envelope, compute_tfr, check_signal_dims
from .burst_detection_utils import detect_bursts_tfr, detect_bursts_timeseries
import numpy as np
from .plot_utils import plot_bursts
from .common import BurstDetectionMethod
from .data_utils import Data


class TimeDomainThresholding(BurstDetectionMethod):
    def __init__(self):
        super().__init__()

    def detect_bursts(
        self,
        data: Data | str,
        fs: float,
        burst_frequency_band: tuple,
        threshold_method: ThresholdMethod = ThresholdMethod.SD,
        high_thresh=3.0,
        low_thresh=None,
        min_duration=0.05,
        bp_filter_order=3,
    ) -> np.ndarray:
        """
        Detects beta bursts using a dual-amplitude threshold.

        Parameters:
        -----------
        signal: np.ndarray
          1D 2D or 3Dnumpy array (n_epochs, n_channels, n_times) of the raw EEG/MEG time series.
        fs: float
          Sampling frequency (Hz).
        threshold_method: ThresholdMethod
          Method for thresholding ('sd' for standard deviation, 'percentile' for percentile-based).
        high_thresh: float | int
          Higher threshold (in units of median amplitude or percentiles in percent) to trigger a burst.
        low_thresh: float | int
          Lower threshold (in units of median amplitude or percentiles in percent) to end a burst.
        min_duration: float
          Minimum burst duration in seconds to filter out transient noise.

        Returns:
        --------
        - self.amplitude_envelope: np.ndarray
            The raw amplitude envelope.
        """
        data = check_signal_dims(data)
        self.frequency_band = burst_frequency_band
        self.is_bursts_computed = True
        self.fs = fs
        self.filtered_signal = bandpass_filter(
            data, self.frequency_band[0], self.frequency_band[1], fs, order=bp_filter_order
        )
        self.amplitude_envelope = amplitude_envelope(self.filtered_signal)
        median_amp = np.median(self.amplitude_envelope, axis=-1, keepdims=True)
        low_thresh = low_thresh if low_thresh is not None else high_thresh

        high_thresh = (
            high_thresh * median_amp
            if threshold_method == ThresholdMethod.SD
            else np.percentile(self.amplitude_envelope, high_thresh, axis=-1, keepdims=True)
        )
        low_thresh = low_thresh * median_amp if threshold_method == ThresholdMethod.SD else high_thresh
        self.threshold = (low_thresh, high_thresh)
        self.bursts = detect_bursts_timeseries(self.amplitude_envelope, fs, high_thresh, low_thresh, min_duration)

    def get_bursts(self):
        return self.bursts

    def plot_bursts(self, data_range=None, show=True, t_range=None):
        if not self.is_bursts_computed:
            raise RuntimeError("Bursts have not been computed yet. Call detect_beta_bursts() first.")

        return plot_bursts(
            signal=self.filtered_signal,
            bursts=self.bursts,
            fs=self.fs,
            time=np.arange(self.filtered_signal.shape[-1]) / self.fs,
            frequency_vector=np.linspace(self.frequency_band[0], self.frequency_band[1], 1),
            envelope=self.amplitude_envelope,
            data_range=data_range,
            tfr_plot=False,
            show=show
        )

    def get_bursts_features(self):
        pass


class FrequencyDomainThresholding(BurstDetectionMethod):
    def __init__(self):
        super().__init__()
        self.tfr = None
        self.signal = None
        self.bursts = None
        self.step = None

    def detect_bursts(
        self,
        frequency_band: tuple,
        data: Data,
        fs: float,
        step: float = 1.0,
        n_freqs_steps: int = None,
        burst_frequency_band: tuple = None,
        tfr_method: TFRMethod = TFRMethod.MORLET,
        power_threshold=5,
        min_duration=0.05,
        min_frequency_width=2,
        wavelet_cycles=7,
        prominence_factor=0.05,
        normalization_method=None,
        detection_time_range=None,
        norm_time_range=None,
        **normalization_kwargs,
    ) -> np.ndarray:
        """
        Detects bursts in the frequency domain based on a specified threshold.

        Parameters:
        -----------
        signal: np.ndarray
          1D numpy array of the raw EEG/MEG time series.
        fs: float
          Sampling frequency (Hz).
        min_duration: float
          Minimum burst duration in seconds to filter out transient noise.
        min_frequency_width: float
          Minimum frequency width in Hz to filter out narrowband noise.
        wavelet_cycles: int
          Number of cycles for the Morlet wavelet.
        prominence_factor: float
            Factor to determine the prominence of peaks in the TFR for burst detection. Based on the maximum value of the TFR, the prominence threshold is set to prominence_factor * max(TFR).
        norm_time_range: tuple
            Time range (in seconds) to use for normalization. Only used when normalization_method is 'median'.
        normalization_method: str
            Method to normalize TFR. Can be None (no normalization), 'median' (normalize by median), or 'papto' (normalize by the aperiodic component). Default is False.
        detection_time_range: tuple
            Time range (in seconds) to use for burst detection. If None, the entire signal is used.
        Returns:
        --------
        self.spectrum: np.ndarray
            The input spectrum.
        """
        super().detect_bursts(frequency_band=frequency_band, step=step, n_freqs_steps=n_freqs_steps)

        if norm_time_range is not None and normalization_method != "median":
            print("Warning: norm_time_range is only used with normalization_method='median'. Ignoring norm_time_range.")
        data = check_signal_dims(data)
        self.burst_frequency_band = burst_frequency_band if burst_frequency_band is not None else frequency_band
        self.fs = fs
        self.signal = data
        self.tfr_raw, self.tfr = compute_tfr(
            self.signal,
            tfr_method,
            self.fs,
            frequency_vector=self.frequency_vector,
            fmin=self.frequency_band[0],
            fmax=self.frequency_band[1],
            wavelet_cycles=wavelet_cycles,
            normalization_method=normalization_method,
            norm_time_range=norm_time_range,
            **normalization_kwargs,
        )

        # recompute vector using the origin processing frequency band
        common_idx = (self.frequency_vector >= burst_frequency_band[0]) & (
            self.frequency_vector <= burst_frequency_band[-1]
        )
        self.tfr = self.tfr[..., common_idx, :]
        self.frequency_vector = self.frequency_vector[common_idx]

        self.bursts = detect_bursts_tfr(
            tfr=self.tfr,
            prominence_factor=prominence_factor,
            threshold=power_threshold,
            fs=self.fs,
            min_duration=min_duration,
            min_frequency_width=min_frequency_width,
            detection_time_range=detection_time_range,
            freqs=self.frequency_vector,
        )
        return self.tfr

    def plot_bursts(self, data_range=None, show=True, colorbar=False, t_range=None):
        if self.tfr is None:
            raise RuntimeError("Bursts have not been computed yet. Call detect_bursts() first.")
        
        return plot_bursts(
            signal=bandpass_filter(self.signal, self.burst_frequency_band[0], self.burst_frequency_band[1], self.fs),
            bursts=self.bursts,
            fs=self.fs,
            time=np.arange(self.signal.shape[-1]) / self.fs,
            frequency_vector=self.frequency_vector,
            tfr=self.tfr,
            tfr_plot=True,
            data_range=data_range,
            show=show,
            colorbar=colorbar
        )

    def get_bursts_features(self):
        burst_group = self.bursts
