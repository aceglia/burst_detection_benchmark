from .enums import FrequencyBand, ThresholdMethod, TFRMethod
from .process_utils import bandpass_filter, amplitude_envelope, compute_tfr, check_signal_dims, norm_tfr
from .burst_detection_utils import detect_bursts_tfr, detect_bursts_timeseries
import numpy as np
from .plot_utils import plot_bursts
from .common import BurstDetectionMethod
from .data_utils import Data


class TimeDomainThresholding(BurstDetectionMethod):
    def __init__(self):
        super().__init__()
        self.filtered_signal = None
        self.amplitude_envelope = None
        self.signal = None

    def window_based_burst_detection(
        self,
        time_windows,
        data: Data | str,
        fs: float,
        burst_frequency_band: tuple,
        threshold_method: ThresholdMethod = ThresholdMethod.SD,
        high_thresh=3.0,
        low_thresh=None,
        min_duration=0.05,
        bp_filter_order=3,
        recompute_signal=True,
    ):
        data = check_signal_dims(data)
        if len(data) != 1:
            raise ValueError(
                "Window-based burst detection is only supported for single-epoch data. Please provide a 1D, 2D array or a 3D array with shape (1, n_channels, n_times)."
            )
        self.frequency_band = burst_frequency_band
        self.time_windows = time_windows
        self.is_bursts_computed = True
        self.fs = fs
        if recompute_signal or self.filtered_signal is None:
            self.filtered_signal = bandpass_filter(
                data, self.frequency_band[0], self.frequency_band[1], fs, order=bp_filter_order
            )
            self.amplitude_envelope = amplitude_envelope(self.filtered_signal)
        windows_slices = [(int(window[0] * fs), int(window[1] * fs)) for window in time_windows]
        if any(slice[1] - slice[0] != windows_slices[0][1] - windows_slices[0][0] for slice in windows_slices):
            min_length = min(slice[1] - slice[0] for slice in windows_slices)
            windows_slices = [(slice[0], slice[0] + min_length) for slice in windows_slices]
        epoched_envelope = np.array(
            [
                self.amplitude_envelope[0, ..., window[0] : window[1]]
                for window in windows_slices
            ]
        )
        self.time_windows = np.array(windows_slices) / fs
        median_amp = np.median(epoched_envelope, axis=-1, keepdims=True)
        low_thresh = low_thresh if low_thresh is not None else high_thresh
        high_thresh = (
            high_thresh * median_amp
            if threshold_method == ThresholdMethod.SD
            else np.percentile(epoched_envelope, high_thresh, axis=-1, keepdims=True)
        )
        low_thresh = low_thresh * median_amp if threshold_method == ThresholdMethod.SD else high_thresh
        self.threshold = (low_thresh, high_thresh)
        self.bursts = detect_bursts_timeseries(
            epoched_envelope,
            fs,
            high_thresh,
            low_thresh,
            min_duration,
            time_init=[window[0] for window in self.time_windows],
        )

    def detect_bursts(
        self,
        data: Data | str,
        fs: float,
        burst_frequency_band: tuple,
        threshold_method: ThresholdMethod = ThresholdMethod.SD,
        high_thresh=3.0,
        low_thresh=None,
        time_range=None,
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
        if self.filtered_signal is None:
            self.filtered_signal = bandpass_filter(
                data, self.frequency_band[0], self.frequency_band[1], fs, order=bp_filter_order
            )
            self.amplitude_envelope = amplitude_envelope(self.filtered_signal)
        if time_range is not None:
            sample_range = (int(time_range[0] * fs), int(time_range[1] * fs))
        median_amp = np.median(self.amplitude_envelope[..., sample_range[0] : sample_range[1]], axis=-1, keepdims=True)
        low_thresh = low_thresh if low_thresh is not None else high_thresh
        high_thresh = (
            high_thresh * median_amp
            if threshold_method == ThresholdMethod.SD
            else np.percentile(
                self.amplitude_envelope[..., sample_range[0] : sample_range[1]], high_thresh, axis=-1, keepdims=True
            )
        )
        low_thresh = low_thresh * median_amp if threshold_method == ThresholdMethod.SD else high_thresh
        self.threshold = (low_thresh, high_thresh)
        self.bursts = detect_bursts_timeseries(
            self.amplitude_envelope, fs, high_thresh, low_thresh, min_duration, time_range=time_range
        )

    def get_bursts(self):
        return self.bursts

    def plot_bursts(
        self, data_range=None, epoch_idx=None, channel_idx=None, show=True, t_range=None, t_display_range=None, show_threshold=True
    ):
        if not self.is_bursts_computed:
            raise RuntimeError("Bursts have not been computed yet. Call detect_beta_bursts() first.")
        if self.time_windows is not None:
            processed_signal = np.array(
                [
                    self.filtered_signal[0, ..., int(window[0] * self.fs) : int(window[1] * self.fs)]
                    for window in self.time_windows
                ]
            )
            envelope = np.array(
                [
                    self.amplitude_envelope[0, ..., int(window[0] * self.fs) : int(window[1] * self.fs)]
                    for window in self.time_windows
                ]
            )
        else:
            processed_signal = self.filtered_signal
            envelope = self.amplitude_envelope
        return plot_bursts(
            signal=processed_signal,
            bursts=self.bursts,
            fs=self.fs,
            time=np.arange(processed_signal.shape[-1]) / self.fs,
            frequency_vector=np.linspace(self.frequency_band[0], self.frequency_band[1], 1),
            envelope=envelope,
            data_range=data_range,
            epoch_idx=epoch_idx,
            channel_idx=channel_idx,
            tfr_plot=False,
            show=show,
            t_display_range=t_display_range,
            show_threshold=show_threshold,
        )

    def get_bursts_statistics(self, time_range=None, **kwargs):
        return super().get_bursts_statistics(self.__class__.__name__, time_range=time_range)


class FrequencyDomainThresholding(BurstDetectionMethod):
    def __init__(self):
        super().__init__()
        self.tfr = None
        self.tfr_raw = None
        self.signal = None
        self.bursts = None
        self.step = None
        self.time_windows = None

    def window_based_burst_detection(
        self,
        time_windows,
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
        norm_over_windows=True,
        recompute_tfr=True,
        bandpass_filter_order=3,
        band_pass_filter=True,
        n_job=2,
        **normalization_kwargs,
    ):
        super().detect_bursts(frequency_band=frequency_band, step=step, n_freqs_steps=n_freqs_steps)
        self.burst_frequency_band = burst_frequency_band if burst_frequency_band is not None else frequency_band
        self.fs = fs
        if recompute_tfr or self.tfr is None or self.tfr_raw is None:
            data = check_signal_dims(data)
            if len(data) != 1:
                raise ValueError(
                    "Window-based burst detection is only supported for single-epoch data. Please provide a 1D, 2D array or a 3D array with shape (1, n_channels, n_times)."
                )
            self.filtered_signal = data
            self.signal = data

            if band_pass_filter:
                self.filtered_signal = bandpass_filter(
                    self.filtered_signal,
                    self.frequency_band[0],
                    self.frequency_band[1],
                    self.fs,
                    bandpass_filter_order,
                )
            self.tfr_raw = compute_tfr(
                self.filtered_signal,
                tfr_method,
                self.fs,
                frequency_vector=self.frequency_vector,
                fmin=self.frequency_band[0],
                fmax=self.frequency_band[1],
                wavelet_cycles=wavelet_cycles,
                n_job=n_job,
            )
        # if len(set(all_lengths)) > 1:
        #     raise ValueError("All time windows must have the same length for window-based burst detection.")
        windows_slices = [(int(window[0] * fs), int(window[1] * fs)) for window in time_windows]
        if any(window[1] - window[0] != windows_slices[0][1] - windows_slices[0][0] for window in windows_slices):
            min_length = min(window[1] - window[0] for window in windows_slices)
            windows_slices = [(window[0], window[0] + min_length) for window in windows_slices]
        self.time_windows = np.array(windows_slices) / fs
        tfr_epoched = np.array(
            [self.tfr_raw[0, ..., window[0]:window[1]] for window in windows_slices]
        )
        if norm_over_windows:
            self.tfr, self.time_vector = norm_tfr(
                tfr_epoched,
                raw_data=self.signal,
                frequencies=self.frequency_vector,
                method=normalization_method,
                fs=self.fs,
                **normalization_kwargs,
            )
        else:
            raise ValueError(
                "Normalization over the entire signal is not implemented yet. Please set norm_over_windows=True."
            )
        # recompute vector using the origin processing frequency band
        common_idx = (self.frequency_vector >= burst_frequency_band[0]) & (
            self.frequency_vector <= burst_frequency_band[-1]
        )
        self.tfr = self.tfr[..., common_idx, :]
        self.frequency_vector = self.frequency_vector[common_idx]
        time_init_list = [window[0] for window in self.time_windows]
        self.bursts = detect_bursts_tfr(
            tfr=self.tfr,
            prominence_factor=prominence_factor,
            threshold=power_threshold,
            fs=self.fs,
            min_duration=min_duration,
            min_frequency_width=min_frequency_width,
            time_init=time_init_list,
            freqs=self.frequency_vector,
        )
        return self.tfr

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
        bandpass_filter_order=3,
        band_pass_filter=True,
        n_job=2,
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
        self.burst_frequency_band = burst_frequency_band if burst_frequency_band is not None else frequency_band
        self.fs = fs
        if self.tfr is None or self.tfr_raw is None:
            data = check_signal_dims(data)
            self.signal = data
            self.filtered_signal = data
            if band_pass_filter:
                self.filtered_signal = bandpass_filter(
                    self.filtered_signal, self.frequency_band[0], self.frequency_band[1], self.fs, bandpass_filter_order
                )
            self.tfr_raw = compute_tfr(
                self.filtered_signal,
                tfr_method,
                self.fs,
                frequency_vector=self.frequency_vector,
                fmin=self.frequency_band[0],
                fmax=self.frequency_band[1],
                wavelet_cycles=wavelet_cycles,
                n_job=n_job,
            )
        self.tfr, self.time_vector = norm_tfr(
            self.tfr_raw,
            raw_data=self.filtered_signal,
            frequencies=self.frequency_vector,
            method=normalization_method,
            norm_time_range=norm_time_range,
            fs=self.fs,
            **normalization_kwargs,
        )
        # recompute vector using the origin processing frequency band
        common_idx = (self.frequency_vector >= burst_frequency_band[0]) & (
            self.frequency_vector <= burst_frequency_band[-1]
        )
        self.tfr = self.tfr[..., common_idx, :]
        self.frequency_vector = self.frequency_vector[common_idx]
        sample_range = (
            (int(detection_time_range[0] * self.fs), int(detection_time_range[1] * self.fs))
            if detection_time_range is not None
            else (0, self.tfr.shape[-1])
        )
        self.tfr = self.tfr[..., sample_range[0] : sample_range[1]]
        self.bursts = detect_bursts_tfr(
            tfr=self.tfr,
            prominence_factor=prominence_factor,
            threshold=power_threshold,
            fs=self.fs,
            min_duration=min_duration,
            min_frequency_width=min_frequency_width,
            time_vector=self.time_vector,
            freqs=self.frequency_vector,
        )
        return self.tfr

    def plot_bursts(
        self,
        data_range=None,
        epoch_idx=None,
        channel_idx=None,
        show=True,
        colorbar=False,
        t_range=None,
        t_display_range=None,
        average_frequency=False,
        show_threshold=False,
    ):
        if self.tfr is None:
            raise RuntimeError("Bursts have not been computed yet. Call detect_bursts() first.")
        processed_signal = self.filtered_signal if not np.all(np.equal(self.filtered_signal, self.signal)) else None
        if processed_signal is None:
            processed_signal = bandpass_filter(
                self.signal, self.burst_frequency_band[0], self.burst_frequency_band[1], self.fs
            )
        if self.time_windows is not None:
            processed_signal = np.array(
                [
                    processed_signal[0, ..., int(window[0] * self.fs) : int(window[1] * self.fs)]
                    for window in self.time_windows
                ]
            )
        return plot_bursts(
            signal=processed_signal,
            bursts=self.bursts,
            fs=self.fs,
            time=np.arange(processed_signal.shape[-1]) / self.fs,
            frequency_vector=self.frequency_vector,
            tfr=self.tfr,
            tfr_plot=True,
            data_range=data_range,
            epoch_idx=epoch_idx,
            channel_idx=channel_idx,
            show=show,
            colorbar=colorbar,
            t_range=t_range,
            t_display_range=t_display_range,
            show_threshold=show_threshold,
            average_frequency=average_frequency,
        )

    def get_bursts_statistics(self, time_range=None, freq_range=None):
        return super().get_bursts_statistics(self.__class__.__name__, time_range=time_range, freq_range=freq_range)
