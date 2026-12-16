from .process_utils import calculate_fwhm
import numpy as np
from .burst import Burst, BurstGroup
from skimage.morphology import h_maxima
from scipy.stats import chi2


def detect_bursts_tfr(
    tfr,
    prominence_factor=0.05,
    fs=250,
    min_duration=0.05,
    min_frequency_width=2,
    threshold=None,
    freqs=None,
    time_init=0,
):
    """
    Detect beta events using thresholded time-frequency regions.

    Parameters
    ----------
    tfr : ndarray
        Complex TFR, shape (frequencies, times),
        or power TFR with the same shape.

    prominence_factor : float
        Factor to multiply by the maximum TFR value to determine the minimum prominence.
    fs : float
        Sampling frequency of the signal (Hz).
    min_duration : float
        Minimum duration of a burst in seconds.
    min_frequency_width : float
        Minimum frequency width of a burst in Hz.
    freqs : ndarray
        Frequencies corresponding to the TFR, shape (frequencies,).
    time_vector : ndarray
        Time vector corresponding to the TFR, shape (times,).
    Returns
    -------
    burst_list : list of burst class
        List of detected bursts, each represented as a burst class
    """
    if time_init is None:
        time_init = 0.0
    if isinstance(time_init, (int, float)):
        time_init = [time_init]
    if len(time_init) != tfr.shape[0]:
        time_init = [time_init[0]] * tfr.shape[0]
    bursts = {}
    for i in range(tfr.shape[0]):
        bursts[i] = {}
        for j in range(tfr.shape[1]):
            bursts[i][j] = BurstGroup(bursts=[], freq_range=(freqs[0], freqs[-1]), fs=fs)
            bursts[i][j].epoch_idx = i
            bursts[i][j].channel_idx = j
            bursts[i][j].tfr = tfr[i, j]
            tfr_1d = tfr[i, j]
            # threshold = np.median(np.abs(tfr_1d), axis=-1, keepdims=True) * threshold 
            minimum_prominence = prominence_factor * np.max(tfr_1d)
            mask_h = h_maxima(tfr_1d, h=minimum_prominence)
            peakf, peakt = np.where(mask_h.squeeze())

            power = tfr_1d[peakf, peakt]

            freqs = np.asarray(freqs).squeeze() if freqs is not None else np.arange(tfr_1d.shape[0])
            for f, t, p in zip(peakf, peakt, power):
                if threshold is not None and p < threshold:
                    continue
                lowerf, upperf, widthf = calculate_fwhm(tfr_1d[:, t], f, freqs)
                lowert, uppert, widtht = calculate_fwhm(tfr_1d[f, :], t, np.arange(tfr_1d.shape[1]))
                lowert = lowert / fs
                uppert = uppert / fs
                widtht = widtht / fs
                if (
                    widthf <= min_frequency_width
                    or widtht <= min_duration
                    or widthf <= min_frequency_width
                    or widtht <= min_duration
                ):
                    continue
                burst = Burst(
                    low_freq=lowerf,
                    high_freq=upperf,
                    start_time=lowert + time_init[i],
                    end_time=uppert + time_init[i],
                    peak_freq=freqs[f],
                    peak_time=t / fs + time_init[i],
                    peak_amplitude=p,
                )
                burst.threshold = threshold if threshold is not None else p / 2
                bursts[i][j].append_burst(burst)
    return bursts


def detect_bursts_timeseries(signal, fs, high_thresh, low_thresh, min_duration, time_init=0):
    # Find the start and end indices of bursts based on the high and low thresholds
    # signal shape: (n_epochs, n_channels, n_samples)
    if time_init is None:
        time_init = 0.0
    if isinstance(time_init, (int, float)):
        time_init = [time_init]
    if len(time_init) != signal.shape[0]:
        time_init = [time_init[0]] * signal.shape[0]
    starts = (signal[..., 1:] >= high_thresh) & (signal[..., :-1] < high_thresh)
    ends = (signal[..., 1:] < low_thresh) & (signal[..., :-1] >= low_thresh)

    # Add transitions at the first and last samples
    starts = np.concatenate([(signal[..., :1] >= high_thresh), starts], axis=-1)

    ends = np.concatenate([ends, (signal[..., -1:] >= low_thresh)], axis=-1)

    # Extract indices along the last axis
    start_idxs = np.where(starts)
    end_idxs = np.where(ends)
    bursts = {}
    for i in range(signal.shape[0]):
        bursts[i] = {}
        for j in range(signal.shape[1]):
            bursts[i][j] = BurstGroup(bursts=[], signal=signal[i, j, :], fs=fs)
            bursts[i][j].epoch_idx = i
            bursts[i][j].channel_idx = j
            signal_1d = signal[i, j, :]
            starts_1d = start_idxs[-1][(start_idxs[0] == i) & (start_idxs[1] == j)]
            ends_1d = end_idxs[-1][(end_idxs[0] == i) & (end_idxs[1] == j)]
            low_thresh_1d = low_thresh[i, j]
            
            # Ensure that each start index has a corresponding end index
            end_positions = np.searchsorted(ends_1d, starts_1d, side="right")
            _, idx = np.unique(end_positions, return_index=True)
            keep = np.zeros(len(end_positions), dtype=bool)
            keep[idx] = True

            # Remove duplicate end positions
            valid = keep & (end_positions < len(ends_1d))
            ends_1d = ends_1d[end_positions[valid]]
            starts_1d = starts_1d[valid]

            # backfill start indices with the last index where the signal was below the low threshold
            idxs_under = np.flatnonzero(signal_1d < low_thresh_1d)
            if len(idxs_under):
                previous_under = np.maximum.accumulate(
                    np.where(signal_1d < low_thresh_1d, np.arange(len(signal_1d)), -1)
                )
                starts_1d = np.where(
                    previous_under[starts_1d] >= 0,
                    previous_under[starts_1d] + 1,
                    starts_1d,
                )

            # interpaolate the start and end indices to get a more accurate estimate of the time of the burst
            # Interpolate burst start (crossing low_thresh upwards)
            start_1d_float = (
                starts_1d
                - 1
                + (low_thresh_1d - signal_1d[starts_1d - 1]) / (signal_1d[starts_1d] - signal_1d[starts_1d - 1])
            )

            # Interpolate burst end (crossing low_thresh downwards)
            end_1d_float = (
                ends_1d - 1 + (low_thresh_1d - signal_1d[ends_1d - 1]) / (signal_1d[ends_1d] - signal_1d[ends_1d - 1])
            )
            start_times = start_1d_float / fs
            end_times = end_1d_float / fs
            duration_sec = end_times - start_times

            # compute the duration of each burst in seconds and filter out bursts that are shorter than the minimum duration
            valid = duration_sec >= min_duration
            starts_1d = starts_1d[valid]
            ends_1d = ends_1d[valid]
            start_times = start_times[valid]
            end_times = end_times[valid]
            duration_sec = duration_sec[valid]
            time_vector = np.arange(len(signal_1d)) / fs
            # Fill in the burst list with the detected bursts
            bursts[i][j].bursts = [
                Burst(
                    start_time=start_time + time_init[i],
                    end_time=end_time + time_init[i],
                    peak_time=time_vector[signal_1d == np.max(signal_1d[start_idx:end_idx])].item() + time_init[i],
                    peak_amplitude=np.max(signal_1d[start_idx:end_idx]),
                )
                for start_idx, end_idx, start_time, end_time in zip(starts_1d, ends_1d, start_times, end_times)
            ]
            for burst in bursts[i][j].bursts:
                burst.threshold = [low_thresh_1d, high_thresh[i, j]]
    return bursts


def bosc_burst_det(tfr, freqs, fs, power_threshold=95, n_cycles=3, background_power=None):
    if background_power is None:
        raise ValueError("background_power must be provided for burst detection.")
    chi2_value = chi2.ppf(power_threshold / 100, 2)
    power_threshold = background_power * chi2_value / 2

    significant_power = tfr > power_threshold[None, None, :, None]
    duration_threshold = np.ceil(n_cycles * fs / freqs).astype(int)
    padded = np.pad(significant_power.astype(int), ((0, 0), (0, 0), (0, 0), (1, 1)), mode="constant", constant_values=0)
    bursts = {}
    for i in range(tfr.shape[0]):
        bursts[i] = {}
        for j in range(tfr.shape[1]):
            bursts[i][j] = BurstGroup(bursts=[], freq_range=(freqs[0], freqs[-1]), fs=fs)
            bursts[i][j].tfr = tfr[i, j]
            bursts[i][j].epoch_idx = i
            bursts[i][j].channel_idx = j
            for f, freq in enumerate(freqs):
                minimum_duration = duration_threshold[f]
                x = significant_power[i, j, f, :].astype(int)
                padded = np.pad(x, (1, 1), constant_values=0)
                dx = np.diff(padded)
                pos = np.where(dx == 1)[0]  # starts, 0-based
                neg = np.where(dx == -1)[0]  # ends, exclusive
                for start, end in zip(pos, neg):
                    episode_span = end - start - 1
                    if episode_span >= minimum_duration:
                        peak_amplitude = np.max(tfr[i, j, f, start:end])
                        peak_time = np.argmax(tfr[i, j, f, start:end]) + start
                        burst = Burst(
                            start_time=start / fs,
                            end_time=end / fs,
                            peak_freq=freq,
                            peak_time=peak_time / fs,
                            peak_amplitude=peak_amplitude,
                        )
                        burst.threshold = power_threshold
                        bursts[i][j].append_burst(burst)
    return bursts


def extract_burst_features(bursts):
    """
    Extract features from detected bursts.

    Parameters
    ----------
    bursts : dict
        Dictionary of detected bursts, where keys are epoch indices and values are dictionaries of channel indices and BurstGroup objects.

    Returns
    -------
    features : dict
        Dictionary containing extracted features for each burst.
    """
    features = {}
    for epoch_idx, channels in bursts.items():
        features[epoch_idx] = {}
        for channel_idx, burst_group in channels.items():
            features[epoch_idx][channel_idx] = []
            for burst in burst_group.bursts:
                feature_dict = {
                    "start_time": burst.start_time,
                    "end_time": burst.end_time,
                    "duration": burst.end_time - burst.start_time,
                    "peak_freq": burst.peak_freq,
                    "peak_time": burst.peak_time,
                    "peak_amplitude": burst.peak_amplitude,
                    "threshold": getattr(burst, "threshold", None),
                }
                features[epoch_idx][channel_idx].append(feature_dict)
    return features
