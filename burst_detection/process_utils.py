import mne
import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch
from .superlet import superlets
from .enums import TFRMethod
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import signal
from fooof import FOOOF


def compute_tfr(
    data: np.ndarray,
    method: TFRMethod = TFRMethod.MORLET,
    fs: float = 1000,
    frequency_vector: np.ndarray = None,
    fmin: float = 1,
    fmax: float = 40,
    wavelet_cycles: int = 7,
    superlet_order=(1, 5),
    n_job=2,
):
    """
    Compute the Time-Frequency Representation (TFR) of the input data.

    Parameters:
    -----------
    - data: np.ndarray
        2D array of shape (n_channels, n_times)
    - method: TFRMethod
        method for TFR computation ('morlet' or 'multitaper')
    - fs: float
        sampling frequency of the data
    - fmin: float
        minimum frequency of interest
    - fmax: float
        maximum frequency of interest
    - n_cycles: int
        number of cycles for Morlet wavelet
    - normalization_method: str
        method to normalize TFR. Can be None (no normalization), 'median' (normalize by median), or 'papto' (normalize by the aperiodic component). Default is None.

    Returns:
    --------
    - tfr: np.ndarray
        Power of the Time-Frequency Representation (TFR) as a 3D array of shape (n_channels, n_frequencies, n_times)
    """
    if np.ndim(data) == 1:
        data = data[np.newaxis, :]
    if np.ndim(data) == 2:
        data = data[np.newaxis, :, :]
    if np.ndim(data) != 3:
        raise ValueError("Input data must be 1D, 2D, or 3D array.")
    frequencies = np.linspace(fmin, fmax + 1, int((fmax - fmin)) + 1) if frequency_vector is None else frequency_vector

    do_loop = True if method == TFRMethod.SUPERLET else False
    if do_loop:
        tfr_raw = np.zeros((data.shape[0], data.shape[1], len(frequencies), data.shape[2]))
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                tfr_raw[i, j, :, :] = _compute_tfr(
                    data[i, j, :], fs, frequencies, method, wavelet_cycles, superlet_order, n_job=n_job
                )
    else:
        tfr_raw = _compute_tfr(data, fs, frequencies, method, wavelet_cycles, superlet_order, n_job=n_job)
    return tfr_raw


def norm_tfr(
    tfr_raw, raw_data=None, method=None, norm_time_range=None, fs=None, frequencies=None, **normalization_kwargs
):
    """
    Normalize the Time-Frequency Representation (TFR) using the specified method.

    Parameters:
    -----------
    - tfr_raw: np.ndarray
        Raw TFR data as a 3D array of shape (n_channels, n_frequencies, n_times)
    - raw_data: np.ndarray
        Raw signal data for normalization (required for 'papto' method)
    - method: str
        Normalization method. Can be None (no normalization), 'median' (normalize by median), or 'papto' (normalize by the aperiodic component).

    - norm_time_range: tuple
        Time range for the normalization (default is None).
    - fs: float
        Sampling frequency of the data.
    - frequencies: np.ndarray
        Array of frequencies for the TFR.
    - **normalization_kwargs: dict
        Additional keyword arguments for the normalization.
    """
    do_loop = True if method == "papto" or method == "stppto" else False
    if do_loop:
        tfr = np.zeros_like(tfr_raw)
        for i in range(tfr_raw.shape[0]):
            for j in range(tfr_raw.shape[1]):
                tfr[i, j, :, :] = _norm_tfr(
                    tfr_raw[i, j, :],
                    raw_data=raw_data[i, j, :] if raw_data is not None else None,
                    method=method,
                    norm_time_range=norm_time_range,
                    fs=fs,
                    frequencies=frequencies,
                    **normalization_kwargs,
                )
    else:
        tfr = _norm_tfr(
            tfr_raw,
            raw_data=raw_data,
            method=method,
            norm_time_range=norm_time_range,
            fs=fs,
            frequencies=frequencies,
            **normalization_kwargs,
        )
    return tfr


def _norm_tfr(
    tfr_raw, raw_data=None, method=None, norm_time_range=None, fs=None, frequencies=None, **normalization_kwargs
):

    if norm_time_range is not None:
        norm_sample_range = (int(norm_time_range[0] * fs), int(norm_time_range[1] * fs))
    else:
        norm_sample_range = (0, tfr_raw.shape[-1])  # Use the entire signal if no range is specified
    time_vector = np.arange(norm_sample_range[0], norm_sample_range[1]) / fs
    if method == "median":
        median = np.median(np.abs(tfr_raw[..., norm_sample_range[0] : norm_sample_range[1]]), axis=-1, keepdims=True)
        tfr = tfr_raw / median

    elif method == "papto":
        exponent, offset = aperiodic_fit(
            raw_data[..., norm_sample_range[0] : norm_sample_range[1]], fs=fs, **normalization_kwargs, show_fit=False
        )
        nc = (frequencies ** (exponent)) / (10**offset)
        tfr = tfr_raw * nc[..., np.newaxis]
    elif method == "stppto":
        foof = FOOOF(
            peak_width_limits=normalization_kwargs.get("peak_width_limits", (1, 20)),
            max_n_peaks=normalization_kwargs.get("max_n_peaks", 6),
            min_peak_height=normalization_kwargs.get("min_peak_height", 0),
            peak_threshold=normalization_kwargs.get("peak_threshold", 2.0),
            aperiodic_mode=normalization_kwargs.get("mode", "knee"),
            verbose=False,
        )
        tfr = get_rp_from_ap_fit(frequencies, foof, tfr_raw, sample_range=norm_sample_range).T
    elif method is None:
        tfr = tfr_raw
    elif method is not None:
        raise ValueError("Unsupported normalization method. Use None, 'median', or 'papto'.")
    return tfr, time_vector


def _compute_tfr(data, fs, frequencies, method, wavelet_cycles, superlet_order, n_job=2):
    if method == TFRMethod.MORLET:
        tfr = mne.time_frequency.tfr_array_morlet(
            data, sfreq=fs, freqs=frequencies, n_cycles=wavelet_cycles, output="complex"  # , n_jobs=n_job
        )
        tfr_raw = np.abs(tfr) ** 2  # Power of the TFR
    elif method == TFRMethod.SUPERLET:
        tfr_raw = superlets(data, fs, frequencies, wavelet_cycles, ord=superlet_order)
        tfr_raw = np.abs(tfr_raw)
    else:
        raise ValueError("Unsupported method. Use 'morlet' or 'superlet'.")
    return tfr_raw


def get_rp_from_ap_fit(frequencies, foof, tfr, sample_range=None):
    """
    Compute the expected aperiodic power (EAP) from the aperiodic fit parameters.

    Parameters:
    - frequencies: 1D array of frequency values
    - foof: FOOOF object
    - tfr: 2D array of time-frequency representation

    Returns:
    - eap: 1D array of expected aperiodic power values
    """
    tfr_norm = tfr[..., sample_range[0] : sample_range[1]] if sample_range is not None else tfr

    def get_rp(frequencies, exponent, offset, tfr_tmp):
        return (frequencies**exponent) / (10**offset) * tfr_tmp

    def get_params(foof, tfr_tmp):
        foof.fit(frequencies, tfr_tmp)
        params = foof.get_params("aperiodic")
        return params[0], params[-1]  # exponent, offset

    def run_fit(frequencies, foof, tfr_tmp, tfr_norm=tfr_norm):

        try:
            return get_rp(frequencies, *get_params(foof, tfr_norm), tfr_tmp)
        except Exception as e:
            if foof.aperiodic_mode == "knee":
                print(f"Error occurred while fitting aperiodic component: {e}.\
                    trying again with a fixed aperiodic mode.")
                foof.aperiodic_mode = "fixed"
                rp = get_rp(frequencies, *get_params(foof, tfr_norm), tfr_tmp)
                foof.aperiodic_mode = "knee"  # Reset to original mode
                return rp

    return np.array([run_fit(frequencies, foof, tfr[:, i], tfr_norm=tfr_norm[:, i]) for i in range(tfr.shape[1])])


def compute_beta_hilbert_percent(
    data,
    fs: float,
) -> np.ndarray:
    """Compute session-normalized 15-30 Hz beta amplitude in percent."""
    subband_envelopes = []

    for low_hz, high_hz in ((15.0, 20.0), (20.0, 25.0), (25.0, 30.0)):
        filtered = mne.filter.filter_data(
            data,
            sfreq=fs,
            l_freq=low_hz,
            h_freq=high_hz,
            phase="zero",
            fir_window="hamming",
            fir_design="firwin",
            verbose=False,
        )
        analytic = signal.hilbert(filtered, axis=-1)
        envelope = np.abs(analytic)
        subband_envelopes.append(envelope)

    beta_envelope = np.mean(np.array(subband_envelopes), axis=0)
    session_means = np.mean(beta_envelope, axis=-1, keepdims=True)
    session_means = np.maximum(session_means, np.finfo(np.float64).eps)
    return 100.0 * beta_envelope / session_means


def amplitude_envelope(data):
    """
    Compute the amplitude envelope of the input data using the Hilbert transform.

    Parameters:
    - data: 3D array of shape (n_epochs, n_channels, n_times)

    Returns:
    - envelope: 3D array of shape (n_epochs, n_channels, n_times), amplitude envelope of the input data
    """
    envelope = np.zeros_like(data, dtype=float)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            envelope[i, j, :] = np.abs(hilbert(data[i, j]))
    return envelope


def bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    Apply a Butterworth bandpass filter to the input data.

    Parameters:
    - data: 3D array of shape (n_epochs, n_channels, n_times)
    - lowcut: float, low cutoff frequency
    - highcut: float, high cutoff frequency
    - fs: float, sampling frequency of the data
    - order: int, order of the Butterworth filter

    Returns:
    - filtered_data: 3D array of shape (n_epochs, n_channels, n_times), bandpass filtered data
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype="band")
    filtered_data = np.copy(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            filtered_data[i, j, :] = filtfilt(b, a, data[i, j, :])
    return filtered_data


def compute_spectrum(signal: np.ndarray, fs: float, frequency_band: tuple):
    """
    Computes the power spectrum of the input signal within the specified frequency band.

    Parameters:
    -----------
    - signal: np.ndarray
        1D numpy array of the raw EEG/MEG time series.
    - fs: float
        Sampling frequency (Hz).

    - frequency_band: tuple
        The frequency band of interest as a tuple (fmin, fmax).

    Returns:
    --------
    - f: np.ndarray
        The frequency values.
    - spectrum: np.ndarray
        The computed power spectrum.
    """
    f, Pxx = welch(signal, fs=fs, nperseg=1024)
    band_mask = (f >= frequency_band[0]) & (f <= frequency_band[1])
    spectrum = Pxx[band_mask]
    return f[band_mask], spectrum


def calculate_fwhm(signal, peak_idx, coordinates):
    """
    Calculate the full width at half maximum (FWHM).

    Parameters
    ----------
    signal : ndarray
        1D signal (frequency or time).
    peak_idx : int
        Index of the local maximum.
    coordinates : ndarray
        Frequency or time coordinates.

    Returns
    -------
    ndarray
        [lower_bound, upper_bound, FWHM]
    """

    peak_power = signal[peak_idx]
    under_threshold = np.flatnonzero(signal < peak_power / 2)

    step = np.min(np.diff(coordinates))

    below = under_threshold[under_threshold < peak_idx]
    above = under_threshold[under_threshold > peak_idx]

    # Threshold crossings on both sides
    if len(below) > 0 and len(above) > 0:

        lower = coordinates[below[-1] + 1]
        upper = coordinates[above[0] - 1]
        width = upper - lower + step

    # No threshold crossing below the peak
    elif len(below) == 0 and len(above) > 0:

        lower = coordinates[0]
        upper = coordinates[above[0] - 1]
        width = 2 * (upper - coordinates[peak_idx]) + step

    # No threshold crossing above the peak
    elif len(below) > 0 and len(above) == 0:

        lower = coordinates[below[-1] + 1]
        upper = coordinates[-1]
        width = 2 * (coordinates[peak_idx] - lower) + step

    # No threshold crossing on either side
    else:

        lower = coordinates[0]
        upper = coordinates[-1]
        width = 2 * (coordinates[-1] - coordinates[0] + step)

    return np.array([lower, upper, width])


def aperiodic_fit(
    signal,
    fs,
    frequency_band=(1, 40),
    peak_width_limits=[0.5, 12],
    max_n_peaks=np.inf,
    min_peak_height=0,
    peak_threshold=2.0,
    mode="fixed",
    plot_fit=True,
    show_fit=True,
):
    """
    Fit the aperiodic component of the power spectrum using the FOOOF model.

    Parameters:
    -----------
    - signal: np.ndarray
        1D numpy array of the raw EEG/MEG time series.
    - fs: float
        Sampling frequency (Hz).
    - fmin: float
        Minimum frequency for fitting (Hz).
    - fmax: float
        Maximum frequency for fitting (Hz).

    Returns:
    --------
    - aperiodic_params: dict
        Dictionary containing the aperiodic parameters (offset, exponent).
    """
    f, Pxx = compute_spectrum(signal, fs, frequency_band=(frequency_band[0], frequency_band[1]))
    fm = FOOOF(
        peak_width_limits=peak_width_limits,
        max_n_peaks=max_n_peaks,
        min_peak_height=min_peak_height,
        peak_threshold=peak_threshold,
        aperiodic_mode=mode,
        verbose=True,
    )
    fm.report(f, Pxx, plt_log=plot_fit)
    if show_fit:
        plt.show()
    exponent = fm.get_params("aperiodic_params", "exponent")
    offset = fm.get_params("aperiodic_params", "offset")
    return exponent, offset


def bosc_bg_fit(tfr, freqs, bg_fit_method="extended"):
    """
    Fit the aperiodic component of the power spectrum using the BOSC method.

    Parameters:
    -----------
    - tfr: np.ndarray
        3D array of shape (n_channels, n_frequencies, n_times) representing the time-frequency representation.
    - freqs: np.ndarray
        1D array of frequency values corresponding to the TFR.

    Returns:
    --------
    - background_power: np.ndarray
        Estimated background power spectrum.
    """
    if bg_fit_method == "classic":
        background_power = bg_fit_linear(tfr, freqs)
    elif bg_fit_method == "extended":
        background_power = bg_fit_extended(tfr, freqs)
    elif bg_fit_method == "fooof":
        background_power = bg_fit_foof(tfr, freqs)
    else:
        raise ValueError("Unsupported background fit method. Use 'linear' or 'extended'.")
    return background_power


def bg_fit_extended(tfr, freqs):
    log_freqs = np.log10(freqs)
    log_freqs = sm.add_constant(log_freqs)
    dataForBG = np.log10(tfr).mean(-1)
    rlm_model = sm.RLM(dataForBG, log_freqs, M=sm.robust.norms.TukeyBiweight())
    rlm_results = rlm_model.fit()
    values = 10 ** rlm_results.predict(log_freqs)
    plt.figure("Linear Fit of Background Power Spectrum")
    plt.plot(freqs, values, label="Linear Fit", color="red")
    plt.plot(freqs, np.mean(tfr, axis=-1), label="Mean Power Spectrum", color="blue")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power")
    plt.legend()
    return values


def bg_fit_linear(tfr, freqs):
    log_freqs = np.log10(freqs)
    log_power = np.mean(np.log10(tfr), axis=-1)
    coefs = np.polyfit(log_freqs, log_power, 1)
    values = 10 ** np.polyval(coefs, log_freqs)
    plt.figure("Linear Fit of Background Power Spectrum")
    plt.plot(freqs, values, label="Linear Fit", color="red")
    plt.plot(freqs, np.mean(tfr, axis=-1), label="Mean Power Spectrum", color="blue")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power")
    plt.legend()
    return values


def bg_fit_foof(tfr, freqs):
    fm = FOOOF(
        aperiodic_mode="knee",
        verbose=True,
    )
    spectrum = np.mean(abs(tfr), axis=-1)
    fm.report(freqs, spectrum, plt_log=True)
    background_log = fm.get_model("aperiodic")
    return 10**background_log


def exclude_rhythmic_peaks(freqs, tfr, peak_range, wavelet_cycles=7):
    """
    Exclude rhythmic peaks independently for each channel.

    Parameters
    ----------
    freqs : ndarray, shape (n_freqs,)
    tfr : ndarray, shape (n_epochs, n_channels, n_freqs, n_times)
    peak_range : tuple or list of tuples
        Frequency ranges in which to search for rhythmic peaks.
    wavelet_cycles : float

    Returns
    -------
    freqs_kept : list of ndarrays
        Retained frequencies for each channel.
    tfr_kept : list of ndarrays
        Filtered TFR for each channel, shape (n_epochs, n_freqs_kept, n_times).
    excluded : ndarray, shape (n_channels, n_freqs)
        Boolean exclusion mask for each channel.
    """

    n_epochs, n_channels, n_freqs, n_times = tfr.shape

    if peak_range is None or len(peak_range) == 0:
        return (
            [freqs.copy() for _ in range(n_channels)],
            [tfr[:, ch, :, :] for ch in range(n_channels)],
            np.zeros((n_channels, n_freqs), dtype=bool),
        )

    if isinstance(peak_range, tuple):
        peak_range = [peak_range]

    # Average across epochs and time, separately for each channel
    mean_bg = np.nanmean(tfr, axis=(0, 3))

    # One frequency mask per channel
    to_keep = np.ones((n_channels, n_freqs), dtype=bool)

    for ch in range(n_channels):
        for low, high in peak_range:

            freq_indices = np.where((freqs >= low) & (freqs <= high))[0]

            if len(freq_indices) == 0:
                continue

            # Find empirical peak for this channel
            peak_idx = freq_indices[np.nanargmax(mean_bg[ch, freq_indices])]

            peak_freq = freqs[peak_idx]

            # Approximate wavelet extension
            low_freq = peak_freq - peak_freq / wavelet_cycles
            up_freq = peak_freq + peak_freq / wavelet_cycles

            to_keep[ch] &= ~((freqs >= low_freq) & (freqs <= up_freq))

    excluded = ~to_keep

    # Variable number of retained frequencies per channel
    freqs_kept = [freqs[to_keep[ch]] for ch in range(n_channels)]

    tfr_kept = [tfr[:, ch, to_keep[ch], :] for ch in range(n_channels)]

    return freqs_kept, tfr_kept, excluded


def check_signal_dims(signal):
    """
    Check the dimensions of the input signal and reshape if necessary.

    Parameters:
    -----------
    - signal: np.ndarray
        Input signal, can be 1D or 2D.

    Returns:
    --------
    - reshaped_signal: np.ndarray
        Reshaped signal as a 2D array (n_channels, n_times).
    """
    if np.ndim(signal) == 1:
        signal = signal[np.newaxis, :]
    if np.ndim(signal) == 2:
        signal = signal[np.newaxis, :, :]
    elif np.ndim(signal) != 3:
        raise ValueError("Input signal must be a 1D, 2D or 3D array (n_epochs, n_channels, n_times).")
    return signal


def get_epoch_power(
    annot_df,
    tfr,
    fs,
    center_on="GO",
    class_filter=None,
    T_MIN=-0.25,
    T_MAX=1.5,
    normalization={"event": "GO", "tmin": -0.5, "tmax": 0.0},
    output="log_normalized_power",
):
    """
    Compute the average power of the signal in a specific time window.
    Parameters:
    -----------
    - raw: mne.io.Raw
        Raw EEG/MEG data.
    - T_MIN: float
        window start = center - Tmin (in seconds).
    - T_MAX: float
        window end = center + tmin(in seconds).
    - normalization: dict
        Dictionary specifying the normalization method. It can contain:
            - "event": str, event type for normalization (default: "GO").
            - "tmin": float, start time for normalization window (default: -0.5).
            - "tmax": float, end time for normalization window (default: 0.0).
    - padding: float
        Padding time (in seconds) to add before and after the epoch window to avoid edge effects (default: 0.5).
    - output: str
        Output type. Can be "log_normalized_power" (default) or "raw_power".

    Returns:
    --------
    - log_normalization_power: np.ndarray
        Log-normalized power in the specified time window.
    """
    annot_df_init = annot_df.copy()
    windows = _get_epoch_windows(annot_df, fs, center_on, class_filter, T_MIN, T_MAX)
    # create epochs matrix from the data using the windows
    if normalization is not None:
        normalization_power = get_epoch_power(
            annot_df_init,
            tfr,
            fs,
            center_on=normalization["event"],
            class_filter=None,
            T_MIN=normalization["tmin"],
            T_MAX=normalization["tmax"],
            normalization=None,
            output="raw_power",
        )
        normalization_power = normalization_power.mean(axis=(0, -1), keepdims=True)
    else:
        normalization_power = np.ones((1, tfr.shape[1], tfr.shape[2], 1))
    epochs = np.array([tfr[0, ..., window[0] : window[1]] for window in windows])
    log_normalization_power = np.log10(epochs / normalization_power) if output == "log_normalized_power" else epochs
    return log_normalization_power


def get_epoch_hilbert(
    annot_df,
    hilbert_beta,
    fs,
    center_on="GO",
    class_filter=None,
    T_MIN=-0.25,
    T_MAX=1.5,
):
    """
    Compute the average Hilbert transform of the signal in a specific time window.
    Parameters:
    -----------
    - raw: mne.io.Raw
        Raw EEG/MEG data.
    - T_MIN: float
        window start = center - Tmin (in seconds).
    - T_MAX: float
        window end = center + tmin(in seconds).
    - padding: float
        Padding time (in seconds) to add before and after the epoch window to avoid edge effects (default: 0.5).

    Returns:
    --------
    - hilbert_epochs: np.ndarray
        Hilbert transform in the specified time window.
    """
    windows = _get_epoch_windows(annot_df, fs, center_on, class_filter, T_MIN, T_MAX)
    # create epochs matrix from the data using the windows
    hilbert_epochs = np.array([hilbert_beta[0, :, window[0] : window[1]] for window in windows])
    return hilbert_epochs


def get_epoch_raw(
    annot_df,
    raw_data,
    fs,
    center_on="GO",
    class_filter=None,
    T_MIN=-0.25,
    T_MAX=1.5,
):
    """
    Compute the average raw signal in a specific time window.
    Parameters:
    -----------
    - raw: mne.io.Raw
        Raw EEG/MEG data.
    - T_MIN: float
        window start = center - Tmin (in seconds).
    - T_MAX: float
        window end = center + tmin(in seconds).
    - padding: float
        Padding time (in seconds) to add before and after the epoch window to avoid edge effects (default: 0.5).

    Returns:
    --------
    - raw_epochs: np.ndarray
        Raw signal in the specified time window.
    """
    windows = _get_epoch_windows(annot_df, fs, center_on, class_filter, T_MIN, T_MAX)
    # create epochs matrix from the data using the windows
    raw_epochs = np.array([raw_data[:, window[0] : window[1]] for window in windows])
    return raw_epochs


def _get_epoch_windows(annot_df, fs, center_on, class_filter, T_MIN, T_MAX, return_samples=True):
    # Get the data and times from the raw object
    if not isinstance(center_on, (list, tuple)):
        center_on = [center_on]
    if class_filter is not None:
        annot_df = annot_df[annot_df["epoch_class"] == class_filter]
    if class_filter is not None and len(annot_df) == 0:
        raise ValueError(f"No annotations found for the specified class_filter: {class_filter}")
    if center_on is None:
        raise ValueError("center_on must be specified.")
    elif np.all([c not in annot_df["code"].unique() for c in center_on]):
        raise ValueError("center_on must be a valid code in the annotations.")
    else:
        annot_df = annot_df[annot_df["code"].isin(list(center_on))]
    if len(annot_df) == 0:
        raise ValueError(f"No annotations found for the specified center_on: {center_on}")
    onsets = annot_df["onset"].values
    # conveert onsets datetime64 to float seconds
    if np.issubdtype(onsets.dtype, np.datetime64):
        onsets = annot_df["onset"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
    else:
        onsets = annot_df["onset"].values.astype(float) / 1000.0
    # convert onsets to sample indices
    if return_samples:
        onsets_samples = (onsets * fs).astype(int)
        time_window_samples = [int(T_MIN * fs), int(T_MAX * fs)]
        windows = np.array([[onset + time_window_samples[0], onset + time_window_samples[1]] for onset in onsets_samples])
        return windows
    else:
        time_window_seconds = [T_MIN, T_MAX]
        windows = np.array([[onset + time_window_seconds[0], onset + time_window_seconds[1]] for onset in onsets])
        return windows
