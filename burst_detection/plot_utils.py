from itertools import count

import numpy as np
import matplotlib.pyplot as plt
from typing import List
from .burst import Burst


def plot_bursts_1d(
    signal,
    bursts,
    fs,
    time,
    frequency_vector,
    tfr=None,
    envelope=None,
    data_range=None,
    show=True,
    colorbar=True,
    tfr_plot=True,
    epoch_idx=None,
    channel_idx=None,
    t_range=None,
    t_display_range=None,
    show_threshold=True,
):
    n_rows = 2 if tfr_plot else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 6), sharex=True)
    axes = axes if n_rows > 1 else [axes]
    time_ranged = time[data_range[0] : data_range[1]] if data_range is not None else time
    burst_time_coef = 0

    signal = signal[data_range[0] : data_range[1]] if data_range is not None else signal

    envelope = envelope[data_range[0] : data_range[1]] if envelope is not None and data_range is not None else envelope
    tfr = tfr[..., data_range[0] : data_range[1]] if tfr is not None and data_range is not None else tfr
    axes[0].plot(time_ranged, signal, label="Signal", color="blue")
    if envelope is not None:
        axes[0].plot(time_ranged, envelope, label="Amplitude Envelope", color="orange")
    [
        axes[0].axvspan(burst.start_time, burst.end_time, color="red", alpha=0.3)
        for burst in bursts
        if data_range is None or burst.start_time * fs >= data_range[0] and burst.end_time * fs <= data_range[1]
    ]
    colors = ["green", "red"]
    burst_for_thres = bursts[0] if bursts else None
    if show_threshold and burst_for_thres is not None and burst_for_thres.threshold is not None:
        if not isinstance(burst_for_thres.threshold, (list, np.ndarray)):
            burst_for_thres.threshold = [burst_for_thres.threshold]
        [axes[0].axhline(burst_for_thres.threshold[i], color=colors[i], linestyle="--", label="Threshold") for i in range(len(burst_for_thres.threshold))]
    axes[0].set_xlim(time_ranged[0], time_ranged[-1])
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Signal")
    axes[0].legend()

    if tfr_plot and tfr is not None:
        tfr = tfr.squeeze()
        frequencies = frequency_vector
        axes[1].pcolormesh(time_ranged, frequencies, tfr, shading="auto", cmap="jet")
        for burst in bursts:
            if burst.peak_time is None or burst.peak_freq is None:
                continue
            if data_range is not None:
                if (burst.peak_time) * fs < data_range[0] or (burst.peak_time) * fs > data_range[1]:
                    continue
            axes[1].scatter(burst.peak_time + burst_time_coef, burst.peak_freq, color="k", s=50, label="Detected Burst")
            axes[1].plot(
                [burst.start_time + burst_time_coef, burst.end_time + burst_time_coef],
                [burst.peak_freq, burst.peak_freq],
                color="k",
                linewidth=2,
            )
            axes[1].vlines(
                [burst.peak_time + burst_time_coef, burst.peak_time + burst_time_coef],
                burst.low_freq,
                burst.high_freq,
                color="k",
                linewidth=2,
            )
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("Frequency (Hz)")
        axes[1].set_title("TFR")
        if colorbar:
            cbar = plt.colorbar(
                axes[1].imshow(
                    tfr,
                    extent=[time_ranged[0], time_ranged[-1], frequency_vector[0], frequency_vector[-1]],
                    aspect="auto",
                    cmap="jet",
                ),
                ax=axes[1],
            )
            cbar.set_label("Power")

    fig.suptitle(
        f"Detected Bursts for epoch {epoch_idx}, channel {channel_idx} in the frequency band: {frequency_vector[0]}-{frequency_vector[-1]} Hz"
    )
    from matplotlib.ticker import FuncFormatter

    if t_display_range is not None:
        display_start, display_end = t_display_range

        # Map the actual data range onto the desired display range
        data_start, data_end = time_ranged[0], time_ranged[-1]

        offset = display_start - data_start

        for ax in axes:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x + offset:.2f}"))
    if show:
        plt.show()
    return fig, axes


def plot_bursts(
    signal,
    bursts: List[Burst],
    fs,
    time,
    frequency_vector,
    tfr=None,
    envelope=None,
    data_range=None,
    epoch_idx=None,
    channel_idx=None,
    show=True,
    colorbar=True,
    t_range=None,
    t_display_range=None,
    tfr_plot=True,
    average_frequency=False,
    show_threshold=True,
):
    if average_frequency:
        frequency_vector = np.arange(tfr.shape[0])
        tfr = np.mean(tfr, axis=2, keepdims=True) if tfr is not None else None
        tfr = np.transpose(tfr, (2, 1, 0, 3))
        signal = np.mean(signal, axis=0, keepdims=True) if signal is not None else None
        # total_bursts = [[] for _ in range(len(bursts[0]))]  
        # total_bursts = [bursts[i][j] for j in range(len(bursts[0]))]
        # [[total_bursts[j].bursts.extend(bursts[i][j].bursts) for i in range(1, len(bursts))] for j in range(len(bursts[i]))]
        # bursts = {0: total_bursts}
        bursts = None
    if epoch_idx is None:
        epoch_idx = list(range(len(signal)))
    if channel_idx is None:
        channel_idx = list(range(len(signal[0])))
    if isinstance(epoch_idx, int):
        epoch_idx = [epoch_idx]
    if isinstance(channel_idx, int):
        channel_idx = [channel_idx]
    all_figs = []
    for i in range(len(signal)):
        if i not in epoch_idx:
            continue
        for j in range(len(signal[i])):
            if j not in channel_idx:
                continue
            fig, ax = plot_bursts_1d(
                signal=signal[i, j],
                bursts=bursts[i][j].bursts if bursts is not None else [],
                fs=fs,
                time=time,
                frequency_vector=frequency_vector,
                tfr=tfr[i, j] if tfr is not None else None,
                envelope=envelope[i, j] if envelope is not None else None,
                data_range=data_range,
                show=False,
                colorbar=colorbar,
                tfr_plot=tfr_plot,
                epoch_idx=i,
                channel_idx=j,
                t_range=t_range,
                t_display_range=t_display_range,
                show_threshold=show_threshold
            )
            all_figs.append([fig, ax])
    if show:
        plt.show()
    return all_figs


def plot_average_analysis(to_compute, ssrt, freqs, T_MIN, T_MAX, channels, output_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(16, 5), num="Average Analysis")
    # axes = axes.flatten()

    # Reserve space on the right for the colorbar
    fig.subplots_adjust(right=0.88, wspace=0.35, hspace=0.4)

    # cbar_ax = fig.add_axes([0.91, 0.15, 0.015, 0.7])
    count = 0
    im = None
    for i, channel in enumerate(channels):
        im = None
        vmin = min(np.min(to_compute[key][i]) for key in to_compute)
        vmax = max(np.max(to_compute[key][i]) for key in to_compute)
        for j, (key, to_compute_tmp) in enumerate(to_compute.items()):
            ax = axes[i, j]

            ax.set_title(f"{key} - Channel {channel}")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")

            im = ax.pcolormesh(
                np.linspace(T_MIN, T_MAX, to_compute_tmp[i].shape[-1]),
                freqs,
                to_compute_tmp[i, :, :],
                cmap="jet",
                vmin=vmin,
                vmax=vmax,
            )

            ax.axvline(ssrt, color="black", linestyle="--", linewidth=2)

        # One colorbar per channel, shared across its conditions
        cbar_ax = fig.add_axes(
            [
                0.92,  # x position
                0.55 if i == 0 else 0.12,  # y position
                0.015,  # width
                0.32,  # height
            ]
        )

        fig.colorbar(im, cax=cbar_ax, label="Power (log)")
    if output_path is not None:
        # plt.tight_layout()
        plt.savefig(output_path)


def plot_grand_average_enveloppe(to_compute, ssrt, T_MIN, T_MAX, output_path=None):
    fig_env, axes_env = plt.subplots(1, 1, figsize=(15, 5), num=f"Grand Average Envelope")
    axes_env.set_xlabel("Time (s)")
    axes_env.set_ylabel("Enveloppe")
    for key, to_compute_tmp in to_compute.items():
        axes_env.plot(np.linspace(T_MIN, T_MAX, to_compute_tmp.shape[-1]), to_compute_tmp, label=key)
        axes_env.legend()
    axes_env.vlines(
        ssrt,
        ymin=axes_env.get_ylim()[0],
        ymax=axes_env.get_ylim()[1],
        color="black",
        linestyle="--",
        linewidth=2,
    )
    if output_path is not None:
        plt.tight_layout()
        plt.savefig(output_path)
