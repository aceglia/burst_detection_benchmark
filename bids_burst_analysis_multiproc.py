from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from time import time

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shutil

from burst_detection.enums import TFRMethod, ThresholdMethod
from burst_detection.threshold import FrequencyDomainThresholding, TimeDomainThresholding

min_duration = 0
time_based_kwargs = {
    "threshold_method": ThresholdMethod.SD,
    "high_thresh": 3,
    "low_thresh": 1,
    "recompute_signal": False,
    "min_duration": min_duration,
}

freq_based_kwargs = {
    "tfr_method": TFRMethod.MORLET,
    "norm_over_windows": True,
    "recompute_tfr": False,
    "n_job": 1,
    "bandpass_filter_order": 3,
    "band_pass_filter": False,
    "min_duration": min_duration,
    "power_threshold": 6,
    "min_frequency_width": 1,
    "bp_filter_order": 3,
    "n_cycles": 7,
    "prominence_factor": 0.02,
    "normalization_method": "median",
}


def compute_burst_statistics(bursts_stats, ssd_values, ssrt, method, cond, part, windows, freq_range=None):
    time_detection = [ssd_values, ssd_values + [ssrt] * len(ssd_values)]
    time_detection = np.array(time_detection).T / 1000
    for t_range, windowed in zip([(0.2, 1.2), windows], [False, True]):
        freq_range_tmp = freq_range if isinstance(method, FrequencyDomainThresholding) else None
        bursts_stats_tmp = method.get_bursts_statistics(time_range=t_range, freq_range=freq_range)
        bursts_stats_tmp["method"] = "time_domain" if isinstance(method, TimeDomainThresholding) else "frequency_domain"
        bursts_stats_tmp["condition"] = cond
        bursts_stats_tmp["part"] = part
        bursts_stats_tmp["freq_range"] = str(freq_range_tmp) if freq_range_tmp is not None else None
        bursts_stats_tmp["windowed"] = windowed
        bursts_stats = pd.concat([bursts_stats, bursts_stats_tmp], ignore_index=True)
    return bursts_stats


def compute_moving_average_statistics(
    method, ssd_values, ssrt, cond, part, windows, freq_range=None, window_size=0.05, step_size=0.001, n_jobs=1
):
    time_detection = [ssd_values, ssd_values + [ssrt] * len(ssd_values)]
    time_detection = np.array(time_detection).T / 1000
    freq_range_tmp = freq_range if isinstance(method, FrequencyDomainThresholding) else None
    moving_avg_stats = method.get_moving_average_statistics(
        time_range=time_detection,
        window_size=window_size,
        step_size=step_size,
        freq_range=freq_range_tmp,
        n_jobs=n_jobs,
    )
    moving_avg_stats["condition"] = cond
    moving_avg_stats["part"] = part
    moving_avg_stats["method"] = "time_domain" if isinstance(method, TimeDomainThresholding) else "frequency_domain"
    moving_avg_stats["freq_range"] = str(freq_range_tmp) if freq_range_tmp is not None else None
    return moving_avg_stats


def process_one_part(part, analysis_root):
    os.makedirs(os.path.join(analysis_root, "time_bursts_detection", part), exist_ok=True)
    os.makedirs(os.path.join(analysis_root, "frequency_bursts_detection", part), exist_ok=True)
    freq_band = (10, 35)
    for dir in [
        os.path.join(analysis_root, "time_bursts_detection", part),
        os.path.join(analysis_root, "frequency_bursts_detection", part),
    ]:
        shutil.rmtree(dir, ignore_errors=True)
        os.makedirs(dir, exist_ok=True)

    data_file = os.path.join(analysis_root, f"part_{part}_raw.npz")
    data_init = np.load(data_file, allow_pickle=True)
    raw_data = data_init["raw"]
    event_df = pd.read_csv(data_init["event_pd_path"].item())
    fs = data_init["fs"].item()
    ssrt = event_df["ssrt"].values[0]
    # Initialize detectors
    epoch_to_process = ["GO_SUCCESSFUL", "STOP_SUCCESSFUL"]
    epoch_mapping = {"GO_SUCCESSFUL": "GS", "STOP_SUCCESSFUL": "SS"}
    methods = [TimeDomainThresholding(), FrequencyDomainThresholding()]
    freq_final = (13, 28)
    average_stats_total = pd.DataFrame()
    bursts_stats = pd.DataFrame()
    for class_ep in epoch_to_process:
        go_onsets = event_df[event_df["epoch_class"] == class_ep]["GO_onset"].values / 1000
        windows = [go_onsets - 0.2, go_onsets + 1.2]
        windows = np.array(windows).T
        for method in methods:
            save_path = os.path.join(
                analysis_root,
                "time_bursts_detection" if isinstance(method, TimeDomainThresholding) else "frequency_bursts_detection",
                part,
            )
            method.window_based_burst_detection(
                time_windows=windows,
                data=raw_data,
                fs=fs,
                burst_frequency_band=freq_band if isinstance(method, FrequencyDomainThresholding) else freq_final,
                **(time_based_kwargs if isinstance(method, TimeDomainThresholding) else freq_based_kwargs),
            )
            cond = epoch_mapping[class_ep]
            method.substract_window_start_bursts([window[0] for window in windows])
            plot_random_burst_detection(
                method,
                n_epochs=5,
                save_path=save_path,
                show=False,
                cond=cond,
            )
            ssd = event_df[event_df["epoch_class"] == class_ep]["ssd"].values
            bursts_stats = compute_burst_statistics(bursts_stats, ssd, ssrt, method, cond, part, windows, freq_final)
            average_stats = compute_moving_average_statistics(
                method, ssd, ssrt, cond, part, windows, freq_final, window_size=0.05, step_size=0.001, n_jobs=1
            )
            average_stats_total = pd.concat([average_stats_total, average_stats], ignore_index=True)
    for df_tmp, name in zip(
        [bursts_stats, average_stats_total],
        ["bursts_stats", "average_stats_total"],
    ):
        df_tmp.to_csv(os.path.join(analysis_root, part, f"{name}.csv"), index=False)


def plot_random_burst_detection(burst_detection_method, n_epochs=2, save_path=None, show=False, cond=None):
    """
    Plot random bursts detected in the data using the specified burst detection method.

    Parameters:
    -----------
    burst_detection_method : BurstDetectionMethod
        An instance of a burst detection method.
    n_epochs : int
        Number of random epochs to plot.
    save_path : str
        Path to save the plots.
    show : bool
        Whether to display the plots.
    """
    # Randomly select epochs to plot
    random_epochs = np.random.choice(len(burst_detection_method.bursts), size=n_epochs, replace=False)
    for epoch_idx in random_epochs:
        all_figs = burst_detection_method.plot_bursts(
            epoch_idx=[epoch_idx],
            show=False,
            show_threshold=False if isinstance(burst_detection_method, FrequencyDomainThresholding) else True,
        )
        for f, (fig, _) in enumerate(all_figs):
            if save_path is not None:
                fig.savefig(os.path.join(save_path, f"{cond}_epoch_{epoch_idx}_channel_{f}.png"))
            if not show:
                plt.close(fig)
    if show:
        plt.show()

def plot_bursts_analysis(stats_df):
    df_long = stats_df.melt(
        id_vars=["part", "condition", "method", "windowed"],
        value_vars=["burst_volume", "burst_count", "bursts_duration", "burst_peak_time", "bursts_freq_span", "burst_amplitude"],
        var_name="metric",
        value_name="value",
    )
    df_long = df_long[df_long['windowed'] == True]
    df_long.loc[(df_long['method'] == 'time_domain') & (df_long['metric'] == 'burst_volume')].fillna(0, inplace=True)
    g = sns.catplot(
        data=df_long,
        x="method",
        y="value",
        hue="condition",
        col="metric",
        kind="box",
        col_wrap=4,
        sharey=False,
        height=4,
        aspect=1,
        showfliers=True,
    )

    g.set_axis_labels("method", "Value")
    g.set_titles("{col_name}")
    plt.show(block=True)

def plot_moving_average_statistics(moving_avg_stats, save_path=None, show=False):
    """
    Plot moving average statistics of bursts.

    Parameters:
    -----------
    moving_avg_stats : pd.DataFrame
        DataFrame containing moving average statistics.
    save_path : str
        Path to save the plots.
    show : bool
        Whether to display the plots.
    """
    path_map = {"time_domain": "time_bursts_detection", "frequency_domain": "frequency_bursts_detection"}
    for method in moving_avg_stats["method"].unique():
        method_data = moving_avg_stats[moving_avg_stats["method"] == method]
        height = 3 if method == "time_domain" else 2
        range = 6 if method == "time_domain" else 8
        for part in method_data["part"].unique():
            part_data = method_data[method_data["part"] == part]
            # for channel in part_data["channel_idx"].unique():
            channel_data = part_data
            ssd_mean = channel_data["ssd_mean"].values[0] if "ssd_mean" in channel_data.columns else 0
            metrics = ["burst_count", "burst_volume", "bursts_duration", "burst_amplitude"]
            if method == "time_domain":
                metrics.remove("burst_volume")
            long_data = channel_data.melt(
                id_vars=["average_time", "condition"],
                value_vars=metrics,
                var_name="metric",
                value_name="value",
            )
            sns.relplot(
                data=long_data,
                x="average_time",
                y="value",
                hue="condition",
                col="metric",
                kind="line",
                col_wrap=1,
                errorbar=None,
                height=height,
                aspect=range,
                facet_kws={"sharey": False, "sharex": True},
            )
            plt.legend(title="Condition")
            # add vertical line at ssd_mean for each subplot
            for ax in plt.gcf().axes:
                ax.axvline(x=ssd_mean, color="red", linestyle="--", label="SSD Mean")
                ax.legend()
            if save_path is not None:
                plt.savefig(os.path.join(save_path, path_map[method], part, f"moving_avg.png"))
            if not show:
                plt.close()
    if show:
        plt.show()

def get_all_stats(analysis_root, parts):
    all_bursts_stats = pd.DataFrame()
    all_moving_avg_stats = pd.DataFrame()
    for part in parts:
        bursts_stats_path = os.path.join(analysis_root, part, "bursts_stats.csv")
        moving_avg_stats_path = os.path.join(analysis_root, part, "average_stats_total.csv")
        if os.path.exists(bursts_stats_path):
            bursts_stats_part = pd.read_csv(bursts_stats_path)
            all_bursts_stats = pd.concat([all_bursts_stats, bursts_stats_part], ignore_index=True)
        if os.path.exists(moving_avg_stats_path):
            moving_avg_stats_part = pd.read_csv(moving_avg_stats_path)
            all_moving_avg_stats = pd.concat([all_moving_avg_stats, moving_avg_stats_part], ignore_index=True)
    return all_bursts_stats, all_moving_avg_stats

min_duration = 0
codes = {"ssd": -2, "st": 30, "go": 10, "all_go": [10, 20], "ssrt": -1}

if __name__ == "__main__":
    analysis_root = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bids_test\analysis"
    parts = ["01", "02", "03", "04", "05", "06", "07"]
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn")) as executor:
        results = list(executor.map(process_one_part, parts, [analysis_root] * len(parts)))
    all_bursts_stats, all_moving_avg_stats = get_all_stats(analysis_root, parts)
    plot_moving_average_statistics(all_moving_avg_stats, save_path=analysis_root, show=True)
    plot_bursts_analysis(all_bursts_stats)
