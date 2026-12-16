import os
from time import time

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shutil

from burst_detection.enums import TFRMethod, ThresholdMethod
from burst_detection.threshold import FrequencyDomainThresholding, TimeDomainThresholding
from burst_detection.process_utils import _get_epoch_windows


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


min_duration = 0
median = {
    "min_duration": min_duration,
    "power_threshold": 6,
    "min_frequency_width": 1,
    "bp_filter_order": 3,
    "n_cycles": 7,
    "prominence_factor": 0.02,
    "normalization_method": "median",
}
codes = {"ssd": -2, "st": 30, "go": 10, "all_go": [10, 20], "ssrt": -1}

if __name__ == "__main__":
    analysis_root = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bids_test\analysis"
    parts = ["01", "02", "03", "04", "05", "06", "07"]
    epochs_class = ["GO_SUCCESSFUL", "STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL", "GO_UNSUCCESSFUL"]
    epoch_mapping = {"GO_SUCCESSFUL": "SG", "STOP_SUCCESSFUL": "SS", "STOP_UNSUCCESSFUL": "US", "GO_UNSUCCESSFUL": "UG"}
    freq_band = (10, 35)  # Beta frequency band
    freq_final = (13, 28)
    T_MIN, T_MAX = -0.25, 1.5
    PAD_TIME = 1
    PAD_FREQ = 5
    bursts_stats = None
    bursts_stats_st_ssrt = None
    moving_avg_stats_total = None
    for part in parts:
        os.makedirs(os.path.join(analysis_root, "time_bursts_detection", part), exist_ok=True)
        os.makedirs(os.path.join(analysis_root, "frequency_bursts_detection", part), exist_ok=True)
        for dir in [
            os.path.join(analysis_root, "time_bursts_detection", part),
            os.path.join(analysis_root, "frequency_bursts_detection", part),
        ]:
            shutil.rmtree(dir, ignore_errors=True)
            os.makedirs(dir, exist_ok=True)

        data_file = os.path.join(analysis_root, f"part_{part}_raw.npz")
        data_init = np.load(data_file, allow_pickle=True)
        raw_data = data_init["raw"]
        annotation_df = pd.read_csv(data_init["annotations_path"].item())
        event_df = pd.read_csv(data_init["event_pd_path"].item())
        fs = data_init["fs"].item()
        ssrt = event_df["ssrt"].values[0]
        process_dict = {
            "STOP_SUCCESSFUL": "st",
            "STOP_UNSUCCESSFUL": "st",
            "GO_SUCCESSFUL": "ssd",
            "GO_UNSUCCESSFUL": "ssd",
        }
        epoch_class = event_df["epoch_class"].unique()
        epoch_to_process = ["GO_SUCCESSFUL", "STOP_SUCCESSFUL"]
        frequency_based_detector = FrequencyDomainThresholding()
        time_based_detector = TimeDomainThresholding()
        for class_ep in epoch_to_process:
            if class_ep == "DISCARD":
                continue
            windows = [
                event_df[event_df["epoch_class"] == class_ep]["GO_onset"].values / 1000 - 0.2,
                event_df[event_df["epoch_class"] == class_ep]["GO_onset"].values / 1000 + 1.2,
            ]
            windows = np.array(windows).T
            total_bursts = {}
            count = 0
            time_based_detector.window_based_burst_detection(
                time_windows=windows,
                data=raw_data,
                fs=fs,
                burst_frequency_band=freq_band,
                threshold_method=ThresholdMethod.SD,
                high_thresh=3,
                low_thresh=1,
                min_duration=min_duration,
                recompute_signal=False,
            )
            time_based_detector.substract_window_start_bursts([window[0] for window in windows])
            plot_random_burst_detection(
                time_based_detector,
                n_epochs=5,
                save_path=os.path.join(analysis_root, "time_bursts_detection", part),
                show=False,
                cond=epoch_mapping[class_ep],
            )
            moving_avg_stats = time_based_detector.get_moving_average_statistics(
                window_size=0.05, step_size=0.001, n_jobs=8, time_range=[0.2, 1.2]
            )
            moving_avg_stats["condition"] = epoch_mapping[class_ep]
            moving_avg_stats["part"] = part
            moving_avg_stats["method"] = "time_domain"
            moving_avg_stats_total = pd.concat([moving_avg_stats_total, moving_avg_stats], ignore_index=True)
            ssd_mean = event_df[event_df["epoch_class"] == class_ep]["ssd"].mean() / 1000
            # time_based_detector.plot_bursts(epoch_idx=[5], channel_idx=[0, 1], show=True, t_display_range=(data_init["T_MIN"], data_init["T_MAX"]))
            ssd_values = event_df[event_df["epoch_class"] == class_ep]["ssd"].values
            time_detection = [ssd_values, ssd_values + [ssrt] * len(ssd_values)]
            time_detection = np.array(time_detection).T / 1000
            bursts_stats_tmp_windowed = time_based_detector.get_bursts_statistics(time_range=time_detection)
            bursts_stats_tmp_windowed["method"] = "time_domain"
            bursts_stats_tmp_windowed["condition"] = epoch_mapping[class_ep]
            bursts_stats_tmp_windowed["part"] = part
            bursts_stats_tmp = time_based_detector.get_bursts_statistics(time_range=(0.2, 1.2))
            bursts_stats_tmp["method"] = "time_domain"
            bursts_stats_tmp["condition"] = epoch_mapping[class_ep]
            bursts_stats_tmp["part"] = part
            bursts_stats = pd.concat([bursts_stats, bursts_stats_tmp], ignore_index=True)
            bursts_stats_st_ssrt = pd.concat([bursts_stats_st_ssrt, bursts_stats_tmp_windowed], ignore_index=True)
            frequency_based_detector.window_based_burst_detection(
                time_windows=windows,
                data=raw_data,
                fs=fs,
                burst_frequency_band=freq_band,
                frequency_band=freq_band,
                tfr_method=TFRMethod.MORLET,
                norm_over_windows=True,
                recompute_tfr=False,
                n_job=5,
                bandpass_filter_order=3,
                band_pass_filter=False,
                **median,
            )
            frequency_based_detector.substract_window_start_bursts([window[0] for window in windows])
            plot_random_burst_detection(
                frequency_based_detector,
                n_epochs=5,
                save_path=os.path.join(analysis_root, "frequency_bursts_detection", part),
                show=False,
                cond=epoch_mapping[class_ep],
            )
            time_detection = [ssd_values, ssd_values + [ssrt] * len(ssd_values)]
            time_detection = np.array(time_detection).T / 1000
            bursts_stats_tmp_windowed = frequency_based_detector.get_bursts_statistics(
                time_range=time_detection, freq_range=freq_final
            )
            moving_avg_stats = frequency_based_detector.get_moving_average_statistics(
                time_range=time_detection, window_size=0.5, step_size=0.001, freq_range=freq_final, n_jobs=8
            )
            moving_avg_stats["condition"] = epoch_mapping[class_ep]
            moving_avg_stats["part"] = part
            moving_avg_stats["method"] = "frequency_domain"
            moving_avg_stats_total = pd.concat([moving_avg_stats_total, moving_avg_stats], ignore_index=True)
            moving_avg_stats_total["ssd_mean"] = ssd_mean
            bursts_stats_tmp_windowed["method"] = "frequency_domain"
            bursts_stats_tmp_windowed["condition"] = epoch_mapping[class_ep]
            bursts_stats_tmp_windowed["part"] = part
            bursts_stats_st_ssrt = pd.concat([bursts_stats_st_ssrt, bursts_stats_tmp_windowed], ignore_index=True)
            bursts_stats_tmp = frequency_based_detector.get_bursts_statistics(time_range=(0.2, 1.2), freq_range=freq_final)
            bursts_stats_tmp["method"] = "frequency_domain"
            bursts_stats_tmp["condition"] = epoch_mapping[class_ep]
            bursts_stats_tmp["part"] = part
            bursts_stats = pd.concat([bursts_stats, bursts_stats_tmp], ignore_index=True)

            # frequency_based_detector.plot_bursts(average_frequency=True, channel_idx=[1], show=True, t_display_range=(data_init["T_MIN"], data_init["T_MAX"]))
    plot_moving_average_statistics(moving_avg_stats_total, save_path=analysis_root, show=True)
    sns.set_theme(style="whitegrid", context="talk")
    # replace None with 0
    bursts_stats.fillna(np.nan, inplace=True)
    bursts_stats_st_ssrt.fillna(np.nan, inplace=True)
    metrics = ["burst_rate", "burst_volume", "bursts_duration", "bursts_freq_span", "burst_amplitude", "burst_count"]
    diff_to_compute = ["SS-SG", "SS-US", "SS-UG"]
    for diff in diff_to_compute:
        cond1, cond2 = diff.split("-")
        for method in bursts_stats["method"].unique():
            method_data = bursts_stats[bursts_stats["method"] == method]

            diff_data = []
            for part in method_data["part"].unique():
                for chan in method_data["channel_idx"].unique():
                    part_data = method_data[(method_data["part"] == part) & (method_data["channel_idx"] == chan)]
                    cond1_data = part_data[part_data["condition"] == cond1]
                    cond2_data = part_data[part_data["condition"] == cond2]
                    if not cond1_data.empty and not cond2_data.empty:
                        metrics = [
                            "burst_rate",
                            "burst_volume",
                            "bursts_duration",
                            "bursts_freq_span",
                            "burst_amplitude",
                            "burst_count",
                        ]
                        results_diff = [
                            np.nanmean(cond1_data[metric].values) - np.nanmean(cond2_data[metric].values)
                            for metric in metrics
                        ]
                        diff_row = {
                            "burst_rate": results_diff[0],
                            "burst_volume": results_diff[1],
                            "bursts_duration": results_diff[2],
                            "bursts_freq_span": results_diff[3],
                            "burst_amplitude": results_diff[4],
                            "burst_count": results_diff[5],
                            "channel_idx": chan,
                            "epoch_idx": -1,
                            "condition": diff,
                            "method": method,
                            "part": part,
                        }
                        diff_data.append(diff_row)
            diff_df = pd.DataFrame(diff_data)
            bursts_stats = pd.concat([bursts_stats, diff_df], ignore_index=True)
    df_long = bursts_stats.melt(
        id_vars=["condition", "epoch_idx", "channel_idx", "method", "part"],
        value_vars=[
            "burst_rate",
            "burst_volume",
            "bursts_duration",
            "bursts_freq_span",
            "burst_amplitude",
            "burst_onsets",
        ],
        var_name="metric",
        value_name="value",
    )
    df_long.fillna(np.nan, inplace=True)

    conditions = [["SS-SG", "SS-US", "SS-UG"], ["SS", "SG", "US", "UG"]]
    metrics = [
        ["burst_rate", "bursts_duration", "burst_amplitude"],
        ["burst_rate", "burst_volume", "bursts_duration", "bursts_freq_span", "burst_amplitude"],
    ]

    parts.append("all")
    for p, part in enumerate(parts):
        if part == "all":
            part_data = df_long
            conditions = [["SS-SG", "SS-US", "SS-UG"], ["SS", "SG", "US", "UG"]]

        else:
            part_data = df_long[df_long["part"] == part]
            conditions = [["SS", "SG", "US", "UG"]]

        for c, cond in enumerate(conditions):
            pd_tmp = part_data[part_data["condition"].isin(cond)]
            # create a new column 'metric' in the dataframe that contains the metric name for each row
            for m, method in enumerate(pd_tmp["method"].unique()):
                method_data = pd_tmp[pd_tmp["method"] == method]
                method_data = method_data[method_data["metric"].isin(metrics[m])]
                g = sns.catplot(
                    data=method_data,
                    x="condition",
                    y="value",
                    col="metric",
                    hue="channel_idx",
                    kind="box",
                    col_wrap=4,
                    sharey=False,
                    height=4,
                    aspect=1,
                    showfliers=True,
                )

                g.set_axis_labels("Condition", "Value")
                g.set_titles("{col_name}")
                g.fig.suptitle(f"{part} ({method})")
                if c == 1:
                    onsets_pd = pd_tmp[pd_tmp["method"] == method][pd_tmp["metric"] == "burst_onsets"]
                    d = sns.displot(
                        data=onsets_pd,
                        x="value",
                        hue="condition",
                        col="part",
                        col_wrap=4,
                        kind="kde",
                        common_norm=False,
                        fill=True,
                        aspect=1,
                    )

                    d.set_axis_labels("Burst onset (s)", "Density")
                    d.set_titles("Participant {col_name}")
                    d.fig.suptitle(f"{part} Burst onset distribution ({method})")
    plt.show(block=True)
