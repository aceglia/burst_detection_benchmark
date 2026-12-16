import os

from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns


from bids_utils.io_utils import concate_runs
from bids_utils.event_utils import (
    annotate_epochs,
    get_percent_stop_response,
    get_go_accuracy,
    get_event_pd,
)


def plot_st_count_vs_ssd(event_pd, part, analysis_root):
    """
    Plot RT vs SSD for a given participant.

    Parameters:
    event_pd (pd.DataFrame): DataFrame containing event data.
    part (str): Participant identifier.
    analysis_root (str): Root directory for saving the plots.
    """
    # Mean Stop RT for each SSD
    rt_by_ssd = event_pd.groupby("ssd")["epoch_class"].value_counts().unstack().fillna(0).reset_index().sort_values("ssd")
    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(
        rt_by_ssd['ssd'],
        rt_by_ssd['STOP_UNSUCCESSFUL'],
        label='Unsuccessful Stop Count',
        color='red',
        marker='o'
    )
    plt.plot(
        rt_by_ssd['ssd'],
        rt_by_ssd['STOP_SUCCESSFUL'],
        label='Successful Stop Count',
        color='green',
        marker='o'
    )
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel("SSD (ms)")
    plt.ylabel("Count")
    plt.grid(True)
    plt.legend()

    # Save the plot
    plot_path = os.path.join(analysis_root, f"st_count_vs_ssd_{part}.png")
    plt.savefig(plot_path)
    plt.close()


def plot_rt_vs_ssd(event_pd, part, analysis_root):
    """
    Plot RT vs SSD for a given participant.

    Parameters:
    event_pd (pd.DataFrame): DataFrame containing event data.
    part (str): Participant identifier.
    analysis_root (str): Root directory for saving the plots.
    """
    # Mean Stop RT for each SSD
    stop_pd = event_pd[event_pd["epoch_class"] == "STOP_UNSUCCESSFUL"].copy()
    rt_by_ssd = stop_pd.groupby("ssd")["rt"].mean().reset_index().sort_values("ssd")
    go_rt = event_pd[event_pd["epoch_class"].isin(["GO_SUCCESSFUL"])]["rt"].mean()
    rt_to_plot = rt_by_ssd['rt'] - go_rt

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(
        rt_by_ssd['ssd'],
        rt_to_plot,
        label='Stop RT - Go RT',
        color='green',
        marker='o'
    )

    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel("SSD (ms)")
    plt.ylabel("st rt - RT (ms)")
    plt.grid(True)
    plt.legend()

    # Save the plot
    plot_path = os.path.join(analysis_root, f"rt_vs_ssd_{part}.png")
    plt.savefig(plot_path)
    plt.close()


def plot_dynamic_behavioral_data(event_pd, part, analysis_root):
    """
    Plot dynamic behavioral data for a given participant.

    Parameters:
    ssd (np.ndarray): Array containing SSD values.
    rt (np.ndarray): Array containing RT values.
    part (str): Participant identifier.
    analysis_root (str): Root directory for saving the plots.
    """
    ssd, st_epochs = (
        event_pd[event_pd["epoch_class"].isin(["STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL"])]["ssd"].values,
        event_pd[event_pd["epoch_class"].isin(["STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL"])]["epoch_idx"].values,
    )
    rt, rt_epochs = (
        event_pd[event_pd["epoch_class"].isin(["GO_SUCCESSFUL"])]["rt"].values,
        event_pd[event_pd["epoch_class"].isin(["GO_SUCCESSFUL"])]["epoch_idx"].values,
    )
    st_rt, st_rt_epochs = (
        event_pd[event_pd["epoch_class"].isin(["STOP_UNSUCCESSFUL"])]["rt"].values,
        event_pd[event_pd["epoch_class"].isin(["STOP_UNSUCCESSFUL"])]["epoch_idx"].values,
    )
    # Plot the dynamic behavioral data
    plt.figure(figsize=(12, 6))
    plt.plot(st_epochs, ssd, label="SSD", color="blue", marker="o")
    plt.plot(rt_epochs, rt, label="RT", color="red", marker="o")
    plt.plot(st_rt_epochs, st_rt, label="ST RT", color="green", marker="o")
    plt.title(f"SSD and RT for Participant {part}")
    plt.xlabel("Trial index")
    plt.ylabel("Value (s)")
    plt.grid(True)
    plt.legend()

    # Save the plot
    plot_path = os.path.join(analysis_root, f"dynamic_bssd_rt_{part}.png")
    plt.savefig(plot_path)
    plt.close()


def plot_trial_stats(pd_parts, analysis_root):
    """
    Plot trial statistics for a given participant.

    Parameters:
    pd_parts (pd.DataFrame): DataFrame containing participant data.
    analysis_root (str): Root directory for saving the plots.
    """
    name_mapping = {
        "GO_SUCCESSFUL": "GO",
        "GO_UNSUCCESSFUL": "UG",
        "STOP_SUCCESSFUL": "SS",
        "STOP_UNSUCCESSFUL": "US",
        "DISCARD": "REMOVED",
    }
    epoch_pd = pd_parts.groupby(["part", "epoch_idx"]).first()
    epoch_pd["epoch_class"] = epoch_pd["epoch_class"].map(name_mapping)
    sns.catplot(data=epoch_pd, x="epoch_class", kind="count", palette="pastel", col="part", col_wrap=4)
    # add text labels on top of each bar
    for ax in plt.gcf().axes:
        for p in ax.patches:
            height = p.get_height()
            ax.annotate(
                f"{int(height)}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=10,
                color="black",
                xytext=(0, 5),
                textcoords="offset points",
            )
    # Save the plot
    plot_path = os.path.join(analysis_root, f"trial_stats.png")
    plt.savefig(plot_path)
    plt.close()


def plot_beh_data(pd_parts, analysis_root):
    keys = ["ssrt", "ssd", "rt", "percent_stop_response", "go_accuracy"]
    fig, axes = plt.subplots(2, np.ceil(len(keys) / 2).astype(int), figsize=(15, 9))
    for ax, key in zip(axes.flatten(), keys):
        if key == "rt":
            pd_tmp = pd_parts[["part", "rt", "st_rt"]].melt(id_vars="part", var_name="condition", value_name="RT")
        else:
            pd_tmp = pd_parts
        if key != "rt":
            sns.barplot(data=pd_tmp, x=["Group"] * len(pd_tmp), y=key, color="lightblue", ax=ax)
            sns.stripplot(data=pd_tmp, x=["Group"] * len(pd_tmp), y=key, hue="part", jitter=True, size=8, ax=ax)
        else:
            sns.barplot(data=pd_tmp, x="condition", y="RT", color="lightblue", ax=ax)

            # Individual participant points and connecting lines
            sns.lineplot(
                data=pd_tmp,
                x="condition",
                y="RT",
                hue="part",
                units="part",
                estimator=None,
                marker="o",
                color="black",
                alpha=0.5,
                ax=ax,
            )
        ax.set_title(f"{key} by participant")
        ax.set_ylabel(key)
        ax.set_xlabel("Participant")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(analysis_root, "behavioral_data.png"))
    plt.close()


if __name__ == "__main__":
    bids_root = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bids_test"
    analysis_root = r"C:\Users\Amedeo Ceglia\Documents\DATA_HDD_JULIEN\TOC_STOP_n_7\bids_test\analysis"
    os.makedirs(analysis_root, exist_ok=True)
    T_MIN = -0.25
    T_MAX = 1.5
    freqs = np.arange(1, 30, 1)
    parts = ["01", "02", "03", "04", "05", "06", "07"]
    # parts = ['02']
    pd_parts = None
    parts_power = {}
    to_exclude = {"05": {"run": [5, 6]}}
    annot_total = None
    for part in parts:
        dic_part = {}
        event_dict = {}
        parts_power[part] = {}
        run_to_exclude = []
        if part in to_exclude:
            run_to_exclude = to_exclude[part].get("run", [])
        bipolar_raw = concate_runs(part, bids_root, run_to_exclude, filter=False)
        total_epochs = annotate_epochs(bipolar_raw)
        annot_df = bipolar_raw.annotations.to_data_frame(time_format="ms")
        percent_stop_response = get_percent_stop_response(annot_df, discard_as_successful=True, ignore_discard=True)
        event_pd = get_event_pd(bipolar_raw, percentile=percent_stop_response)
        annot_df = bipolar_raw.annotations.to_data_frame(time_format="ms")
        plot_rt_vs_ssd(event_pd, part, analysis_root)
        plot_st_count_vs_ssd(event_pd, part, analysis_root)
        plot_dynamic_behavioral_data(event_pd, part, analysis_root)
        dic_part["part"] = [part]
        dic_part["ssrt"] = [event_pd["ssrt"].values[0]]
        dic_part["ssd"] = [
            event_pd[event_pd["epoch_class"].isin(["STOP_SUCCESSFUL", "STOP_UNSUCCESSFUL"])]["ssd"].mean()
        ]
        dic_part["rt"] = [event_pd[event_pd["epoch_class"].isin(["GO_SUCCESSFUL"])]["rt"].mean()]
        dic_part["st_rt"] = [event_pd[event_pd["epoch_class"].isin(["STOP_UNSUCCESSFUL"])]["rt"].mean()]
        dic_part["percent_stop_response"] = [percent_stop_response]
        dic_part["go_accuracy"] = [get_go_accuracy(annot_df)]
        event_pd["part"] = part
        pd_parts = pd.concat([pd_parts, pd.DataFrame(dic_part)], ignore_index=True)
        annot_total = pd.concat([annot_total, event_pd], ignore_index=True)
    plot_beh_data(pd_parts, analysis_root)
    plot_trial_stats(annot_total, analysis_root)
