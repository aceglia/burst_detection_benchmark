import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

def plot_beh_data(pd_parts):
    import seaborn as sns
    keys = ["ssrt", "ssd", "rt", "percent_stop_response", "go_accuracy"]
    fig, axes = plt.subplots(2, np.ceil(len(keys) / 2).astype(int), figsize=(20, 5))
    for ax, key in zip(axes.flatten(), keys):
        if key == 'rt':
            pd_tmp = pd_parts[["part", "rt", "st_rt"]].melt(
                    id_vars="part",
                    var_name="condition",
                    value_name="RT"
                )
        else:
            pd_tmp = pd_parts
        if key != 'rt':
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
                ax=ax
            )
        ax.set_title(f"{key} by participant")
        ax.set_ylabel(key)
        ax.set_xlabel("Participant")
        ax.legend()
    # plt.show(block=True)

def plot_distribution_stop_signal_delay(ssd_list, rt_list, nth_rt):
    """Plot the distribution of stop-signal delays."""
    plt.hist(rt_list, bins=30, density=True, alpha=0.6, edgecolor="black", label="Observed rt distribution")

    # Gaussian curve
    x = np.linspace(rt_list.min(), rt_list.max(), 300)
    mu, sigma = norm.fit(rt_list)
    y = norm.pdf(x, mu, sigma)

    plt.plot(x, y, color="red", linewidth=2, label=f"Gaussian fit (μ={mu:.3f}s, σ={sigma:.3f}s)")
    plt.vlines(nth_rt, ymin=0, ymax=plt.gca().get_ylim()[1], color="green", linestyle="--", label=f"nth percentile RT")
    plt.xlim(0, max(rt_list) + 0.1)
    plt.vlines(np.mean(ssd_list), ymin=0, ymax=plt.gca().get_ylim()[1], color="red", linestyle="--", label="Mean SSD")
    plt.vlines(0, ymin=0, ymax=plt.gca().get_ylim()[1], color="black", linestyle="--", label="GO")
    plt.xlabel("Stop-Signal Delay (s)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.title("Distribution of GO-RT")
    plt.show()


def plot_tfr_log_power(ax, power, times, frequencies, channel_idx, freqs, vlim=None):
    power_db = power[:, channel_idx, :, :]
    power_db = np.mean(power_db, axis=0)
    mesh = ax.pcolormesh(
        times,
        frequencies,
        power_db,
        # shading="gouraud",
        cmap="RdBu_r",
        vmin=vlim[0] if vlim else None,
        vmax=vlim[1] if vlim else None,
    )

    # ax.set_yscale("log")
    ax.set_ylim(freqs[0], freqs[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    return mesh


def plot_event_matching(added_times, logs_from_start, trigs_from_start, trigs, log_data, pairs):
    fig, ax = plt.subplots(figsize=(18, 6))

    # Vertical levels
    log_bottom, log_top = -1, 0
    trig_bottom, trig_top = 0, 1

    # Original log events (orange)
    ax.vlines(
        logs_from_start, ymin=log_bottom, ymax=log_top, color="orange", linewidth=1.2, label="Original log events"
    )

    # Add original log codes below each line
    for t, code in zip(logs_from_start, log_data["Code"]):
        ax.text(t, -0.55, str(code), rotation=90, ha="center", va="top", fontsize=8, color="darkorange")

    # Build estimated codes for TRC triggers from matched pairs
    trig_codes = {}

    for ti, lj, dt, code in pairs:
        if ti >= 0:
            trig_codes[ti] = code

    # Original TRC triggers (blue)
    ax.vlines(
        trigs_from_start, ymin=trig_bottom, ymax=trig_top, color="blue", linewidth=1.2, label="Original TRC triggers"
    )

    # Add estimated codes above TRC trigger lines
    for ti, t in enumerate(trigs_from_start):
        if ti in trig_codes:
            code = trig_codes[ti]
        else:
            code = "Unknown"

        ax.text(t, 0.55, str(code), rotation=90, ha="center", va="bottom", fontsize=8, color="blue")

    # Added unmatched events (green), at the TRC level
    for ti, lj, event_time, code, dt in added_times:
        if ti == -1:
            t = float(event_time - trigs[0])

            ax.vlines(t, ymin=trig_bottom, ymax=trig_top, color="green", linewidth=1.5)

            ax.text(t, 0.55, str(code), rotation=90, ha="center", va="bottom", fontsize=8, color="green")

    # Formatting
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([-0.5, 0.5])
    ax.set_yticklabels(["Log", "TRC"])
    ax.set_xlabel("Time from start (s)")
    ax.set_title("Log events and TRC triggers with event codes")
    ax.grid(axis="x", alpha=0.3)

    # Legend
    ax.plot([], [], color="orange", label="Original log events")
    ax.plot([], [], color="blue", label="Original TRC triggers")
    ax.plot([], [], color="green", label="Added events")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()
