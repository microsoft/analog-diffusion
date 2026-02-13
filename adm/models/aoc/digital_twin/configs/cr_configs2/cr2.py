# Standard Library
from pathlib import Path

# 3rd party
import matplotlib.pyplot as plt
import numpy as np

# AIM
from aim.common import file_utils
from aim.processing.colours import colours_more

NGVS = 64


def load_config():
    repo = file_utils.repo_root()

    config_dir = repo / "users/jiaqi/data_for_dt"

    config = file_utils.load_structured(config_dir / "Jan2025_48var.yaml")

    return config


def simulate_response_by_cr_r(r: float, two_order_polynomials: np.ndarray):
    """
    r: new darkness / old darkness
    Single channel response: y = ax2 + bx + c
    """

    a = two_order_polynomials[0]
    b = two_order_polynomials[1]
    c = two_order_polynomials[2]

    x = np.linspace(0, 1, NGVS)
    y = a * x**2 + b * x + c

    ymax = a + b + c

    # new_y - y = diff
    diff = (ymax - y) / (ymax - c) * (r - 1) * c

    new_y = y + diff
    # fit two order polynomials
    return np.polyfit(x, new_y, 2)

    # another method
    # new_a = a - a / (ymax - c)
    # new_b = b - b / (ymax - c)
    # new_c = c - c / (ymax - c) + c * (r - 1) * ymax / (ymax - c)
    # new_y = new_a * x**2 + new_b * x + new_c
    # return np.array([new_a, new_b, new_c])


def simulate_response_by_cr_r_all_channels(
    r_arr: np.ndarray, two_order_polynomials: np.ndarray
):
    """
    r_arr: new darkness / old darkness, (nvar,)
    two_order_polynomials: N channels x 3
    """

    nvars, _ = two_order_polynomials.shape

    for i in range(nvars):
        if i == 0:
            new_two_order_polynomials = simulate_response_by_cr_r(
                r_arr[i], two_order_polynomials[i]
            )
        else:
            new_two_order_polynomials = np.vstack(
                (
                    new_two_order_polynomials,
                    simulate_response_by_cr_r(r_arr[i], two_order_polynomials[i]),
                )
            )
    return new_two_order_polynomials


def generate_new_config_by_cr_r(r: float, weigths_distortion: dict):

    negative_distortion = np.array(weigths_distortion["negative_row12"])
    positive_distortion = np.array(weigths_distortion["positive_row12"])

    new_negative_distortion = simulate_response_by_cr_r_all_channels(
        r * np.ones(negative_distortion.shape[0]), negative_distortion
    )
    # ratio between negative drakness and positive darkness
    r_paths_diff = negative_distortion[:, -1] / positive_distortion[:, -1]
    r_paths_diff_variance = np.random.uniform(1.08, 1.18, size=r_paths_diff.shape)
    r_paths_diff = r_paths_diff * r_paths_diff_variance
    new_positive_distortion = simulate_response_by_cr_r_all_channels(
        r_paths_diff * r, positive_distortion
    )

    return new_negative_distortion.tolist(), new_positive_distortion.tolist()


def plot_response(
    negative_distortion,
    positive_distortion,
    ratio: float,
    fig: plt.Figure = None,
    ax: plt.Axes = None,
    color: str = "k",
):
    """N x 3, N x 3"""
    x = np.linspace(0, 1, NGVS)

    if fig is None or ax is None:
        fig, ax = plt.subplots(2, 2, figsize=(16, 12))

    # 0, 0, channel 1 negative
    ax[0, 0].plot(
        x, np.polyval(negative_distortion[0], x), label=f"r={ratio}", color=color
    )
    ax[0, 0].set_title("Channel 1 Negative")
    ax[0, 0].legend()
    # 0, 1, channel 1 positive
    ax[0, 1].plot(
        x, np.polyval(positive_distortion[0], x), label=f"r={ratio}", color=color
    )
    ax[0, 1].set_title("Channel 1 Positive")
    ax[0, 1].legend()
    # 1, 0, channel 24 negative
    ax[1, 0].plot(
        x, np.polyval(negative_distortion[23], x), label=f"r={ratio}", color=color
    )
    ax[1, 0].set_title("Channel 24 Negative")
    ax[1, 0].legend()
    # 1, 1, channel 24 positive
    ax[1, 1].plot(
        x, np.polyval(positive_distortion[23], x), label=f"r={ratio}", color=color
    )
    ax[1, 1].set_title("Channel 24 Positive")
    ax[1, 1].legend()
    return fig, ax


def export_config(negative_distortion, positive_distortion, ratio: float):

    config = load_config()
    config["column_wise_weights_distortion"]["negative_row12"] = negative_distortion
    config["column_wise_weights_distortion"]["positive_row12"] = positive_distortion

    repo = file_utils.repo_root()
    new_config_dir = repo / "users/jiaqi/cr_configs2"
    new_config_dir.mkdir(exist_ok=True)
    new_config_dir = new_config_dir / f"cr_r_{ratio}.yaml"
    file_utils.save_structured(new_config_dir, config)


def main():

    config = load_config()
    weigths_distortion = config["column_wise_weights_distortion"]
    negative_distortion = np.array(weigths_distortion["negative_row12"])
    positive_distortion = np.array(weigths_distortion["positive_row12"])

    ratios = np.arange(0.1, 2.1, 0.1)
    ratios = np.around(ratios, 1)
    cmap = colours_more(len(ratios))

    fig, ax = plt.subplots(2, 2, figsize=(16, 12))

    for i, r in enumerate(ratios):

        negative_distortion, positive_distortion = generate_new_config_by_cr_r(
            r, config["column_wise_weights_distortion"]
        )
        fig, ax = plot_response(
            negative_distortion, positive_distortion, r, fig, ax, color=cmap[i]
        )

        export_config(negative_distortion, positive_distortion, r)

    r = 1
    negative_distortion, positive_distortion = generate_new_config_by_cr_r(
        r, config["column_wise_weights_distortion"]
    )
    fig, ax = plot_response(
        negative_distortion, positive_distortion, r, fig, ax, color="k"
    )


if __name__ == "__main__":
    main()
    plt.show()
