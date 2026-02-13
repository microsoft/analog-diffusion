import torch
import matplotlib.pyplot as plt
import numpy as np
import wandb
from PIL import Image
import torchvision
from matplotlib.gridspec import GridSpec
from adm.utils.data_utils.get_dataset import plot_2d_samples


def visualize_images(
    groundtruth, corrupted, reconstructions, forward_operator, filename=None
):
    groundtruth = groundtruth[: min(groundtruth.shape[0], 10)]
    corrupted = corrupted[: min(corrupted.shape[0], 10)]
    reconstructions = reconstructions[: min(reconstructions.shape[0], 10)]

    fig, axs = plt.subplots(3, len(reconstructions), figsize=(16, 4))
    for i, (gt, corrupt, recon) in enumerate(
        zip(groundtruth, corrupted, reconstructions)
    ):
        axs[0, i].imshow(gt.cpu().permute(1, 2, 0) / 2 + 0.5)
        axs[0, i].set_axis_off()
        axs[1, i].imshow(
            forward_operator.corrupted_to_img(corrupt)[0]
            .cpu()
            .clamp(-1, 1)  # Noise can make it go out of bounds
            .permute(1, 2, 0)
            / 2
            + 0.5
        )
        axs[1, i].set_axis_off()
        axs[2, i].imshow(recon.cpu().permute(1, 2, 0) / 2 + 0.5)
        axs[2, i].set_axis_off()
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=200)
    fig.show()
    return fig


def plot_aoc_matrix(digitaltwin):

    aoc_matrix = (
        digitaltwin.aimcell.matrix_structure.build_aoc_matrix().detach().cpu().numpy()
    )
    plt.imshow(aoc_matrix)
    plt.colorbar()
    plt.savefig("aoc_matrix.png")
    plt.close()


def visualize_matrix_structure(digitaltwin, time=False):
    aoc_model = digitaltwin.aimcell.matrix_structure
    aoc_matrix = aoc_model.build_aoc_matrix().detach().cpu()

    if time:
        time_vector = torch.cat(
            [
                torch.zeros(aoc_model.input_dim),
                torch.ones(aoc_model.layer_shapes[0][0]),
                torch.zeros(
                    aoc_model.matrix_size[0]
                    - aoc_model.input_dim
                    - aoc_model.layer_shapes[0][0]
                ),
            ]
        )
        aoc_matrix = torch.cat([aoc_matrix, time_vector.reshape(-1, 1)], dim=1)
        aoc_matrix = torch.cat([aoc_matrix, torch.zeros(1, aoc_matrix.shape[1])], dim=0)

    aoc_vector = aoc_model.build_aoc_vector_from_input(torch.ones(1, 2))
    aoc_vector = torch.cat([aoc_vector, torch.zeros(1, 1)], dim=1).T

    time_vector = torch.zeros_like(aoc_vector)
    time_vector[-1, :] = 1

    fig = plt.figure(figsize=(10, 5))  # Width and height of the figure
    gs = GridSpec(
        1,
        2 + aoc_model.num_layers,
        width_ratios=[48] + [1] * (aoc_model.num_layers + 1),
        wspace=1,
    )
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(aoc_matrix != 0)
    ax1.set_title("AOC Matrix")
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow((aoc_vector != 0) + 0.5 * (time_vector != 0))
    ax2.set_title("Input")
    ax2.axis("off")

    vector = torch.clone(aoc_vector)
    for i in range(2, aoc_model.num_layers + 2):
        ax = fig.add_subplot(gs[i])
        vector = aoc_matrix @ vector
        ax.imshow(1.0 * (vector != 0) + 0.5 * (time_vector != 0), vmin=0, vmax=1)
        ax.axis("off")
        ax.set_title(f"Iter {i-1}")
    plt.tight_layout()
    plt.savefig("aoc_matrix_schematic.png")
    plt.close()


def plot_weight_histogram(model: torch.nn.Module):
    """
    Plot the histogram of the weights of the model and the AOC matrix values.
    Args:
        model: The model to plot the histogram for.
    """
    matrix_values = (
        model.unit_cell_.matrix_structure.build_aoc_matrix()
        .detach()
        .cpu()
        .numpy()
        .flatten()
    )

    fig = plt.figure(figsize=(10, 6))
    plt.hist(matrix_values, bins=50, alpha=0.75, color="blue")
    plt.title("AOC matrix values")
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    wandb.log({"weight_matrix/matrix_histogram": wandb.Image(fig)})
    plt.close()

    fig2 = plt.figure(figsize=(10, 6))
    weights = np.concatenate(
        [
            w.detach().cpu().numpy().flatten()
            for w in model.unit_cell_.matrix_structure.weights
        ]
    )
    plt.hist(weights)
    plt.title("Weights values")
    # Save the histogram to wandb
    wandb.log({"weight_matrix/weights_histogram": wandb.Image(fig2)})
    plt.close()


def plot_image_grid(imgs, nrow=10):
    """
    Use make_grid to generate a grid using imgs, then plot it
    """
    grid = (
        torchvision.utils.make_grid(torch.tensor(imgs), nrow=nrow, padding=0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        + 1.0
    ) / 2.0
    grid = np.clip(grid, 0, 1)  # clip to [0, 1]
    plt.imshow(grid)
    plt.axis("off")
    plt.show()
    return plt.gcf()  # return the current figure


def plot_samples(images):
    # Make a grid out of the images
    if len(images.shape) == 4:
        fig = plot_image_grid(
            imgs=images,
            nrow=int(np.sqrt(images.shape[0])),
        )
    else:
        fig = plot_2d_samples(images)

    return fig


def make_grid(images, rows, cols):
    w, h = images.shape[1:3]
    grid = Image.new("RGB", size=(cols * w, rows * h))
    for i, image in enumerate(images):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image * 255).astype(np.uint8))
        grid.paste(image, box=(i % cols * w, i // cols * h))
    return grid
