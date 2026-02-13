import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wandb
import math

import torch
import torchvision
from torchvision import transforms
from datasets import load_dataset
from sklearn.datasets import make_moons
import random
import sklearn
from matplotlib.path import Path


def get_dataset_2_gaussian(n_sample=10000):
    def mix_of_gauss_2D(mus, sigmas, probs, n_sample):
        """
        Generate a mixture of 2D Gaussians.

        Parameters
        ----------
        mus: torch.Tensor [len(probs), 2]
            represents the means of the Gaussian distributions
        sigmas: torch.Tensor [len(probs),2]
            represents the standard deviations of the Gaussian distributions
        probs: torch.Tensor
            list of probabilities for each Gaussian

        Returns
        -------
        torch.Tensor
            represents the generated samples
        """
        n_distributions = len(probs)
        samples = []
        for _ in range(n_sample):
            idx = np.random.choice(n_distributions, p=probs)
            sample = torch.randn(2) * sigmas[idx, :]
            sample[0] += mus[idx, 0]
            sample[1] += mus[idx, 1]
            samples.append(sample)
        return torch.stack(samples)

    target_mus = torch.tensor([[4, -4], [4, 4]])
    target_sigmas = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    target_probs = torch.tensor([0.5, 0.5])
    target_samples = mix_of_gauss_2D(target_mus, target_sigmas, target_probs, n_sample)
    return target_samples


def get_moons_dataset(n_sample=50000):
    """
    Copied from: https://github.com/tanelp/tiny-diffusion/blob/master/datasets.py.
    """
    X, _ = make_moons(n_samples=n_sample, random_state=42, noise=0.03)
    X[:, 0] = (X[:, 0] + 0.3) * 2 - 1
    X[:, 1] = (X[:, 1] + 0.3) * 3 - 1

    return torch.from_numpy(X.astype(np.float32))


def get_line_dataset(n_sample=10000):
    """
    Copied from: https://github.com/tanelp/tiny-diffusion/blob/master/datasets.py.
    """
    rng = np.random.default_rng(42)
    w = 2
    l = -1
    d = -1
    x = rng.uniform(l, l + w, n_sample)
    y = rng.uniform(d, d + w, n_sample)
    X = np.stack((x, y), axis=1)
    X *= 1
    return torch.from_numpy(X.astype(np.float32))


def get_8gaussians_circle_dataset(n_sample=10000):
    """
    Copied from: https://github.com/tanelp/tiny-diffusion/blob/master/datasets.py.
    Produces circular 8 Gaussians
    """
    rng = np.random.default_rng(42)
    x = np.round(rng.uniform(-0.5, 0.5, n_sample) / 2, 1) * 2
    y = np.round(rng.uniform(-0.5, 0.5, n_sample) / 2, 1) * 2
    norm = np.sqrt(x**2 + y**2) + 1e-10
    x /= norm
    y /= norm
    theta = 2 * np.pi * rng.uniform(0, 1, n_sample)
    r = rng.uniform(0, 0.03, n_sample)
    x += r * np.cos(theta)
    y += r * np.sin(theta)
    X = np.stack((x, y), axis=1)
    X *= 3
    return torch.from_numpy(X.astype(np.float32))


def get_circle_dataset(radius=3, n_sample=10000):
    points = []
    while len(points) < n_sample:
        x, y = np.random.uniform(-radius, radius, 2)
        if x**2 + y**2 <= radius**2:
            points.append((x, y))
    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_ring_dataset(n_sample=10000, thickness=1.0):
    inner_radius = 3.0 - thickness
    outer_radius = 3.0

    points = []
    while len(points) < n_sample:
        x, y = np.random.uniform(-outer_radius, outer_radius, 2)
        r_squared = x**2 + y**2
        if inner_radius**2 <= r_squared <= outer_radius**2:
            points.append((x, y))
    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_square_filled_dataset(side=6.0, n_sample=10000):
    """Generate a filled square dataset."""
    X = np.random.uniform(-side / 2, side / 2, size=(n_sample, 2))
    return torch.from_numpy(X.astype(np.float32))


def get_square_border_dataset(n_sample=10000, thickness=1.0):
    """Generate a square annulus dataset (points between the boundaries of two squares)."""
    inner_side = 6.0 - (thickness * 2)
    outer_side = 6.0

    points = []

    # Calculate the boundaries of the inner and outer squares
    inner_half = inner_side / 2
    outer_half = outer_side / 2

    while len(points) < n_sample:
        x, y = np.random.uniform(-outer_half, outer_half, 2)

        # Check if the point is outside the inner square and inside the outer square
        if (abs(x) >= inner_half and abs(x) <= outer_half) or (
            abs(y) >= inner_half and abs(y) <= outer_half
        ):
            points.append((x, y))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_triangle_filled_dataset(side=6.0, n_sample=10000):
    """Generate a filled triangle dataset."""
    height = (np.sqrt(3) / 2) * side  # Calculate the height of the triangle
    points = []

    while len(points) < n_sample:
        # Generate random points in the bounding box of the triangle
        x = np.random.uniform(-side / 2, side / 2)
        y = np.random.uniform(-height / 2, height / 2)

        # Check if the point is inside the rotated triangle (180 degrees)
        if -y >= (-np.sqrt(3) * x + height / 2) and -y >= (np.sqrt(3) * x - height / 2):
            points.append((x, y))

    X = np.array(points) * 2.0 + 2.5
    return torch.from_numpy(X.astype(np.float32))


def get_triangle_border_dataset(n_sample=10000, thickness=1.0):
    """Generate an annulus (border-only) triangle dataset."""
    side = 6.0
    d = 0.2 * thickness

    height = (np.sqrt(3) / 2) * side  # Height of the equilateral triangle
    points = []

    def distance_to_edge(x, y):
        """Compute the minimum distance of (x, y) to any triangle edge."""
        # Edge equations:
        # d1 = abs(-np.sqrt(3) * x + y - height / 2) / np.sqrt(3**2 + 1)  # Right edge
        d1 = abs(y - np.sqrt(3) * x + height / 2) / np.sqrt(3**2 + 1)
        d2 = abs(np.sqrt(3) * x + y - height / 2) / np.sqrt(3**2 + 1)  # Left edge
        d3 = abs(y + height / 2)  # Base edge
        return min(d1, d2, d3)

    while len(points) < n_sample:
        x = np.random.uniform(-side / 2, side / 2)
        y = np.random.uniform(-height / 2, height / 2)

        # Check if inside triangle
        if -y >= (-np.sqrt(3) * x + height / 2) and -y >= (np.sqrt(3) * x - height / 2):
            # Check if it's near any of the three edges
            if distance_to_edge(x, y) <= d:
                points.append((x, y))

    X = np.array(points) * 2.0 + 2.5  # Scaling and shifting if needed
    X[:, 0] = X[:, 0] - 5.5  # scale x only
    return torch.from_numpy(X.astype(np.float32))


def get_star_filled_dataset(radius=4.0, n_sample=10000):
    """Generate a filled star dataset."""
    points = []

    # Function to generate star vertices
    def star_vertices(radius, num_vertices=5):
        vertices = []
        angle = np.pi / num_vertices
        rotation_offset = -np.pi / 2  # Rotate by -90 degrees
        for i in range(2 * num_vertices):
            r = radius if i % 2 == 0 else radius / 2.5
            theta = i * angle + rotation_offset
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            vertices.append((x, y))
        return np.array(vertices)

    # Generate the star vertices
    vertices = star_vertices(radius)

    # Create a Path object from the vertices
    star_path = Path(vertices)

    # Bounding box for the star
    min_x, min_y = vertices.min(axis=0)
    max_x, max_y = vertices.max(axis=0)

    while len(points) < n_sample:
        # Generate random points in the bounding box of the star
        x = np.random.uniform(min_x, max_x)
        y = np.random.uniform(min_y, max_y)

        # Check if the point is inside the star
        if star_path.contains_point((x, y)):
            y = -y  # reflect at x axis
            points.append((x, y))

    X = np.array(points) * 0.8
    return torch.from_numpy(X.astype(np.float32))


def get_star_border_dataset(radius=4.0, n_sample=10000):
    """Generate a star dataset filled towards the borders."""
    points = []

    # Function to generate star vertices
    def star_vertices(radius, num_vertices=5):
        vertices = []
        angle = np.pi / num_vertices
        rotation_offset = -np.pi / 2  # Rotate by -90 degrees
        for i in range(2 * num_vertices):
            r = radius if i % 2 == 0 else radius / 2.5
            theta = i * angle + rotation_offset
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            vertices.append((x, y))
        return np.array(vertices)

    # Generate the outer and inner star vertices
    outer_vertices = star_vertices(radius)
    inner_vertices = star_vertices(
        radius / 1.5
    )  # Inner star vertices with reduced radius

    # Create Path objects from the vertices
    outer_star_path = Path(outer_vertices)
    inner_star_path = Path(inner_vertices)

    # Bounding box for the outer star
    min_x, min_y = outer_vertices.min(axis=0)
    max_x, max_y = outer_vertices.max(axis=0)

    while len(points) < n_sample:
        # Generate random points in the bounding box of the star
        x = np.random.uniform(min_x, max_x)
        y = np.random.uniform(min_y, max_y)

        # Check if the point is inside the outer star and outside the inner star
        if outer_star_path.contains_point(
            (x, y)
        ) and not inner_star_path.contains_point((x, y)):
            y = -y  # Reflect at x axis
            points.append((x, y))

    X = np.array(points) * 0.8
    return torch.from_numpy(X.astype(np.float32))


def get_heart_dataset(n_sample=10000):
    """Generate a filled heart dataset."""
    points = []

    def heart_shape(x, y):
        """Implicit equation of a heart shape."""
        return x**2 + (y - (np.sqrt(np.abs(x)) - 1)) ** 2 - 1

    # Bounding box for the heart
    min_x, max_x = -3, 3
    min_y, max_y = -3, 3

    scale_factor = 2.25  # Adjusted scale factor to fit the heart within [-3, 3]
    vertical_shift = 1.5  # Vertical shift to center the heart

    while len(points) < n_sample:
        # Generate random points in the bounding box of the heart
        px = np.random.uniform(min_x, max_x)
        py = np.random.uniform(min_y, max_y)

        # Apply scaling factor and vertical shift
        scaled_px = px / scale_factor
        scaled_py = (py - vertical_shift) / scale_factor

        # Check if the point is inside the heart shape using the implicit equation
        if heart_shape(scaled_px, scaled_py) <= 0:
            points.append((px, py))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_arrow_dataset(n_sample=10000):
    """Generate a filled upward arrow dataset."""
    points = []

    def in_arrow_shape(x, y):
        """Check if the point (x, y) is inside the upward arrow shape."""
        # Rectangle part (shaft of the arrow)
        if -1 <= x <= 1 and -3 <= y <= 0:
            return True
        # Triangle part (arrowhead)
        if -3 <= x <= 3 and 0 <= y <= 3 and y <= 3 - abs(x):
            return True
        return False

    # Bounding box for the arrow
    min_x, max_x = -3, 3
    min_y, max_y = -3, 3

    while len(points) < n_sample:
        # Generate random points in the bounding box of the arrow
        px = np.random.uniform(min_x, max_x)
        py = np.random.uniform(min_y, max_y)

        # Check if the point is inside the arrow shape
        if in_arrow_shape(px, py):
            points.append((px, py))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_plus_dataset(n_sample=10000, thickness=1.0):
    """Generate a filled cross/plus symbol dataset."""
    points = []

    def in_cross_shape(x, y):
        """Check if the point (x, y) is inside the cross shape."""
        # Vertical rectangle part
        if -thickness <= x <= thickness and -3 <= y <= 3:
            return True
        # Horizontal rectangle part
        if -3 <= x <= 3 and -thickness <= y <= thickness:
            return True
        return False

    # Bounding box for the cross
    min_x, max_x = -3, 3
    min_y, max_y = -3, 3

    while len(points) < n_sample:
        # Generate random points in the bounding box of the cross
        px = np.random.uniform(min_x, max_x)
        py = np.random.uniform(min_y, max_y)

        # Check if the point is inside the cross shape
        if in_cross_shape(px, py):
            points.append((px, py))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_umbrella_dataset(
    radius=3.0, handle_length=4.0, curve_radius=1.0, n_sample=10000, thickness=0.1
):
    """Generate an umbrella-shaped dataset with thicker edges."""
    points = []

    def add_thick_points(x, y, thickness):
        """Adds multiple nearby points to simulate thickness."""
        offsets = np.linspace(-thickness, thickness, 3)  # Three levels of thickness
        for dx in offsets:
            for dy in offsets:
                points.extend(zip(x + dx, y + dy))

    # Semi-circle (umbrella top)
    theta = np.linspace(0, np.pi, n_sample // 4)
    x_top = radius * np.cos(theta)
    y_top = radius * np.sin(theta) + handle_length / 2
    add_thick_points(x_top, y_top, thickness)

    # Horizontal line (connects endpoints of semi-circle)
    x_line = np.linspace(-radius, radius, n_sample // 8)
    y_line = np.full_like(x_line, handle_length / 2)
    add_thick_points(x_line, y_line, thickness)

    # Vertical line (handle)
    y_handle = np.linspace(-handle_length / 2, handle_length / 2, n_sample // 4)
    x_handle = np.zeros_like(y_handle)
    add_thick_points(x_handle, y_handle, thickness)

    # Hook (quarter-circle)
    theta_hook = np.linspace(-np.pi / 2, 0, n_sample // 4)
    x_hook = curve_radius * np.cos(theta_hook)
    y_hook = curve_radius * np.sin(theta_hook) - handle_length / 2 + 1  # Shift hook up
    add_thick_points(x_hook, y_hook, thickness)

    X = np.array(points)

    # scaling and shifting
    X = (X - 1) * 0.7
    X[:, 0] = X[:, 0] + 1

    # randomly take n samples
    idx = np.random.choice(X.shape[0], n_sample, replace=False)
    X = X[idx]

    return torch.from_numpy(X.astype(np.float32))


def get_minus_symbol_dataset(n_sample=10000, thickness=1.0):
    """Generate a filled dataset shaped like a horizontal rectangle (minus symbol) with width 6 and height 3."""
    width = 6.0
    height = 3.0 * thickness**1.3

    points = []

    # Define the rectangle boundaries
    half_w, half_h = width / 2, height / 2  # Set width to 6 and height to 3

    while len(points) < n_sample:
        # Generate random points uniformly inside the rectangle
        x = np.random.uniform(-half_w, half_w)
        y = np.random.uniform(-half_h, half_h)
        points.append((x, y))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_times_symbol_dataset(n_sample=10000, thickness=1.0):
    """Generate a filled dataset shaped like a times symbol (X) within [-3,3] range."""
    size = 6.0
    width = 1.5 * thickness**0.7

    points = []

    half_size = size / 2
    half_width = width / 2

    while len(points) < n_sample:
        # Generate random points within bounding box
        x = np.random.uniform(-half_size, half_size)
        y = np.random.uniform(-half_size, half_size)

        # Condition for X shape: y should be close to x or -x
        if abs(y - x) <= half_width or abs(y + x) <= half_width:
            points.append((x, y))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_divide_symbol_dataset(n_sample=10000, thickness=1.0):
    """Generate a dataset shaped like a divide symbol: a horizontal rectangle with two circles above and below."""
    rect_width = 6.0
    rect_height = 1.5 * thickness
    circle_radius = 1.0 * thickness**0.4

    points = []

    half_w, half_h = rect_width / 2, rect_height / 2
    circle_centers = [
        (0, 2.5 * thickness**0.4),
        (0, -2.5 * thickness**0.4),
    ]  # Positions of the two circles

    while len(points) < n_sample:
        # Randomly choose whether to sample from the rectangle or circles
        choice = np.random.rand()
        if choice < 0.6:
            # Generate points inside the rectangle
            x = np.random.uniform(-half_w, half_w)
            y = np.random.uniform(-half_h, half_h)
        else:
            # Generate points inside one of the circles
            center_x, center_y = circle_centers[np.random.randint(2)]
            while True:
                x_offset = np.random.uniform(-circle_radius, circle_radius)
                y_offset = np.random.uniform(-circle_radius, circle_radius)
                if x_offset**2 + y_offset**2 <= circle_radius**2:
                    x, y = center_x + x_offset, center_y + y_offset
                    break

        points.append((x, y))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_woman_symbol_dataset(
    inner_radius=1.5, outer_radius=2.5, cross_size=1.5, n_sample=10000
):
    """Generate a dataset shaped like the woman symbol: a smaller ring with a plus-shaped cross at the bottom."""
    points = []

    while len(points) < n_sample:
        # Randomly decide whether to sample from the ring or the cross
        choice = np.random.rand()
        if choice < 0.7:
            # Generate points inside the ring
            x, y = np.random.uniform(-outer_radius, outer_radius, 2)
            r_squared = x**2 + y**2
            if inner_radius**2 <= r_squared <= outer_radius**2:
                points.append((x, y))
        else:
            # Generate points inside the vertical and horizontal bars of the plus sign
            if np.random.rand() < 0.5:
                # Vertical bar
                x = np.random.uniform(-cross_size / 5, cross_size / 5)
                y = np.random.uniform(-outer_radius - cross_size, -outer_radius)
            else:
                # Horizontal bar (increase thickness)
                x = np.random.uniform(-cross_size * 0.5, cross_size * 0.5)
                y = np.random.uniform(
                    -outer_radius - cross_size / 5 - 0.7,
                    -outer_radius + cross_size / 5 - 0.7,
                )
            points.append((x, y))

    X = np.array(points)
    return torch.from_numpy(X.astype(np.float32))


def get_letter_A_dataset(
    height=3.0, width=2.0, bar_thickness=0.5, scale=1.0, n_sample=10000
):
    """Generate a dataset shaped like the letter 'A' with 2 diagonal bars and 1 horizontal bar."""
    points = []

    left_slope = height / width

    while len(points) < n_sample:
        x = np.random.uniform(-width, width)
        y = np.random.uniform(0, height)

        # Calculate y-values for the left and right diagonals at the current x
        left_diagonal_y = left_slope * (x + width)
        right_diagonal_y = left_slope * (-x + width)

        # Check if the point is inside the left diagonal bar
        in_left_bar = (
            y <= left_diagonal_y + bar_thickness
            and y >= left_diagonal_y - bar_thickness
        )

        # Check if the point is inside the mirrored right diagonal bar
        in_right_bar = (
            y <= right_diagonal_y + bar_thickness
            and y >= right_diagonal_y - bar_thickness
        )

        # Define the middle horizontal bar (moved slightly up)
        # mid_y = 2 * height / 5
        mid_y = 2 * height / 7
        half_horizontal_length = width / 2
        in_middle_bar = (
            mid_y - bar_thickness / 2 <= y <= mid_y + bar_thickness / 2
            and abs(x) <= half_horizontal_length
        )

        y = y - height / 2  # center at y=0

        # If the point is inside the left or right diagonal bars, or inside the middle horizontal bar
        if in_left_bar or in_right_bar or in_middle_bar:
            points.append((x, y))

    # Convert list of points to numpy array and then to torch tensor
    X = np.array(points)

    X = X * scale  # scale the letter A
    return torch.from_numpy(X.astype(np.float32))


def get_letter_O_dataset(inner_radius=1.3, outer_radius=2.0, scale=1.0, n_sample=10000):
    """Generate a dataset shaped like the letter 'O' with points in an annulus."""
    points = []

    while len(points) < n_sample:
        x = np.random.uniform(-outer_radius, outer_radius)
        y = np.random.uniform(-outer_radius, outer_radius)

        # Calculate the distance from the origin
        distance_from_origin = np.sqrt(x**2 + y**2)

        # Check if the point is within the annulus
        if inner_radius <= distance_from_origin <= outer_radius:
            points.append((x, y))

    # Convert list of points to numpy array and then to torch tensor
    X = np.array(points) * scale
    return torch.from_numpy(X.astype(np.float32))


def get_letter_C_dataset(
    inner_radius=1.0,
    outer_radius=2.0,
    start_angle=30,
    end_angle=330,
    scale=1.0,
    n_sample=10000,
):
    """Generate a dataset shaped like the letter 'C' with points in a segment of an annulus."""
    points = []

    while len(points) < n_sample:
        # Generate random angle in the specified range
        angle = np.random.uniform(np.radians(start_angle), np.radians(end_angle))

        # Generate random radius within the annulus
        radius = np.random.uniform(inner_radius, outer_radius)

        # Convert polar coordinates to Cartesian coordinates
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)

        points.append((x, y))

    # Convert list of points to numpy array and then to torch tensor
    X = np.array(points) * scale
    return torch.from_numpy(X.astype(np.float32))


def get_dino_dataset(n_sample=10000):
    """
    Copied from: https://github.com/tanelp/tiny-diffusion/blob/master/datasets.py.
    """
    df = pd.read_csv("DatasaurusDozen.tsv", sep="\t")
    df = df[df["dataset"] == "dino"]

    rng = np.random.default_rng(42)
    ix = rng.integers(0, len(df), n_sample)
    x = df["x"].iloc[ix].tolist()
    x = np.array(x) + rng.normal(size=len(x)) * 0.15
    y = df["y"].iloc[ix].tolist()
    y = np.array(y) + rng.normal(size=len(x)) * 0.15
    x = (x / 54 - 1) * 4
    y = (y / 48 - 1) * 4
    X = np.stack((x, y), axis=1)
    return torch.from_numpy(X.astype(np.float32)).float()


def get_25gaussians(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    centers = [-1, -0.5, 0, 0.5, 1]
    dataset = []
    for i in range(n_sample // 25):
        for x in centers:
            for y in centers:
                point = np.random.randn(2) * 0.025
                point += [x, y]
                dataset.append(point)
    dataset = np.array(dataset, dtype="float32") * 2.828
    return torch.from_numpy(dataset).float()


def get_8gaussians(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    centers = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1.0 / np.sqrt(2), 1.0 / np.sqrt(2)),
        (1.0 / np.sqrt(2), -1.0 / np.sqrt(2)),
        (-1.0 / np.sqrt(2), 1.0 / np.sqrt(2)),
        (-1.0 / np.sqrt(2), -1.0 / np.sqrt(2)),
    ]
    dataset = []
    for i in range(n_sample):
        point = np.random.randn(2) * 0.025
        center = random.choice(centers)
        point += center
        dataset.append(point)
    dataset = np.array(dataset, dtype="float32") * 2.828
    return torch.from_numpy(dataset).float()


def get_swissroll(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    dataset = sklearn.datasets.make_swiss_roll(n_samples=n_sample, noise=0.1)[0]
    dataset = dataset.astype("float32")[:, [0, 2]] / 4.242
    return torch.from_numpy(dataset).float()


def get_2spirals(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    n = np.sqrt(np.random.rand(n_sample // 2, 1)) * 540 * (2 * np.pi) / 360
    d1x = -np.cos(n) * n + np.random.rand(n_sample // 2, 1) * 0.1
    d1y = np.sin(n) * n + np.random.rand(n_sample // 2, 1) * 0.1
    x = np.vstack((np.hstack((d1x, d1y)), np.hstack((-d1x, -d1y))))
    x += np.random.randn(*x.shape) * 0.1
    dataset = x / 2.828
    return torch.from_numpy(dataset).float()


def get_circles(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    data = sklearn.datasets.make_circles(n_samples=n_sample, factor=0.5, noise=0.025)[0]
    dataset = data.astype("float32") * 2.828
    return torch.from_numpy(dataset).float()


def get_2sines(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    x = (np.random.rand(n_sample) - 0.5) * 2 * np.pi
    u = (np.random.binomial(1, 0.5, n_sample) - 0.5) * 2
    y = u * np.sin(x) * 2.5 + np.random.randn(*x.shape) * 0.05
    dataset = np.stack((x, y), 1)
    return torch.from_numpy(dataset).float()


def get_checkerboard(n_sample):
    """
    Copied from: https://github.com/KiUngSong/Toy-Diffusion-Models/blob/main/dataset/toy_2d.py
    """
    centers = [
        (-1.5, 1.5),
        (0.5, 1.5),
        (-0.5, 0.5),
        (1.5, 0.5),
        (-1.5, -0.5),
        (0.5, -0.5),
        (-0.5, -1.5),
        (1.5, -1.5),
    ]
    dataset = []
    for i in range(n_sample):
        point = np.random.uniform(-0.5, 0.5, size=2)
        center = random.choice(centers)
        point += center
        dataset.append(point)
    dataset = np.array(dataset, dtype="float32") * 2
    return torch.from_numpy(dataset).float()


DATASETS_2D = {
    "2_gaussians": get_dataset_2_gaussian,
    "moons": get_moons_dataset,
    "line": get_line_dataset,
    "8gaussians_circle": get_8gaussians_circle_dataset,
    "circle": get_circle_dataset,
    "ring": get_ring_dataset,
    "square_filled": get_square_filled_dataset,
    "square_border": get_square_border_dataset,
    "triangle_filled": get_triangle_filled_dataset,
    "triangle_border": get_triangle_border_dataset,
    "star_filled": get_star_filled_dataset,
    "star_border": get_star_border_dataset,
    "heart": get_heart_dataset,
    "arrow": get_arrow_dataset,
    "plus_symbol": get_plus_dataset,
    "umbrella": get_umbrella_dataset,
    "minus_symbol": get_minus_symbol_dataset,
    "times_symbol": get_times_symbol_dataset,
    "divide_symbol": get_divide_symbol_dataset,
    "woman_symbol": get_woman_symbol_dataset,
    "letter_A": get_letter_A_dataset,
    "letter_O": get_letter_O_dataset,
    "letter_C": get_letter_C_dataset,
    "dino": get_dino_dataset,
    "25gaussians": get_25gaussians,
    "8gaussians": get_8gaussians,
    "swissroll": get_swissroll,
    "2spirals": get_2spirals,
    "circles": get_circles,
    "2sines": get_2sines,
    "checkerboard": get_checkerboard,
}
