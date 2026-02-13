# from before_Nov24.training.numpy_dataloaders import NumpyDataset
import torchvision
import os
from datasets import load_dataset, DownloadConfig
import torch
from torchvision import transforms
from torch.utils.data.dataset import Dataset
import matplotlib.pyplot as plt

import h5py
import numpy as np
import os
import wandb
import math

from adm.utils.data_utils.data_processing import LatentDataset, PreprocessedDataset
from download_butterflies import ButterfliesDataset
from download_oxford_flowers import OxfordFlowersDataset
from download_afhq import AFHQDataset


class DictDataset(Dataset):
    """
    Workaround to make torchvision datasets better to handle.
    Torchvision datasets return tuples but want a dict so that we can always acces images as batch["image"].
    There could be more information per sample than just targets, so returning the data as a tuple is not smart.
    """

    def __init__(self, torchvision_dataset):
        super().__init__()
        self.ds = torchvision_dataset

    def __getitem__(self, idx):
        img, target = self.ds[idx]
        return {"image": img, "target": target}

    def __len__(self):
        return len(self.ds)


def get_dataset(
    dataset_name, train, img_width=None, data_dir=None, num_samples=None, **kwargs
):
    """
    Get the dataset object based on the dataset name.
    Optionally, specify where the data is either stored or downloaded to.

    Args:
    - dataset_name (str): the name of the dataset to load.
    - data_dir (str): the directory where the dataset is stored or downloaded to.
    """

    # FIXME: The problem is that cluster runs need to specify the data and model locations,
    # currently we do this with absolute paths but these then contain user names, so only the same user can eval
    # the run later.
    # A better solution would be to have relative paths from some base directory, e.g., aocflow root dir.
    # Stop using $CONFIG_DIR in amlt but still need a backwards compatible solution for existing runs.
    # if eval_locally and data_dir is not None:
    #     data_dir = "/".join(data_dir.split("/")[-3:])

    if dataset_name == "butterflies":
        dataset = get_butterflies(img_width, train, data_dir, **kwargs)
    elif dataset_name == "mnist":
        dataset = get_mnist(img_width, train, data_dir)
    elif dataset_name == "cifar10":
        dataset = get_cifar10(img_width, train, data_dir)
    elif dataset_name == "lsun_church":
        dataset = get_lsun_church(img_width, train, data_dir)
    elif dataset_name == "celeba":
        dataset = get_celeba(img_width, train, data_dir)
    elif dataset_name == "celeba_hq":
        dataset = get_celeba_hq(img_width, train, data_dir)
    elif dataset_name == "imagenet":
        # TODO CONTINUE IMAGENET EXTRACTION SEE CHATGPT
        raise Exception("Imagenet not fully extracted yet, hence doesn't work.")
        print("Loading Imagenet. This may take a while...")
        dataset = get_imagenet(img_width, train, data_dir)
        print("Loading Imagenet complete.")
    elif dataset_name == "afhq":
        dataset = get_afhq_v2(img_width, train, data_dir, **kwargs)
    elif dataset_name == "oxford_flowers":
        dataset = get_oxford_flowers102(img_width, train, data_dir, **kwargs)
    elif dataset_name == "ffhq":
        # TODO download from the zips
        raise Exception("Doesn't work yet: fix!!!")
        dataset = get_ffhq(img_width, train, data_dir)
    elif dataset_name == "fastmri":
        raise Exception("Doesn't work yet / not properly implemented yet.")
        # TODO use image_width
        dataset = get_fastmri(data_dir, "train" if train else "test")
    elif dataset_name == "nih_mri":
        # img_width is ignored (majority shape is selected)
        dataset = get_nih_mri(data_dir, "train" if train else "test")
    else:
        try:
            from adm.data import get_dataset

            return get_dataset(dataset_name, n_sample=num_samples)
        except KeyError:
            raise KeyError(f"Unknown dataset name {dataset_name}.")

    if num_samples:
        indices = list(range(num_samples))
        dataset = torch.utils.data.Subset(dataset, indices)

    assert (
        "image" in dataset[0].keys() or "latent" in dataset[0].keys()
    ), "Dataset items must be dict with key `image` or `latent`. The dataset you're requesting apparently hasn't been brought into this format yet."

    # dataset, img_size = get_images_from_batch(dataset)
    try:
        img_dim = dataset[0]["image"].shape
    except KeyError:
        img_dim = dataset[0]["latent"].shape
    return dataset, img_dim


def get_butterflies(res, train, data_dir, latent=False):

    if latent:
        assert train, "Latent dataset is only available for training"
        dataset = LatentDataset(data_dir)
        return dataset

    if train:
        transform = transforms.Compose(
            [
                transforms.Resize((res, res)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
    else:
        # Keep in [0, 1] and no augmentation for test set
        transform = transforms.Compose(
            [
                transforms.Resize((res, res)),
                transforms.ToTensor(),
            ]
        )

    dataset = ButterfliesDataset(
        root_dir=data_dir, train_split=train, transform=transform
    )

    return dataset


# TODO this dataset is also in data.py ("duplicate")
def get_mnist(res, train, data_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((res, res)),  # resize to resxres (from 28x28)
            transforms.ToTensor(),  # this normalises the data between [0, 1], also adds a channel for gray scale images
            transforms.Normalize(
                [0.5], [0.5]
            ),  # this normalises the data between [-1, 1]
        ]
    )

    dataset = torchvision.datasets.MNIST(
        root=data_dir,
        train=train,
        download=True,
        transform=transform,
    )

    dataset = DictDataset(torchvision_dataset=dataset)
    return dataset


def get_cifar10(res, train, data_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((res, res)),  # resize to resxres
            transforms.ToTensor(),  # this normalises the data between [0, 1]
            transforms.Normalize(
                [0.5], [0.5]
            ),  # this normalises the data between [-1, 1]
        ]
    )
    dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=train, download=True, transform=transform
    )

    dataset = DictDataset(torchvision_dataset=dataset)
    return dataset


def get_lsun_church(res, train, data_dir):
    split = "train" if train else "validation"
    download_config = DownloadConfig(cache_dir=data_dir)
    dataset = load_dataset(
        "tglcourse/lsun_church_train",
        split=split,
        trust_remote_code=True,
        download_config=download_config,
    )

    preprocess = transforms.Compose(
        [
            transforms.Resize((res, res)),
            (
                transforms.RandomHorizontalFlip()
                if train
                else transforms.Lambda(lambda x: x)
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    def transform(examples):
        images = [preprocess(image.convert("RGB")) for image in examples["image"]]
        return {"image": images}

    dataset.set_transform(transform)
    return dataset


def get_celeba(res, train, data_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((res, res)),
            transforms.ToTensor(),  # this normalises the data between [0, 1]
            transforms.Normalize(
                [0.5], [0.5]
            ),  # this normalises the data between [-1, 1]
        ]
    )
    dataset = torchvision.datasets.CelebA(
        root=data_dir,
        split="train" if train else "test",
        download=True,
        transform=transform,
    )  # native resolution: 178x218

    dataset = DictDataset(torchvision_dataset=dataset)
    return dataset


def get_imagenet(res, train, data_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((res, res)),
            transforms.ToTensor(),  # this normalises the data between [0, 1]
            transforms.Normalize(
                [0.5], [0.5]
            ),  # this normalises the data between [-1, 1]
        ]
    )
    dataset = torchvision.datasets.ImageNet(
        root=data_dir,
        split="val",  # TODO for debugging, actually: "train" if train else "val"
        transform=transform,
    )

    dataset = DictDataset(torchvision_dataset=dataset)
    return dataset


def get_afhq_v2(
    img_width, train, data_dir, subclass=None, latent=False, preprocessed=False
):
    assert not (
        latent and preprocessed
    ), "Can't have both latent and preprocessed dataset."
    if latent:
        assert train, "Latent dataset is only available for training"
        # NOTE: Do NOT flip latents post-encoding - VAE is not flip-equivariant!
        # Flips should be applied before VAE encoding (see encode_dataset_with_vae with add_flipped=True)
        # dataset = LatentDataset(data_dir)
        from train_flow_matching_afhq import LatentDataset

        dataset = LatentDataset(os.path.join(data_dir, "train_latents.pt"))
        return dataset

    if preprocessed:
        if train:
            # Images in [-1, 1] + data augmentation
            transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
        else:
            # Images in [0, 1]
            transform = None

        dataset = PreprocessedDataset(data_dir, train_split=train, transform=transform)
        return dataset

    if train:
        # Images in [-1, 1] + data augmentation
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    else:
        # Keep in [0, 1] and no augmentation for test set
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.ToTensor(),
            ]
        )

    dataset = AFHQDataset(
        data_dir, transform=transform, train_split=train, class_name=subclass
    )
    return dataset


def get_oxford_flowers102(img_width, train, data_dir, latent=False, preprocessed=False):
    assert not (
        latent and preprocessed
    ), "Can't have both latent and preprocessed dataset."
    if latent:
        assert train, "Latent dataset is only available for training"
        # NOTE: Do NOT flip latents post-encoding - VAE is not flip-equivariant!
        # Flips should be applied before VAE encoding (see encode_dataset_with_vae with add_flipped=True)
        dataset = LatentDataset(data_dir)
        return dataset

    if preprocessed:
        if train:
            # Images in [-1, 1] + data augmentation
            transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
        else:
            # Images in [0, 1]
            transform = None

        dataset = PreprocessedDataset(data_dir, train_split=train, transform=transform)
        return dataset

    if train:
        # Images in [-1, 1] + data augmentation
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
    else:
        # Keep in [0, 1] and no augmentation for test set
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.ToTensor(),
            ]
        )

    dataset = OxfordFlowersDataset(
        root_dir=data_dir, train_split=train, transform=transform
    )
    return dataset


def get_ffhq(img_width, train, data_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((img_width, img_width)),
            (
                transforms.RandomHorizontalFlip()
                if train
                else transforms.Lambda(lambda x: x)
            ),
            transforms.ToTensor(),  # normalizes data between [0, 1]
            transforms.Normalize(
                [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
            ),  # normalizes data between [-1, 1] for RGB images
        ]
    )
    dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(data_dir, "train" if train else "test"),
        transform=transform,
    )

    dataset = DictDataset(torchvision_dataset=dataset)
    return dataset


def get_celeba_hq(img_width, train, data_dir):
    transform = transforms.Compose(
        [
            transforms.Resize((img_width, img_width)),
            transforms.ToTensor(),  # this normalises the data between [0, 1]
            transforms.Normalize(
                [0.5], [0.5]
            ),  # this normalises the data between [-1, 1]
        ]
    )
    dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(data_dir, "train" if train else "val"),
        transform=transform,
    )

    dataset = DictDataset(torchvision_dataset=dataset)
    return dataset


class FastMRIDataset(Dataset):
    def __init__(self, root, split, transform=None, q=0.99):
        super().__init__()
        if split == "train":
            split_dir_name = "multicoil_train"
        elif split == "val":
            split_dir_name = "multicoil_val"
        elif split == "test":
            split_dir_name = "multicoil_test"
        self.root = root
        self.files_dir = os.path.join(root, split_dir_name)
        self.split = split
        self.transform = transform
        self.file_path_list = self._get_file_list()
        # load the dictioanry
        self.sample_idx_to_file_name_dict = self._txt_file_to_dict(
            file_path=os.path.join(self.files_dir, "sample_idx_to_file_name.txt")
        )
        x_train_quant_dict = torch.load(
            # always saved in the train folder
            os.path.join(self.root, "multicoil_train", "x_train_quant_dict.pt")
        )
        self.norm_divisor = x_train_quant_dict[0.99]

    def _get_file_list(self):
        file_path_list = []
        for r, d, files in os.walk(self.files_dir):
            for file in files:
                # this assumes that there are no other files in the folder
                if file not in [
                    "sample_idx_to_file_name.txt",
                    "x_train_quant_dict.pt",
                ]:
                    file_path_list.append(os.path.join(r, file))
        return file_path_list

    def _get_num_files(self):
        return len(self.file_path_list)

    def _txt_file_to_dict(self, file_path):
        # Read the text file and populate the dictionary
        sample_idx_to_file_name_dict = {}
        with open(file_path, "r") as file:
            for line in file:
                # Strip any leading/trailing whitespace and split by ':'
                key, value = line.strip().split(": ")
                # Add the key-value pair to the dictionary
                sample_idx_to_file_name_dict[int(key)] = value
        return sample_idx_to_file_name_dict

    def __getitem__(self, idx):
        # TODO
        file_path = self.file_path_list[idx]
        x_y_S_dict = torch.load(file_path)
        x, y, S = x_y_S_dict["x"], x_y_S_dict["y"], x_y_S_dict["S"]
        # normalize x
        x = x / self.norm_divisor

        return x, y, S

    def __len__(self):
        return self._get_num_files()


def get_fastmri(data_dir, split):
    # TODO potentially implement transforms, not done atm, because unclear which ones we would want
    dataset = FastMRIDataset(
        root=data_dir,
        split=split,
    )
    return dataset


class NIHMRIDataset(Dataset):
    def __init__(self, ims, image_shape):
        self.ims = ims
        self.image_shape = image_shape

    def __getitem__(self, idx):
        return {"image": self.ims[idx]}

    def __len__(self):
        return self.ims.shape[0]


def get_nih_mri(data_dir, split, plot=True):
    f = h5py.File(os.path.join(data_dir, "train_3D_3T_perf_2020.h5"), mode="r")
    keys = list(f.keys())

    im_list = []
    shape_list = []
    for i, key in enumerate(keys):
        if i % 500 == 0:
            print(f"Loading image {i} of {len(keys)}")
        im = torch.from_numpy(np.array(f[key + "/image"]))
        # gmap = torch.tensor(f[keys[0]+'/gmap'])
        im = torch.stack([im.real, im.imag], dim=3)
        im_list.append(im)
        shape_list.append(im.shape)

    # plot historam of height and width
    if plot:
        shape_list = np.array(shape_list)
        fig = plt.figure()
        plt.hist(shape_list[:, 0], bins=50, alpha=0.5, label="Slices")
        plt.hist(shape_list[:, 1], bins=50, alpha=0.5, label="Height")
        plt.hist(shape_list[:, 2], bins=50, alpha=0.5, label="Width")
        plt.xlabel("Shape dimension")
        plt.ylabel("Frequency")
        plt.legend()
        wandb.log({"dataset/shape_distribution": wandb.Image(fig)})
        plt.close(fig=fig)

    # find the majority shape in (H, W) (not time)
    shape_list = np.array(shape_list)
    unique_shapes, counts = np.unique(shape_list, axis=0, return_counts=True)
    majority_shape = unique_shapes[counts.argmax()]
    # select all images with the majority shape
    n_images_bef_sel = len(im_list)
    im_list = [
        im
        for im in im_list
        if tuple(im.shape[1:]) == tuple(majority_shape.tolist()[1:])
    ]
    n_images_after_sel = len(im_list)
    print(
        f"Selected {n_images_after_sel} images out of {n_images_bef_sel} with shape {majority_shape[1:]}"
    )

    # concatenate along time dimension (treat different timesteps as different images)
    ims = torch.concat(im_list, dim=0)

    print("here1")

    if plot:
        # plot the first few images on imshow, their magnitude
        fig = plt.figure(figsize=(10, 10))
        n_ims = 9
        idxs = np.random.choice(np.arange(0, ims.shape[0]), size=n_ims, replace=False)
        for i in range(n_ims):
            ax = fig.add_subplot(int(math.sqrt(n_ims)), int(math.sqrt(n_ims)), i + 1)
            idx = idxs[i]
            ax.imshow(abs(ims[idx, :, :, 0] + 1j * ims[idx, :, :, 1]), cmap="gray")
            ax.axis("off")
        plt.tight_layout()
        wandb.log({"dataset/images_magnitude": wandb.Image(fig)})
        plt.close(fig=fig)

        # plot histogramme of the intensities of all images
        fig = plt.figure(figsize=(10, 5))
        # use 1000 images for this only
        plt.hist(ims[:10000].numpy().flatten(), bins=100, alpha=0.5)
        plt.xlabel("Intensity (real and imaginary channel)")
        plt.ylabel("Frequency")
        wandb.log({"dataset/intensity": wandb.Image(fig)})
        plt.close(fig=fig)

    print("here2")

    # normalize
    min_quant = 0.01
    max_quant = 0.99
    # just use 10 images, quantile can't handle large tensors
    min_val = torch.quantile(ims[:10].flatten(), min_quant)
    max_val = torch.quantile(ims[:10].flatten(), max_quant)
    # clip at that value
    ims = torch.clip(ims, min=min_val, max=max_val)
    # scale to [-1, 1]
    ims = (ims - min_val) / (max_val - min_val) * 2 - 1
    # TODO preprocess: 1) min max scaling 2) clip?

    if plot:
        # plot histogramme of the intensities of all images, after normalization
        fig = plt.figure(figsize=(10, 5))
        # use 1000 images for this only
        plt.hist(ims[:10000].numpy().flatten(), bins=100, alpha=0.5)
        plt.xlabel("Intensity (real and imaginary channel)")
        plt.ylabel("Frequency")
        wandb.log({"dataset/intensity_normalized": wandb.Image(fig)})
        plt.close(fig=fig)

    dataset = NIHMRIDataset(ims=ims, image_shape=majority_shape)

    return dataset
