import torch


def test_parallel_loop(model, data):
    """
    Test the parallelization of the loop function.
    """
    # Ensure model is in eval mode
    model.eval()

    # Test with a single sample
    loop1 = model.loop(
        torch.ones(1, 48).to("cuda"),
        torch.from_numpy(data["train"]["alpha"][0]).to("cuda"),
        torch.from_numpy(data["train"]["beta"][0]).to("cuda"),
        torch.from_numpy(data["train"]["matrix"][0]).to("cuda"),
        torch.from_numpy(data["train"]["bias"][0]).to("cuda"),
    )

    # Test with a batch of two samples
    loop2 = model.batch_loop(
        torch.ones(2, 48).to("cuda"),
        torch.from_numpy(data["train"]["alpha"][0:2]).to("cuda"),
        torch.from_numpy(data["train"]["beta"][0:2]).to("cuda"),
        torch.from_numpy(data["train"]["matrix"][0:2]).to("cuda"),
        torch.from_numpy(data["train"]["bias"][0:2]).to("cuda"),
    )

    assert (loop1 == loop2[0]).all(), "Loop parallelization failed!"
