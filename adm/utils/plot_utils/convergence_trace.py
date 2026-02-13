import torch
import matplotlib.pyplot as plt


def plot_solver_traces(solver_stats, start_idx, only_converged):
    steps = torch.arange(start_idx, solver_stats["abs_trace"].detach().cpu().shape[1])
    fig, axs = plt.subplots(2, 2, tight_layout=True)

    abs_trace = solver_stats["abs_trace"].detach().cpu()
    rel_trace = solver_stats["rel_trace"].detach().cpu()

    # if only_converged:
    #     converged = solver_stats["converged"].detach().cpu()
    #     abs_trace = abs_trace[converged]
    #     rel_trace = rel_trace[converged]

    abs_trace = abs_trace[:, start_idx:]
    rel_trace = rel_trace[:, start_idx:]

    axs[0, 0].plot(steps, torch.mean(abs_trace, axis=0))
    axs[0, 0].set_title("Average Absolute Trace")
    worst_trace_index = torch.argmax(abs_trace[:, -1])
    axs[0, 1].plot(steps, abs_trace[worst_trace_index])
    axs[0, 1].set_title("Worst Absolute Trace")

    axs[1, 0].plot(steps, torch.mean(rel_trace, axis=0))
    axs[1, 0].set_title("Average Relative Trace")
    worst_trace_index = torch.argmax(rel_trace[:, -1])
    axs[1, 1].plot(steps, rel_trace[worst_trace_index])
    axs[1, 1].set_title("Worst Relative Trace")
    return fig


def plot_solver_traces_per_sample(solver_stats, start_idx):
    steps = torch.arange(start_idx, solver_stats["abs_trace"].detach().cpu().shape[1])
    fig, axs = plt.subplots(1, 2, tight_layout=True)

    abs_trace = solver_stats["abs_trace"].detach().cpu()[:, start_idx:]
    rel_trace = solver_stats["rel_trace"].detach().cpu()[:, start_idx:]

    # converged = solver_stats["converged"].detach().cpu()
    # converged_mask = torch.zeros(solver_stats["nstep"].shape, dtype=torch.bool)
    # converged_mask[converged] = True
    # not_converged = torch.where(converged_mask == 0)[0]

    # axs[0].plot(steps, abs_trace[converged].T, alpha=0.2, c="blue")
    # axs[0].plot(steps, abs_trace[not_converged].T, alpha=0.2, c="red")
    # axs[0].set_title("Absolute Traces")
    # axs[1].plot(steps, rel_trace[converged].T, alpha=0.2, c="blue")
    # axs[1].plot(steps, rel_trace[not_converged].T, alpha=0.2, c="red")
    # axs[1].set_title("Relative Traces")
    
    axs[0].plot(steps, abs_trace.T, alpha=0.2)
    axs[0].set_title("Absolute Traces")
    axs[1].plot(steps, rel_trace.T, alpha=0.2)
    axs[1].set_title("Relative Traces")
    return fig
