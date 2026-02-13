from abc import ABC, abstractmethod


def load_stepsize_scheduler(name: str, **kwargs):
    """
    Get step size scheduler by name

    Parameters
    ----------
    name : str
        Name of the step size scheduler
    args : dict
        Parameters for the step size scheduler

    Returns
    -------
    StepSizeScheduler
    """

    if name == "constant":
        return ConstantStepSizeScheduler(**kwargs)
    else:
        raise ValueError(f"Unknown step size scheduler: {name}")


class LikelihoodStepSizeScheduler(ABC):
    """
    Abstract base class for likelihood step size schedulers.
    """

    @abstractmethod
    def step(self):
        """
        Update the step size.
        """

    @property
    @abstractmethod
    def step_size(self):
        """
        Return the step size
        """


class ConstantStepSizeScheduler:
    """
    Scheduler for constant step size.
    """

    def __init__(self, step_size, **kwargs):
        self._step_size = step_size

    @property
    def step_size(self):
        """
        Return the step size
        """
        return self._step_size

    def step(self):
        """
        Keep the step size constant.
        """
        pass
