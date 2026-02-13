# Inverse Problems with diffusion flow priors
This subpackage implements solvers and forward operators for a number of inverse problems.
We modify the sampling pipeline (HF diffusers style) to incorporate a data consistency GD step into the sampling from the flow/diffusion prior.
As the flow scheduler normally is called independent of the GD step, the behavior is different for implicit schedulers where the forward operator needs to be passed to the scheduler to find the implicit ODE step.