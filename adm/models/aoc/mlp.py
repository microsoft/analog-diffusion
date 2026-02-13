import torch

from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config

from adm.utils.model_utils import build_sequential_model


class MLP(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        network: list,
        # Compatibility args
        num_inference_steps: int,
        input_shape: tuple[int],
    ):
        super().__init__()
        self.model = build_sequential_model(config=network)

    def forward(self, x, t, **kwargs):
        x = x.reshape(x.shape[0], -1)
        t = t.reshape(-1, 1)
        if t.shape[0] == 1:
            t = t.repeat(x.shape[0], 1)
        return self.model(torch.concat([x, t], axis=1))


class MLPWeighttied(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        network: list,
        self_iters: int,
        xavier_init: bool,
        input_scale_init: float,
        train_input_scale: bool,
        output_scale_init: float,
        train_output_scale: bool,
        input_projection: dict,
        output_projection: dict,
        # Compatibility args
        num_inference_steps: int,
        input_shape: tuple[int],
    ):
        super().__init__()
        self.model = build_sequential_model(config=network)
        if xavier_init:
            self.init_xavier()

        self.in_scaling = torch.nn.Parameter(
            torch.tensor(float(input_scale_init)), requires_grad=train_input_scale
        )
        self.out_scaling = torch.nn.Parameter(
            torch.tensor(float(output_scale_init)), requires_grad=train_output_scale
        )

        self.input_projection_ = build_sequential_model(input_projection)
        self.output_projection_ = build_sequential_model(output_projection)

    def forward_iter(self, z, t, conditioning):
        z = z.reshape(z.shape[0], -1)
        t = t.reshape(-1, 1)
        if t.shape[0] == 1:
            t = t.repeat(z.shape[0], 1)
        return conditioning + self.model(torch.concat([z, t], axis=1))

    def forward(self, z, t, conditioning, self_iters=None):
        z *= self.in_scaling
        t *= self.in_scaling
        conditioning *= self.in_scaling

        conditioning = self.input_projection_(conditioning)

        if self_iters is None:
            # Training mode
            self_iters = self.config.self_iters

            for _ in range(self_iters):
                z = self.forward_iter(z, t, conditioning)
        else:
            # Evaluation mode
            trace = []
            with torch.no_grad():
                for _ in range(self_iters):
                    z_old = z.clone()
                    z = self.forward_iter(z, t, conditioning)
                    trace.append(torch.norm(z - z_old).item())
            self.solver_stats = {"trace": trace}
        z *= self.out_scaling
        return z

    def init_xavier(self):
        for m in self.model.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0)
