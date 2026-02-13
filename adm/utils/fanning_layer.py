import torch


class FanningLayer(torch.nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.in_repeat = out_features // in_features + 1
        self.out_features_eff = (in_features // out_features) * out_features
        self.is_fanin = in_features < out_features

    def forward(self, x):
        if self.is_fanin:
            x = x.repeat(1, self.in_repeat)
            x = x[:, :self.out_features]
        else:
            bs = x.shape[0]
            x = x[:, :self.out_features_eff]
            x = x.reshape(bs, self.out_features, -1).mean(-1)
        return x