import datetime
import glob
import os
import re
from functools import wraps

import numpy as np
from torch import nn


MLP_NORM = {"BN": nn.BatchNorm1d, "LN": nn.LayerNorm, "None": None}


def split_batch(minibatch_size, batch_size, shuffle=True):
    indices = np.random.permutation(batch_size) if shuffle else np.arange(batch_size)
    for idx in range(0, batch_size, minibatch_size):
        if idx + minibatch_size * 2 >= batch_size:
            yield indices[idx:]
            break
        yield indices[idx : idx + minibatch_size]


def disable_grad(model):
    for p in model.parameters():
        p.requires_grad = False


def remove_empty_events(directory):
    regex = r"events.*"
    subdirectories = glob.glob(os.path.join(directory, "*"))

    for subdir in subdirectories:
        files = glob.glob(os.path.join(subdir, "*"))
        for file in files:
            if re.search(regex, os.path.basename(file)):
                os.remove(file)
        if os.path.isdir(subdir) and not os.listdir(subdir):
            os.rmdir(subdir)


def time_remain(time, epoch, nepoch, last_epoch=0):
    time = time / (epoch - last_epoch) * (nepoch - epoch)
    output = "remain " + str(datetime.timedelta(seconds=int(time)))
    return output


class LogIt:
    def __init__(self, logfile="output.log"):
        self.logfile = logfile

    def __call__(self, func):
        @wraps(func)
        def wrapped_function(*args, **kwargs):
            with open(self.logfile, mode="a", encoding="utf-8") as opened_file:
                output = list(map(str, args)) if len(args) else []
                output += [f"{k}={v}" for k, v in kwargs.items()]
                opened_file.write(", ".join(output) + "\n")
            return func(*args, **kwargs)

        return wrapped_function


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data, gain=np.sqrt(2))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class MLP(nn.Module):
    def __init__(self, dims, activation=nn.ReLU, last_activation=False, norm="None", last_norm=False):
        super().__init__()
        norm = MLP_NORM[norm]
        self.output_dim = dims[-1]
        layers = []
        for k in range(len(dims) - 1):
            layers.append(nn.Linear(dims[k], dims[k + 1]))
            if norm is not None:
                layers.append(norm(dims[k + 1]))
            layers.append(activation())
        if not last_activation:
            layers.pop()
        if (norm is not None) and (not last_norm):
            layers.pop()
        self.mlp = nn.Sequential(*layers)
        self.apply(weight_init)

    def forward(self, obs):
        return self.mlp(obs.flatten(1))
