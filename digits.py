"""Select the regularizer on validation data, then evaluate the winner once."""

import argparse
import json

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn


def split(y):
    return train_test_split(
        np.arange(len(y)), stratify=y, random_state=14, test_size=0.2
    )


def make(kind):
    layers = [nn.Flatten()]
    for a, b in [(784, 512), (512, 256)]:
        layers.extend([nn.Linear(a, b), nn.ReLU()])
        if kind == "dropout":
            layers.append(nn.Dropout(0.5))
        if kind == "batch_norm":
            layers.append(nn.BatchNorm1d(b))
    return nn.Sequential(*layers, nn.Linear(256, 10))


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    predictions = torch.cat([model(batch).argmax(dim=1) for batch in x.split(256)])
    return (predictions == y).double().mean().item()


def run(path, epochs):
    if epochs < 1:
        raise ValueError("Provide positive epochs")
    with np.load(path, allow_pickle=False) as data:
        x = torch.tensor(data["x_train"], dtype=torch.float32) / 255
        y = torch.tensor(data["y_train"], dtype=torch.long)
        tr, va = split(y.numpy())
        scores = {}
        best = -1
        for kind in ["baseline", "dropout", "l2", "batch_norm"]:
            torch.manual_seed(14)
            net = make(kind)
            opt = torch.optim.Adam(net.parameters(), lr=0.001)
            rng = np.random.default_rng(14)
            for _ in range(epochs):
                net.train()
                order = rng.permutation(tr)
                for start in range(0, len(order), 128):
                    idx = order[start : start + 128]
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
                    if kind == "l2":
                        loss = loss + 1e-4 * (
                            net[1].weight.square().sum() + net[3].weight.square().sum()
                        )
                    loss.backward()
                    opt.step()
            scores[kind] = accuracy(net, x[va], y[va])
            if scores[kind] > best:
                best = scores[kind]
                winner, selected = kind, net
        test = accuracy(
            selected,
            torch.tensor(data["x_test"], dtype=torch.float32) / 255,
            torch.tensor(data["y_test"]),
        )
        return {
            "epochs": epochs,
            "validation": scores,
            "winner": winner,
            "test_accuracy": test,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--epochs", type=int, default=1)
    args = p.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
