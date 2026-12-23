"""Modèles de nuages de points : mêmes architectures que les notebooks 02 et 03."""
import torch
import torch.nn as nn


def _encoder():
    layers, dims = [], [3, 64, 128, 256, 512]
    for i, o in zip(dims[:-1], dims[1:]):
        layers += [nn.Conv1d(i, o, 1), nn.BatchNorm1d(o), nn.ReLU()]
    return nn.Sequential(*layers)


def _decoder(latent, n_points):
    return nn.Sequential(nn.Linear(latent, 512), nn.ReLU(), nn.Linear(512, 1024), nn.ReLU(),
                         nn.Linear(1024, n_points * 3))


class PointNetAE(nn.Module):
    def __init__(self, latent=128, n_points=1024):
        super().__init__()
        self.n_points = n_points
        self.encoder = _encoder()
        self.to_latent = nn.Linear(512, latent)
        self.decoder = _decoder(latent, n_points)

    def encode(self, x):
        return self.to_latent(self.encoder(x.transpose(1, 2)).max(dim=2)[0])

    def decode(self, z):
        return self.decoder(z).view(-1, self.n_points, 3)

    def forward(self, x):
        return self.decode(self.encode(x))


class PointNetVAE(nn.Module):
    def __init__(self, latent=128, n_points=1024):
        super().__init__()
        self.n_points, self.latent = n_points, latent
        self.encoder = _encoder()
        self.fc_mu = nn.Linear(512, latent)
        self.fc_logvar = nn.Linear(512, latent)
        self.decoder = _decoder(latent, n_points)

    def encode(self, x):
        h = self.encoder(x.transpose(1, 2)).max(dim=2)[0]
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.decoder(z).view(-1, self.n_points, 3)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def kl_div(mu, logvar):
    return (-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean()
