import numpy as np
import torch
import torch.nn as nn

class ActorNetSimple(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, N_frame: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(N_frame, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.linear = nn.Sequential(
            nn.Linear(16*(state_dim//8)**2, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, action_dim),
            nn.LayerNorm(action_dim),
            nn.Tanh()
        )

    def forward(self, state, brake_rate=0.015):
        # state = state.float() / 255.0
        h = self.conv(state)
        h = torch.flatten(h, start_dim=1)
        h = self.linear(h)

        h_clone = h.clone()
        # map to valid action space: {steer:[-1, 1], gas:[0, 1], brake:[0, 1]}
        h_clone[:, 0] = (h_clone[:, 0])
        h_clone[:, 1] = (h_clone[:, 1]+1) * 0.5 + 0.1
        h_clone[:, 2] = (h_clone[:, 2]+1) * brake_rate
        
        return h_clone
    
class CriticNetSimple(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, N_frame: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(N_frame, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.action_linear = nn.Sequential(
            nn.Linear(action_dim, 256),
            nn.LayerNorm(256),
            nn.ELU()
        )

        self.state_linear = nn.Sequential(
            nn.Linear(16*(state_dim//8)**2, 256),
            nn.LayerNorm(256),
            nn.ELU(),
        )

        self.concat_linear = nn.Sequential(
            nn.Linear(512, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, 1)
        )

    def forward(self, state, action):
        # extract the state features
        # state = state.float() / 255.0
        state_h = self.conv(state)
        state_h = torch.flatten(state_h, start_dim=1)

        state_h = self.state_linear(state_h)
        # action features
        action_h = self.action_linear(action)

        # concat
        h = self.concat_linear(torch.concat((state_h, action_h), dim=1))

        return h



class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, N_frame: int) -> None:
        super().__init__()

        # 卷積特徵提取
        self.conv = nn.Sequential(
            nn.Conv2d(N_frame, 32, kernel_size=5, stride=2, padding=2),  # [32, 48, 48]
            nn.BatchNorm2d(32),
            nn.Mish(),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),       # [64, 24, 24]
            nn.BatchNorm2d(64),
            nn.Mish(),
            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2),      # [128, 12, 12]
            nn.BatchNorm2d(128),
            nn.Mish(),
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2),     # [256, 6, 6]
            nn.BatchNorm2d(256),
            nn.Mish(),
            nn.Conv2d(256, 512, kernel_size=5, stride=2, padding=2),     # [512, 3, 3]
            nn.BatchNorm2d(512),
            nn.Mish(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),     # [512, 3, 3]
            nn.BatchNorm2d(512),
            nn.Mish(),
        )

        # Linear layers
        self.linear = nn.Sequential(
            nn.Linear(512*3*3, 256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.Linear(256, action_dim),
            nn.Tanh()
        )

    def forward(self, state, brake_rate=0.015):
        h = self.conv(state)
        h = torch.flatten(h, start_dim=1)
        h = self.linear(h)

        h_clone = h.clone()
        # map to valid action space: {steer:[-1, 1], gas:[0, 1], brake:[0, 1]}
        h_clone[:, 0] = (h_clone[:, 0])
        h_clone[:, 1] = (h_clone[:, 1]+1) * 0.5 + 0.1
        h_clone[:, 2] = (h_clone[:, 2]+1) * brake_rate
        
        return h_clone


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, N_frame: int):
        super().__init__()

        # shared conv encoder
        self.conv = nn.Sequential(
            nn.Conv2d(N_frame, 32, kernel_size=5, stride=2, padding=2),  # [32, 48, 48]
            nn.BatchNorm2d(32),
            nn.Mish(),
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),       # [64, 24, 24]
            nn.BatchNorm2d(64),
            nn.Mish(),
            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2),      # [128, 12, 12]
            nn.BatchNorm2d(128),
            nn.Mish(),
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=2),     # [256, 6, 6]
            nn.BatchNorm2d(256),
            nn.Mish(),
            nn.Conv2d(256, 512, kernel_size=5, stride=2, padding=2),     # [512, 3, 3]
            nn.BatchNorm2d(512),
            nn.Mish(),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),     # [512, 3, 3]
            nn.BatchNorm2d(512),
            nn.Mish(),
        )

        # state feature
        self.state_linear = nn.Sequential(
            nn.Linear(512*3*3, 256),
            nn.LayerNorm(256),
            nn.Mish(),
        )

        # action feature
        self.action_linear = nn.Sequential(
            nn.Linear(action_dim, 256),
            nn.LayerNorm(256),
            nn.Mish(),
        )

        # concat + final Q
        self.concat_linear = nn.Sequential(
            nn.Linear(512, 64),
            nn.LayerNorm(64),
            nn.Mish(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.Mish(),
            nn.Linear(64, 1)
        )

    def forward(self, state, action):
        # state features
        state_h = self.conv(state)
        state_h = torch.flatten(state_h, start_dim=1)
        state_h = self.state_linear(state_h)

        # action features
        action_h = self.action_linear(action)

        # concat + output
        h = self.concat_linear(torch.cat([state_h, action_h], dim=1))
        return h
