import time
from racecar_gym.env import RaceEnv
import numpy as np
from gymnasium import ObservationWrapper
import gymnasium as gym
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from gymnasium.wrappers import ResizeObservation
from stable_baselines3 import PPO


# -----------------------------
# Configuration
# -----------------------------
SCENARIO = 'austria_competition'
TOTAL_TIMESTEPS = 1_000_000
STACK_FRAMES = 8
IMG_SIZE = (84, 84)
EVAL_FREQ = 5_000
DEVICE = "cuda"


# -----------------------------
# CHW → HWC Wrapper
# -----------------------------
class CHWtoHWC(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        C, H, W = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(H, W, C),
            dtype=np.uint8
        )

    def observation(self, obs):
        return np.transpose(obs, (1, 2, 0))


class GrayscaleWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        H, W = env.observation_space.shape[:2]
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(H, W, 1),
            dtype=np.uint8
        )

    def observation(self, obs):
        gray = np.dot(obs[..., :3], [0.2989, 0.5870, 0.1140])
        return gray[..., None].astype(np.uint8)


def make_env():
    env = RaceEnv(
        scenario=SCENARIO,
        render_mode='rgb_array_birds_eye',
        reset_when_collision=True
    )
    #env = DiscreteActionWrapper(env)
    env = Monitor(env)
    env = CHWtoHWC(env)
    env = ResizeObservation(env, shape=IMG_SIZE)  # 先 resize
    env = GrayscaleWrapper(env)
    return env


env = DummyVecEnv([make_env])
env = VecFrameStack(env, n_stack=STACK_FRAMES)

eval_env = DummyVecEnv([make_env])
eval_env = VecFrameStack(eval_env, n_stack=STACK_FRAMES)

print("Final observation space =", eval_env.observation_space.shape)
print("Action space (discrete):", env.action_space)


def linear_schedule(progress_remaining):
    initial_lr = 3e-4
    final_lr = 1e-5
    return final_lr + progress_remaining * (initial_lr - final_lr)



class SaveEveryNEpisodesCallback(BaseCallback):
    def __init__(self, save_freq_episodes, save_path, name_prefix="model", verbose=1):
        super().__init__(verbose)
        self.save_freq_episodes = save_freq_episodes
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.episode_counter = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_counter += 1
                if self.episode_counter % self.save_freq_episodes == 0:
                    path = f"{self.save_path}/{self.name_prefix}_{self.episode_counter}_episodes"
                    self.model.save(path)
                    print(f"Saved model to {path}")
        return True


save_every_50_episodes = SaveEveryNEpisodesCallback(
    save_freq_episodes=100,
    save_path="./checkpoints/aus",
    name_prefix="tqc_aus_racecar_episode"
)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./logs/best_model_tqc/aus",
    log_path="./logs/best_model_tqc/aus",
    eval_freq=EVAL_FREQ,
    deterministic=True,
    render=False
)

# -----------------------------
# Create TQC model
# -----------------------------

model = TQC(
    policy="CnnPolicy",
    env=env,
    device=DEVICE,
    learning_rate=0.0003,
    # learning_rate=linear_schedule,
    batch_size=32,     
    buffer_size=50_000,

    train_freq=1,
    gradient_steps=1,

    target_entropy="auto",

    gamma=0.99,
    top_quantiles_to_drop_per_net=1,
    verbose=2,
    tensorboard_log="./tqc_racecar_tensorboard"
)


# -----------------------------
# Train
# -----------------------------
model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=[save_every_50_episodes, eval_callback]
)

model.save("tqc_racecar_final")


# -----------------------------
# Optional evaluation
# -----------------------------
def evaluate(model_path="tqc_racecar_final", max_steps=500):
    eval_env_local = DummyVecEnv([make_env])
    eval_env_local = VecFrameStack(eval_env_local, n_stack=STACK_FRAMES)

    model = TQC.load(model_path, env=eval_env_local)

    obs, _ = eval_env_local.reset()
    step = 0
    while step < max_steps:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = eval_env_local.step(action)
        eval_env_local.render()
        time.sleep(0.01)
        step += 1
        if done[0] or truncated[0]:
            obs, _ = eval_env_local.reset()

evaluate()
