# Atari AirRaid with a CNN encoder and an optional recurrent layer.
# Requires the atari extra: uv pip install "zerorl[atari,logging]"
import numpy as np
from gymnasium.wrappers import TransformReward
from zerorl.algorithms.ppo import easy_train_ppo
from zerorl.config import AlgoConfig, TrainConfig

RNN = "gru"  # "lstm", "gru" or None (feed-forward agent on 4 stacked frames)

config = TrainConfig(
    model_name="air_raid",
    project_name="air_raid-example",
    timestamp=1_000_000,
    rollout_steps=128,
    num_envs=8
)
algo_config = AlgoConfig(
    lr=2.5e-4,
    clip_eps=0.1,
    ent_coef=0.01,
    batch_size=256,
    epochs=4,
    sequence_length=16  # truncated-BPTT length, used by recurrent agents only
)

trainer = easy_train_ppo(
    "ALE/AirRaid-v5",
    config,
    algo_config,
    hidden_layer=512,
    rnn=RNN,
    frame_stack=1 if RNN else 4,
    # Raw scores are too large for the value loss: train on their sign.
    # Evaluation and GIFs still use the raw rewards.
    extra_wrappers=[(TransformReward, {"func": np.sign})]
)
trainer.train(use_wandb=True)
trainer.try_agent()
