from src.ppo_trainer import PPOHyperParams, PPOTrainer


def train(render: bool = False, seed: int = 0) -> None:
    hp = PPOHyperParams()
    trainer = PPOTrainer(hp=hp, render=render, seed=seed)
    trainer.train()


if __name__ == "__main__":
    train(render=False, seed=0)
