from src.ppo_trainer import PPOHyperParams, PPOTrainer


def train() -> None:
    hp = PPOHyperParams()
    trainer = PPOTrainer(hp=hp)
    trainer.train()

if __name__ == "__main__":
    train()
