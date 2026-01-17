
from src.training_engine.trainer import Trainer

def main():
    trainer=Trainer("configs/train.yaml")
    trainer.train()

if __name__=="__main__":
    main()
