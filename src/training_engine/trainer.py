
from ultralytics import YOLO
import yaml
from src.core.logger import get_logger

class Trainer:
    def __init__(self,cfg_path):
        self.log=get_logger("Trainer")
        with open(cfg_path) as f:
            self.cfg=yaml.safe_load(f)

    def show_config(self):
        for k,v in self.cfg.items():
            print(k,":",v)

    def train(self):
        self.log.info("Starting training")
        self.show_config()

        model=YOLO(self.cfg["model"])

        results=model.train(
            data="configs/dataset.yaml",
            epochs=self.cfg["epochs"],
            batch=self.cfg["batch"],
            imgsz=self.cfg["imgsz"],
            project=self.cfg["project"],
            name=self.cfg["name"],
            optimizer=self.cfg["optimizer"],
            lr0=self.cfg["lr0"],
            patience=self.cfg["patience"],
            workers=self.cfg["workers"]
        )

        self.log.info("Training completed")
        return results
