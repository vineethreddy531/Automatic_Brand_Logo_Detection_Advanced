
import yaml, os

class ConfigLoader:
    def __init__(self):
        self.cfg={}

    def load(self,path):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path) as f:
            data=yaml.safe_load(f)
        self.cfg.update(data)
        return data

    def get(self,key,default=None):
        return self.cfg.get(key,default)

    def show(self):
        for k,v in self.cfg.items():
            print(f"{k}: {v}")
