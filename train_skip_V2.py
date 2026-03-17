from argparse import ArgumentParser
from omegaconf import OmegaConf

from HYPIR.trainer.sd2_skip_V2 import SD2TrainerSkipV2


parser = ArgumentParser()
parser.add_argument("--config", type=str, required=True)
args = parser.parse_args()
config = OmegaConf.load(args.config)
if config.base_model_type == "sd2":
    trainer = SD2TrainerSkipV2(config)
    trainer.run()
else:
    raise ValueError(f"Unsupported model type: {config.base_model_type}")
