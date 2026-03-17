from argparse import ArgumentParser

from omegaconf import OmegaConf

from HYPIR.trainer.sd2_skip_v4 import SD2TrainerSkipV4


parser = ArgumentParser()
parser.add_argument("--config", type=str, required=True)
args = parser.parse_args()
config = OmegaConf.load(args.config)

if config.base_model_type == "sd2":
    trainer = SD2TrainerSkipV4(config)
    trainer.run()
else:
    raise ValueError(f"Unsupported model type: {config.base_model_type}")
