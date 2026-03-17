from argparse import ArgumentParser

from omegaconf import OmegaConf

from HYPIR.trainer.sd2_MS_V5 import SD2TrainerMSV5


parser = ArgumentParser()
parser.add_argument("--config", type=str, required=True)
args = parser.parse_args()
config = OmegaConf.load(args.config)

if config.base_model_type == "sd2":
    trainer = SD2TrainerMSV5(config)
    trainer.run()
else:
    raise ValueError(f"Unsupported model type: {config.base_model_type}")
