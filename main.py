"""Hydra entry point (used by launcher.sh / srun_job.sh).

    python main.py                                        # configs/config_base.yaml
    python main.py --config-name=config_debug             # another yaml of configs/
    python main.py type_problem=QUBO dim=128 type_instance=0 adv=ties seed=3   # overrides

Writes in cfg.savedir (= results/<job>/): setter_conf.yaml (full resolved config), curve.csv, final_scores.csv,
summary.yaml (see utils/result_logger.py) and optionally the legacy txt file of main_rl_eda.py.
"""
import os
import socket
import subprocess
import sys
import warnings

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, open_dict

from experiment import DEFAULTS, SCORE_DIRECTION, run_experiment
from utils.result_logger import CurveLogger

warnings.filterwarnings("ignore")


@hydra.main(version_base=None, config_path="configs", config_name="config_base")
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, True)
    with open_dict(cfg):
        cfg.launch_command = sys.argv[0] + " " + subprocess.list2cmdline(sys.argv[1:])
        cfg.hostname = socket.gethostname()

    if cfg.load_params_from is not None:
        # re-run a saved configuration: base yaml < saved setter_conf.yaml < command line
        overridden = {o.split("=")[0].lstrip("+~") for o in HydraConfig.get().overrides.task}
        cfg_saved = OmegaConf.load(cfg.load_params_from)
        keep = {"job", "output", "savedir", "prefix_savedir", "ref_dir", "tmp_dir", "instances_dir",
                "launch_command", "hostname", "load_params_from", "resolved"}
        with open_dict(cfg):
            for k, v in cfg_saved.items():
                if k not in keep and k not in overridden:
                    cfg[k] = v

    with open_dict(cfg):
        if cfg.device == "auto":
            cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if cfg.log_every % cfg.lambda_ != 0:
        raise ValueError("log_every (%d) must be a multiple of lambda_ (%d)" % (cfg.log_every, cfg.lambda_))
    if cfg.type_problem not in SCORE_DIRECTION:
        raise ValueError("type_problem must be one of %s" % list(SCORE_DIRECTION))

    savedir = os.path.expanduser(cfg.savedir)
    os.makedirs(savedir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(savedir, "setter_conf.yaml"))
    print(OmegaConf.to_yaml(cfg))

    params = {k: cfg[k] for k in DEFAULTS if k in cfg}
    logger = CurveLogger(savedir, cfg.nb_instances_test, cfg.nb_restarts, SCORE_DIRECTION[cfg.type_problem])
    name_file = os.path.join(savedir, "legacy_results.txt") if cfg.write_txt else None

    scores, resolved = run_experiment(cfg.type_problem, cfg.dim, cfg.type_instance, name_file=name_file,
                                      logger=logger, log_every=cfg.log_every, **params)

    summary = logger.close(scores, extra=dict(resolved=resolved))
    # keep the architecture actually used in setter_conf.yaml
    with open_dict(cfg):
        cfg.resolved = resolved
    OmegaConf.save(cfg, os.path.join(savedir, "setter_conf.yaml"))

    print("final scores:", np.round(scores, 6))
    print("mean %.6g  std %.6g  (%s, %.1fs) -> %s" % (summary["mean"], summary["std"], summary["direction"],
                                                      summary["runtime_s"], savedir))


if __name__ == "__main__":
    main()
