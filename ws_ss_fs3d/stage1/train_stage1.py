"""Wrapper entry point that registers ScanNet20FoldBaseDataset before running Pointcept train."""

import sys

sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")
sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/GFS-VL/pointcept/models/PLA")

import ws_ss_fs3d.stage1.scannet20_fold_dataset  # noqa: F401, registers ScanNet20FoldBaseDataset
import ws_ss_fs3d.stage1.s3dis_fold_dataset  # noqa: F401, registers S3DISFoldBaseDataset
from pointcept.engines.defaults import default_argument_parser, default_config_parser, default_setup
from pointcept.engines.train import TRAINERS
from pointcept.engines.launch import launch


def main_worker(cfg):
    # Ensure child DDP workers also register the custom dataset
    import ws_ss_fs3d.stage1.scannet20_fold_dataset  # noqa: F401
    import ws_ss_fs3d.stage1.s3dis_fold_dataset  # noqa: F401
    cfg = default_setup(cfg)
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    trainer.train()


def main():
    args = default_argument_parser().parse_args()
    cfg = default_config_parser(args.config_file, args.options)
    launch(
        main_worker,
        num_gpus_per_machine=args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        cfg=(cfg,),
    )


if __name__ == "__main__":
    main()
