import argparse
import sys
import os

# TODO: find a better way for this?
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import hydra
import json
import numpy as np
import pprint
import time
import torch
import wandb
import yaml
from easydict import EasyDict
from hydra.utils import get_original_cwd, to_absolute_path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from transformers import AutoModel, pipeline, AutoTokenizer, logging
from pathlib import Path

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
from libero.libero.utils.time_utils import Timer
from libero.libero.utils.video_utils import VideoWriter
from libero.lifelong.algos import *
from libero.lifelong.datasets import get_dataset, SequenceVLDataset, GroupedTaskDataset
from libero.lifelong.metric import (
    evaluate_loss,
    evaluate_success,
    raw_obs_to_tensor_obs,
)
from libero.lifelong.utils import (
    control_seed,
    safe_device,
    torch_load_model,
    NpEncoder,
    compute_flops,
)

from libero.lifelong.main import get_task_embs

import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.tensor_utils as TensorUtils

import time

# hanyou: additional imports from vla folder
from utils.model_utils import load_qwen_vlm
from vlaos.models import ActionOnlyVLA, IntegratedVLA, HierarchicalVLA
# from vlaos.datasets import get_continuous_vla_dataset_and_collator

benchmark_map = {
    "libero_10": "LIBERO_10",
    "libero_spatial": "LIBERO_SPATIAL",
    "libero_object": "LIBERO_OBJECT",
    "libero_goal": "LIBERO_GOAL",
}

algo_map = {
    "base": "Sequential",
    "er": "ER",
    "ewc": "EWC",
    "packnet": "PackNet",
    "multitask": "Multitask",
}

policy_map = {
    "bc_rnn_policy": "BCRNNPolicy",
    "bc_transformer_policy": "BCTransformerPolicy",
    "bc_vilt_policy": "BCViLTPolicy",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation Script")
    parser.add_argument("--experiment_dir", type=str, default="experiments")
    # for which task suite
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        choices=["libero_10", "libero_spatial", "libero_object", "libero_goal"],
    )
    parser.add_argument("--task_id", type=int, required=True)
    # method detail
    parser.add_argument(
        "--algo",
        type=str,
        # required=True,
        choices=["base", "er", "ewc", "packnet", "multitask"],
    )
    parser.add_argument(
        "--policy",
        type=str,
        # required=True,
        choices=["bc_rnn_policy", "bc_transformer_policy", "bc_vilt_policy", "vla"],
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ep", type=int)
    parser.add_argument("--load_task", type=int)
    parser.add_argument("--device_id", type=int)
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--config", type=str)
    # parser.add_argument('--save_dir',  type=str, required=True)
    args = parser.parse_args()
    args.device_id = "cuda:" + str(args.device_id)
    args.save_dir = f"{args.experiment_dir}_saved"


    return args


def main():

    args = parse_args()
    cfg = OmegaConf.load(args.config)

    cfg.device = args.device_id
    # safe_device function create a network and move it to cuda device
    # replace it with vla model architecture
    # TODO: vla cfg is different from libero cfg, need to change it
    
    # hanyou: ablation study comments from here
    # run_root_dir = "runs"
    # # run_id to be pasted
    # run_id = "qwen25-dinosiglip-224px+0_5b+stage-finetune+x42"
    # os.makedirs(run_dir := (Path(run_root_dir) / run_id), exist_ok=True)
    # vlm, image_transform, tokenizer = load_qwen_vlm(
    #     model_id=cfg.vla.vlm.model_id,
    #     vision_backbone_id=cfg.vla.vlm.vision_backbone_id,
    #     image_resize_strategy=cfg.vla.vlm.image_resize_strategy,
    #     default_image_size=cfg.vla.vlm.default_image_size,
    #     image_sequence_len=(cfg.data.image_window_size if not cfg.data.use_wrist_image else cfg.data.image_window_size * 2) if cfg.data.given_camera_views is None else len(cfg.data.given_camera_views) * cfg.data.image_window_size,
    #     llm_backbone_id=cfg.vla.vlm.llm_backbone_id,
    #     inference_mode=False,
    #     stage=cfg.training.stage,
    #     pretrained_checkpoint=cfg.vla.vlm.pretrained_checkpoint,
    #     run_dir=run_dir,
    #     load_pretrained_weights_from_hf=False,
    # )
    # vla = IntegratedVLA(cfg.vla, vlm, training_algo=cfg.training.training_algo, skewed_timesteps=cfg.training.skewed_timesteps)
    # if "visual_planning" in cfg.vla.planning_heads:
    #     visual_tokenizer = vla.visual_planning_tokenizer
    # # load weight of vla and to device
    # vla.load_from_checkpoint(pretrained_checkpoint=cfg.vla.checkpoint)

    # if not hasattr(cfg.data, "task_order_index"):
    #     cfg.data.task_order_index = 0

    # get the benchmark the task belongs to
    benchmark = get_benchmark(args.benchmark)(cfg.data.task_order_index)
    descriptions = [benchmark.get_task(i).language for i in range(10)]
    task_embs = get_task_embs(cfg, descriptions)
    benchmark.set_task_embs(task_embs)

    task = benchmark.get_task(args.task_id)

    ### ======================= start evaluation ============================

    # # 1. evaluate dataset loss
    # try:
    #     vla_dataset, collator = get_continuous_vla_dataset_and_collator(
    #     cfg.data.root_dir,
    #     cfg.data.data_mix,
    #     image_transform=image_transform,
    #     tokenizer=tokenizer,
    #     prompt_builder_fn=vlm.llm_backbone.prompt_builder_fn,
    #     default_image_resolution=vlm.vision_backbone.default_image_resolution,
    #     shuffle_buffer_size=cfg.data.shuffle_buffer_size,
    #     image_aug=cfg.data.image_aug,    # boolen
    #     future_action_window_size=cfg.data.future_action_window_size,
    #     image_window_size=cfg.data.image_window_size,
    #     use_wrist_image=cfg.data.use_wrist_image,  # will double the sequence length
    #     use_proprio=cfg.data.use_proprio,
    #     planning_mode=cfg.vla.planning_heads,
    #     visual_tokenizer=visual_tokenizer,
    #     goal_image_step=cfg.data.goal_image_step,
    #     given_camera_views=cfg.data.given_camera_views,
    #     load_depth=cfg.data.load_depth,
    #     sample_fraction=1.0 if "sample_fraction" not in cfg.data else cfg.data.sample_fraction,
    # )
    # except:
    #     print(
    #         f"[error] failed to load task {args.task_id} name {benchmark.get_task_names()[args.task_id]}"
    #     )
    #     sys.exit(0)

    # # hanyou:
    # vla.eval()
    
    # # inheritate from training codes
    # dataloader = DataLoader(
    #         vla_dataset,
    #         batch_size=self.per_device_batch_size,
    #         sampler=None,
    #         collate_fn=collator,
    #         num_workers=0,
    #         worker_init_fn=self.worker_init_fn,
    #     )
    # for batch in dataloader:
    #     with torch.autocast(
    #         "cuda",
    #         dtype=self.mixed_precision_dtype,
    #         enabled=self.enable_mixed_precision_training,
    #     ):
    #         predicted_actions, planning_losses, action_loss = vla(batch)

    test_loss = 0

    # 2. evaluate success rate
    save_folder = os.path.join(
        args.save_dir,
        f"{args.benchmark}_{args.algo}_{args.policy}_{args.seed}_load{args.load_task}_on{args.task_id}.stats",
    )

    video_folder = os.path.join(
        args.save_dir,
        f"{args.benchmark}_{args.algo}_{args.policy}_{args.seed}_load{args.load_task}_on{args.task_id}_videos",
    )
    print("hanyou: check--------------------------------------------------------")
    print(video_folder, args.save_videos, cfg.bddl_folder, task.problem_folder, task.bddl_file)
    with Timer() as t, VideoWriter(video_folder, args.save_videos) as video_writer:
        env_args = {
            "bddl_file_name": os.path.join(
                cfg.bddl_folder, task.problem_folder, task.bddl_file
            ),
            "camera_heights": cfg.data.img_h,
            "camera_widths": cfg.data.img_w,
        }

        env_num = 20
        env = SubprocVectorEnv(
            [lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)]
        )
        # env.reset()
        # env.seed(cfg.seed)


    #  hanyou: ablation study comments second part starts here
    #     # hanyou:
    #     vla.reset()

    #     init_states_path = os.path.join(
    #         cfg.init_states_folder, task.problem_folder, task.init_states_file
    #     )
    #     init_states = torch.load(init_states_path)
    #     indices = np.arange(env_num) % init_states.shape[0]
    #     init_states_ = init_states[indices]

    #     dones = [False] * env_num
    #     steps = 0
    #     obs = env.set_init_state(init_states_)
    #     task_emb = benchmark.get_task_emb(args.task_id)

    #     num_success = 0
    #     for _ in range(5):  # simulate the physics without any actions
    #         env.step(np.zeros((env_num, 7)))

    #     with torch.no_grad():
    #         while steps < cfg.eval.max_steps:
    #             steps += 1

    #             data = raw_obs_to_tensor_obs(obs, task_emb, cfg)
    #             actions = vla(data)
    #             obs, reward, done, info = env.step(actions)
    #             video_writer.append_vector_obs(
    #                 obs, dones, camera_name="agentview_image"
    #             )

    #             # check whether succeed
    #             for k in range(env_num):
    #                 dones[k] = dones[k] or done[k]
    #             if all(dones):
    #                 break

    #         for k in range(env_num):
    #             num_success += int(dones[k])

    #     success_rate = num_success / env_num
    #     env.close()

    #     eval_stats = {
    #         "loss": test_loss,
    #         "success_rate": success_rate,
    #     }

    #     os.system(f"mkdir -p {args.save_dir}")
    #     torch.save(eval_stats, save_folder)
    # print(
    #     f"[info] finish for ckpt at {Path(run_root_dir) / run_id} in {t.get_elapsed_time()} sec for rollouts"
    # )
    # print(f"Results are saved at {save_folder}")
    # print(test_loss, success_rate)


if __name__ == "__main__":
    main()
