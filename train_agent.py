# Vendored from tamarind-tools-helm-gpt @ b6bf37ad3a (MIT; charlesxu90/helm-gpt a145be297a plus Tamarind additions): train_agent.py
import copy
import os
import argparse
import logging
import json
from pathlib import Path
import torch
from agent.agent_trainer import AgentTrainer
from model.model import load_gpt_model
from utils.dataset import HelmDictionary

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)


def load_pretrain_model(model_path, device='cuda'):
    logger.info("Loading pretrained model")
    model_def = Path(model_path).with_suffix('.json')
    logger.info(f"Loading prior & agent to device {device}")
    try:
        return load_gpt_model(model_def, model_path, device, copy_to_cpu=False)
    except:
        raise Exception(f"Device '{device}' or model path '{model_path}' not found")


DESCRIPTOR_RANGE_TASKS = {'logp', 'mw', 'tpsa'}
DESCRIPTOR_NORANGE_TASKS = {'qed', 'sa_score'}
BAKED_REGRESSORS = {'permeability', 'kras_kd', 'kras_ic50'}


def _resolve_score_config(task, score_fns_arg, score_weights_arg, target_min, target_max,
                          custom_script=None):
    """Return (score_fns, score_weights, score_fns_kwargs, score_type) from CLI inputs.

    Four dispatch branches:
      1) multi_objective — take score_fns / score_weights straight from the wrapper's
         --score_fns / --score_weights comma-lists; kwargs are empty (multi-obj uses
         each descriptor's default target range).
      2) descriptor with target range (logp/mw/tpsa) — single-fn list, kwargs carries
         target_min/target_max.
      3) baked regressor (permeability/kras_kd/kras_ic50) or kwarg-free descriptor
         (qed/sa_score) — single-fn list, no kwargs.
      4) custom — single-fn list ['custom'], kwargs carries script_path so
         CustomScore loads the user's score(helm_strings) at __init__.

    kras_perm kept for backward compat with the upstream CLI shape.
    """
    score_type = 'weight'
    score_fns_kwargs = {}

    if task == 'custom':
        if not custom_script:
            raise ValueError("task=custom requires --custom_script pointing to a .py file "
                             "exposing score(helm_strings: list[str]) -> list[float]")
        score_fns_kwargs = {'custom': {'script_path': custom_script}}
        return ['custom'], [1.], score_fns_kwargs, score_type

    if task == 'multi_objective':
        if not score_fns_arg:
            raise ValueError("task=multi_objective requires --score_fns comma-list")
        score_fns = [f.strip() for f in score_fns_arg.split(',') if f.strip()]
        if score_weights_arg:
            score_weights = [float(w) for w in score_weights_arg.split(',')]
        else:
            score_weights = [1.] * len(score_fns)
        if len(score_weights) != len(score_fns):
            raise ValueError(f"--score_weights length {len(score_weights)} != --score_fns length {len(score_fns)}")
        return score_fns, score_weights, score_fns_kwargs, score_type

    if task in DESCRIPTOR_RANGE_TASKS:
        if target_min is None or target_max is None:
            raise ValueError(f"task={task} requires --target_min and --target_max")
        if target_min >= target_max:
            raise ValueError(f"--target_min ({target_min}) must be < --target_max ({target_max})")
        score_fns_kwargs = {task: {'target_min': target_min, 'target_max': target_max}}
        return [task], [1.], score_fns_kwargs, score_type

    if task in DESCRIPTOR_NORANGE_TASKS or task in BAKED_REGRESSORS:
        return [task], [1.], score_fns_kwargs, score_type

    if task == 'kras_perm':  # upstream backward compat
        return ['permeability', 'kras_kd'], [1., 1.], score_fns_kwargs, 'sum'

    raise ValueError(
        f"unknown task '{task}'. Expected one of: "
        f"{sorted(BAKED_REGRESSORS | DESCRIPTOR_RANGE_TASKS | DESCRIPTOR_NORANGE_TASKS)}, "
        f"multi_objective, or custom"
    )


def train_agent(prior_path, agent_path, output_dir, device='cuda', task='permeability', lr=1e-4, batch_size=64,
                n_steps=3000, sigma=60, save_per_n_steps=100, max_len=140, loss_type='reinvent', alpha=0.5,
                use_amp=True, score_fns_arg=None, score_weights_arg=None,
                target_min=None, target_max=None, custom_script=None):
    sd = HelmDictionary()
    n_characters = sd.get_char_num()

    if not os.path.exists(prior_path):
        raise Exception(f"prior model doesn't exist in path {prior_path}")

    prior = load_pretrain_model(prior_path, device)
    agent = load_pretrain_model(agent_path, device) if agent_path else copy.deepcopy(prior)

    logger.info(f"Start training agent! Results will be saved to folder {output_dir}")

    score_fns, score_weights, score_fns_kwargs, score_type = _resolve_score_config(
        task, score_fns_arg, score_weights_arg, target_min, target_max, custom_script
    )
    logger.info(f"Reward config: fns={score_fns} weights={score_weights} kwargs={score_fns_kwargs} type={score_type}")

    trainer = AgentTrainer(prior_model=prior, agent_model=agent, save_dir=output_dir,
                           device=device, learning_rate=lr, batch_size=batch_size, n_steps=n_steps,
                           sigma=sigma, score_type=score_type, max_seq_len=max_len,
                           score_fns=score_fns, score_weights=score_weights,
                           score_fns_kwargs=score_fns_kwargs,
                           save_per_n_steps=save_per_n_steps, loss_type=loss_type, alpha=alpha,
                           use_amp=use_amp)
    trainer.train()


def main(args):
    logger.info(f'device: {args.device}, totally {torch.cuda.device_count()} GPUs, '
                f'{torch.cuda.get_device_properties(0).total_memory // 1024 ** 3} GB per one')
    logger.info('Training gpt agent started!')

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    with open(os.path.join(args.output_dir, 'commandline_args.json'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)

    prior_path = None if not args.prior else args.prior

    train_agent(prior_path, args.agent, output_dir=args.output_dir, task=args.task,
                device=args.device, lr=args.lr, batch_size=args.batch_size, n_steps=args.n_steps,
                sigma=args.sigma, save_per_n_steps=args.save_per_n_steps, max_len=args.max_len,
                loss_type=args.loss_type, alpha=args.alpha, use_amp=not(args.no_amp),
                score_fns_arg=args.score_fns, score_weights_arg=args.score_weights,
                target_min=args.target_min, target_max=args.target_max,
                custom_script=args.custom_script)
    logger.info(f"Training agent finished! Results saved to folder {args.output_dir}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior', '-p', type=str, help='Path to prior checkpoint (.pt)')
    parser.add_argument('--output_dir', '-d', type=str, help='Output directory')

    optional = parser.add_argument_group('Optional')
    parser.add_argument('--agent', '-a', type=str, default=None, help='Path to agent checkpoint, prior by default')
    optional.add_argument('--task', default='permeability', type=str,
                          help="Reward objective: baked regressor (permeability|kras_kd|kras_ic50), "
                               "rdkit descriptor (qed|logp|mw|tpsa|sa_score), multi_objective "
                               "(paired with --score_fns/--score_weights), or custom (paired with "
                               "--custom_script). Default=permeability.")
    optional.add_argument('--score_fns', default=None, type=str,
                          help="Multi-objective only: comma-list of reward names, e.g. 'permeability,qed'")
    optional.add_argument('--score_weights', default=None, type=str,
                          help="Multi-objective only: comma-list of float weights aligned with --score_fns")
    optional.add_argument('--target_min', default=None, type=float,
                          help="Target-range descriptor (logp|mw|tpsa) lower bound")
    optional.add_argument('--target_max', default=None, type=float,
                          help="Target-range descriptor (logp|mw|tpsa) upper bound")
    optional.add_argument('--custom_script', default=None, type=str,
                          help="task=custom only: path to a .py file exposing "
                               "score(helm_strings: list[str]) -> list[float]")
    optional.add_argument('--batch_size', type=int, default=64, help='Batch size (default is 64)')
    optional.add_argument('--n_steps', type=int, default=3000, help='Number of training steps (default is 3000)')
    optional.add_argument('--sigma', type=int, default=60,
                          help='Sigma value used to calculate augmented likelihood (default is 60)')
    optional.add_argument('--device', default='cuda', type=str, help='Use cuda or cpu, default=cuda')
    optional.add_argument('--lr', default=1e-4, type=float, help='Learning rate, default=1e-4')
    optional.add_argument('--save_per_n_steps', default=100, type=int,
                          help='Save checkpoint every n steps, default=100')
    optional.add_argument('--max_len', default=140, type=int, help='Max sequence length, default=140')
    optional.add_argument('--loss_type', default='reinvent_cpl', type=str, help='Loss type: reinvent, cpl or reinvent_cpl, default=reinvent_cpl')
    optional.add_argument('--alpha', default=1.0, type=float, help='Alpha value for cpl loss, default=1.0')
    optional.add_argument('--no_amp', action='store_true', help='Use automatic mixed precision, default=False')

    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()
    main(args)
