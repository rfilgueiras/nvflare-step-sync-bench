import argparse
import os
import sys
import time

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe.sim_env import SimEnv
from of3_model import OF3ServerModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--mode', choices=['A', 'B'], required=True)
    p.add_argument(
        '--runner-yaml',
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runner.yml'),
    )
    p.add_argument('--n', type=int, default=5)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--precision', default='bf16-mixed')
    p.add_argument('--out', required=True)
    p.add_argument('--ws', required=True)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = OF3ServerModel(runner_yaml=args.runner_yaml)

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'of3_bench_client.py')
    t0 = time.monotonic()
    recipe = FedAvgRecipe(
        name=args.name,
        min_clients=2,
        num_rounds=args.rounds,
        model=model,
        train_script=script,
        train_args=(
            f'--mode {args.mode} --runner-yaml {args.runner_yaml} '
            f'--n {args.n} --rounds {args.rounds} --workers {args.workers} '
            f'--precision {args.precision} --out {args.out}'
        ),
        launch_external_process=True,
        command=f'{sys.executable} -u',
        shutdown_timeout=60.0,
    )
    recipe.execute(env=SimEnv(num_clients=2, num_threads=2, gpu_config=args.gpus or None, workspace_root=args.ws))
    wall = time.monotonic() - t0
    open(f'{args.out}/job_wall_s', 'w').write(f'{wall:.2f}\n')
    print(f'{args.name} done in {wall:.2f}s', flush=True)


if __name__ == '__main__':
    main()
