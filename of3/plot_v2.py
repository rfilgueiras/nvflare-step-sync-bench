import argparse
import json
import os
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_of3_arm(d):
    sites = [json.load(open(f'{d}/site-{i}.json')) for i in (1, 2)]
    wall_path = f'{d}/job_wall_s'
    job_wall = float(open(wall_path).read()) if os.path.exists(wall_path) else max(s['wall_s'] for s in sites)
    loaders = [lt for s in sites for lt in s.get('loader_times', [])]
    train_steps = [st for s in sites for st in s.get('train_step_s', [])]
    vals = [vs for s in sites for vs in s.get('val_s', [])]
    return {
        'job_wall_s': job_wall,
        'rounds': [len(s.get('val_s', [])) for s in sites],
        'steps': [len(s.get('train_step_s', [])) for s in sites],
        'site_wall_s': [s['wall_s'] for s in sites],
        'per_round_s': [s['per_round_s'] for s in sites],
        'loader_times': [s.get('loader_times', []) for s in sites],
        'loader_mean_s': statistics.mean(loaders) if loaders else 0.0,
        'loader_total_per_site_s': sum(loaders) / 2,
        'train_step_mean_s': statistics.mean(train_steps) if train_steps else 0.0,
        'val_per_round_s': statistics.mean(vals) if vals else 0.0,
        'val_total_per_site_s': sum(vals) / 2,
        'max_rss_gb': [s['max_rss_mb'] / 1024 for s in sites],
        'gpu_max_alloc_mb': [s['gpu_max_alloc_mb'] for s in sites],
        'fits': [s['fits'] for s in sites],
    }


def plot_of3(arm_a_dir, arm_b_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    a = load_of3_arm(arm_a_dir)
    b = load_of3_arm(arm_b_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    ax = axes[0]
    labels = [
        f"Arm A\n(fit/round, {a['rounds'][0]} rds)",
        f"Arm B\n(step+#5813, {b['rounds'][0]} rds)",
    ]
    per_rd = [statistics.mean(a['per_round_s']), statistics.mean(b['per_round_s'])]
    bars = ax.bar(labels, per_rd, color=['tab:red', 'tab:blue'])
    for bar, w in zip(bars, per_rd):
        ax.text(bar.get_x() + bar.get_width() / 2, w, f'{w:.1f}s', ha='center', va='bottom', fontsize=9)
    ax.set_title('Wall Time / Round (s)')
    ax.grid(axis='y', alpha=0.3)

    # 2. DataLoader startup total per site
    ax = axes[1]
    l_tot = [a['loader_total_per_site_s'], b['loader_total_per_site_s']]
    bars = ax.bar(labels, l_tot, color=['tab:red', 'tab:blue'])
    for bar, v in zip(bars, l_tot):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f'{v:.2f}s', ha='center', va='bottom', fontsize=9)
    ax.set_title('DataLoader Startup Total / Site (s)')
    ax.grid(axis='y', alpha=0.3)

    # 3. Peak host RSS
    ax = axes[2]
    rss = [statistics.mean(a['max_rss_gb']), statistics.mean(b['max_rss_gb'])]
    bars = ax.bar(labels, rss, color=['tab:red', 'tab:blue'])
    for bar, v in zip(bars, rss):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f'{v:.2f} GB', ha='center', va='bottom', fontsize=9)
    ax.set_title('Peak Host RSS / Site (GB)')
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(f'{out_dir}/of3_realistic.png', dpi=120)
    plt.close(fig)

    summary = {
        'A': a,
        'B': b,
        'speedup': a['job_wall_s'] / b['job_wall_s'] if b['job_wall_s'] else 0.0,
        'loader_saving_per_site_s': a['loader_total_per_site_s'] - b['loader_total_per_site_s'],
        'rss_saving_gb': statistics.mean(a['max_rss_gb']) - statistics.mean(b['max_rss_gb']),
    }
    json.dump(summary, open(f'{out_dir}/summary.json', 'w'), indent=2)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm-a')
    p.add_argument('--arm-b')
    p.add_argument('--out', required=True)
    p.add_argument('--synthetic', action='store_true')
    args = p.parse_args()

    if args.synthetic:
        tmp = f'{args.out}/_synth'
        for mode, wall, loaders, rss in [
            ('A', 950.0, [8.5] * 10, 16500.0),
            ('B', 620.0, [8.5], 11200.0),
        ]:
            d = f'{tmp}/{mode}'
            os.makedirs(d, exist_ok=True)
            open(f'{d}/job_wall_s', 'w').write(f'{wall}\n')
            for i in (1, 2):
                json.dump(
                    {
                        'site': f'site-{i}',
                        'mode': mode,
                        'wall_s': wall - 10,
                        'per_round_s': (wall - 10) / 10,
                        'fits': 10 if mode == 'A' else 1,
                        'loader_times': loaders,
                        'train_step_s': [3.0] * 50,
                        'val_s': [25.0] * 10,
                        'val_per_round_s': 25.0,
                        'max_rss_mb': rss,
                        'gpu_max_alloc_mb': 14200.0,
                    },
                    open(f'{d}/site-{i}.json', 'w'),
                )
        plot_of3(f'{tmp}/A', f'{tmp}/B', args.out)
    else:
        if not args.arm_a or not args.arm_b:
            p.error('--arm-a and --arm-b are required unless --synthetic is set')
        plot_of3(args.arm_a, args.arm_b, args.out)


if __name__ == '__main__':
    main()
