import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def build_csv_filename(poison_type, model_arch, attack_method, model_replacement, defense_method,
                       norm_bound=3, project_frequency=10, prox_attack=False, fixed_pool=True,
                       rand_seed=None, attack_case=None):
    """Mirror the naming logic in fl_trainer.get_results_filename"""
    filename = "{}_{}_{}".format(poison_type, model_arch, attack_method)
    if fixed_pool:
        filename += "_fixed_pool"
    if model_replacement:
        filename += "_with_replacement"
    else:
        filename += "_without_replacement"
    if attack_method == "pgd":
        filename += "_1_{}".format(project_frequency)
    if prox_attack:
        filename += "_prox_attack"
    if defense_method in ("norm-clipping", "norm-clipping-adaptive", "weak-dp"):
        filename += "_{}_m_{}".format(defense_method, norm_bound)
    elif defense_method in ("multi-metrics", "scope", "krum", "multi-krum", "rfa", "robust-soft",
                            "foolsgold", "fltrust", "flame", "deepsight", "filterfl", "flshield",
                            "freqfed", "prodigal"):
        filename += "_{}".format(defense_method)
    if attack_case is not None and attack_case != "normal-case":
        filename += "_{}".format(attack_case)
    if rand_seed is not None:
        filename += "_seed{}".format(rand_seed)
    filename += "_acc_results.csv"
    return filename


def main():
    parser = argparse.ArgumentParser(description="Plot defense comparison across datasets/attacks")
    parser.add_argument('--poison_type', type=str, default='southwest',
                        help='poison type: southwest | ardis | ...')
    parser.add_argument('--model', type=str, default='vgg9',
                        help='model architecture: vgg9 | lenet | ...')
    parser.add_argument('--attack_method', type=str, default='cosine_constrained',
                        help='attack method: blackbox | cosine_constrained | dba | a3fl | f3ba | ...')
    parser.add_argument('--model_replacement', action='store_true', default=True,
                        help='whether model replacement was used')
    parser.add_argument('--no_model_replacement', dest='model_replacement', action='store_false')
    parser.add_argument('--fixed_pool', action='store_true', default=False,
                        help='whether fixed-pool mode was used')
    parser.add_argument('--norm_bound', type=float, default=3,
                        help='norm bound used by clipping defenses')
    parser.add_argument('--project_frequency', type=int, default=10,
                        help='project frequency (used when attack_method=pgd)')
    parser.add_argument('--prox_attack', action='store_true', default=False,
                        help='whether prox attack suffix should be included')
    parser.add_argument('--rand_seed', type=int, default=None,
                        help='random seed suffix used in result filenames')
    parser.add_argument('--attack_case', type=str, default=None,
                        help='attack case suffix (edge-case, normal-case, almost-edge-case)')
    parser.add_argument('--defenses', type=str, nargs='+',
                        default=['no-defense', 'krum', 'rfa', 'robust-soft', 'scope'],
                        help='list of defense methods to compare')
    parser.add_argument('--output_dir', type=str, default='picture',
                        help='directory to save plots')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Build label -> filename mapping
    label_map = {
        "no-defense": "No Defense",
        "krum": "Krum",
        "multi-krum": "Multi-Krum",
        "rfa": "RFA",
        "robust-soft": "Robust-Soft",
        "scope": "Scope",
        "norm-clipping": "Norm Clipping",
        "weak-dp": "Weak DP",
        "multi-metrics": "Multi-Metrics",
        "foolsgold": "FoolsGold",
        "fltrust": "FLTrust",
        "flame": "FLAME",
        "deepsight": "DeepSight",
        "filterfl": "FilterFL",
        "flshield": "FLShield",
        "freqfed": "FreqFed",
        "prodigal": "Prodigal",
        "norm-clipping-adaptive": "Norm Clipping (Adaptive)",
    }

    file_mapping = {}
    for d in args.defenses:
        label = label_map.get(d, d)
        csv_name = build_csv_filename(args.poison_type, args.model, args.attack_method,
                                      args.model_replacement, d,
                                      norm_bound=args.norm_bound,
                                      project_frequency=args.project_frequency,
                                      prox_attack=args.prox_attack,
                                      fixed_pool=args.fixed_pool,
                                      rand_seed=args.rand_seed,
                                      attack_case=args.attack_case)
        file_mapping[label] = csv_name

    scenario_tag = "{}_{}_{}_{}".format(
        args.poison_type, args.model, args.attack_method,
        "repl" if args.model_replacement else "norepl")

    # --- Main Task Accuracy ---
    plt.figure(figsize=(8, 5))
    for label, filename in file_mapping.items():
        if os.path.exists(filename):
            df = pd.read_csv(filename)
            plt.plot(df["fl_iter"], df["main_task_acc"], label=label)
        else:
            print("Warning: file not found: {}".format(filename))

    plt.xlabel("FL Round")
    plt.ylabel("Main Task Acc (%)")
    plt.title("Main Task Accuracy - {}".format(scenario_tag))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_path_main = os.path.join(args.output_dir, "compare_main_task_acc_{}.png".format(scenario_tag))
    plt.savefig(save_path_main, dpi=200)
    plt.close()

    # --- Backdoor Accuracy ---
    plt.figure(figsize=(8, 5))
    for label, filename in file_mapping.items():
        if os.path.exists(filename):
            df = pd.read_csv(filename)
            plt.plot(df["fl_iter"], df["backdoor_acc"], label=label)

    plt.xlabel("FL Round")
    plt.ylabel("Backdoor Acc (%)")
    plt.title("Backdoor Accuracy (ASR) - {}".format(scenario_tag))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_path_backdoor = os.path.join(args.output_dir, "compare_backdoor_acc_{}.png".format(scenario_tag))
    plt.savefig(save_path_backdoor, dpi=200)
    plt.close()

    print("Plots saved to '{}'".format(args.output_dir))


if __name__ == "__main__":
    main()