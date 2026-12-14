"""
eval_ood_and_decoding.py — close the R5#6 gap (OOD + search decoding)
=====================================================================
Evaluates ALREADY-TRAINED checkpoints under:
  (a) different decoding strategies: greedy, sampling (best-of-N),
      multistart-greedy (POMO-style best-of-starts);
  (b) out-of-distribution test sets: uniform (in-dist) vs clustered
      (gaussian-mixture, out-of-dist).


Usage (from project root, GPU pod):
    python eval_ood_and_decoding.py \
        --benchmark_dir outputs/canonical \
        --seeds 42 123 456 \
        --problems tsp:100 cvrp:100 \
        --out outputs/ood_decoding_results.csv

"""
import os
import csv
import glob
import json
import argparse
import time
 
import torch
 
 
# ── Distribution builders ───────────────────────────────────
def make_env(problem, size, distribution):
    """distribution: 'uniform' (in-dist) or 'cluster' (OOD).
 
    Clustered (OOD) instances use a Gaussian mixture with num_modes
    cluster centres and cdist controlling inter-cluster spread. These
    are the standard RL4CO clustered-generation parameters.
    """
    from rl4co.envs.routing import (TSPEnv, TSPGenerator,
                                    CVRPEnv, CVRPGenerator)
    # OOD cluster parameters: 3 modes, moderate inter-cluster distance.
    cluster_kw = dict(loc_distribution="gaussian_mixture",
                      num_modes=3, cdist=5)
    if problem == "tsp":
        if distribution == "uniform":
            gen = TSPGenerator(num_loc=size, loc_distribution="uniform")
        else:
            gen = TSPGenerator(num_loc=size, **cluster_kw)
        return TSPEnv(generator=gen)
    else:
        if distribution == "uniform":
            gen = CVRPGenerator(num_loc=size, loc_distribution="uniform")
        else:
            gen = CVRPGenerator(num_loc=size, **cluster_kw)
        return CVRPEnv(generator=gen)
 
 
def build_policy(env, device):
    from rl4co.models import AttentionModelPolicy
    return AttentionModelPolicy(
        env_name=env.name, embed_dim=128,
        num_encoder_layers=6, num_heads=8).to(device)
 
 
def load_policy_weights(ckpt_path, policy, device):
    """Load ONLY the policy weights, avoiding full deserialization of the
    environment object (whose RNG state can fail to restore across torch
    versions with 'RNG state must be a torch.ByteTensor').
 
    Strategy: try a normal load first; if it fails on env/RNG restoration,
    fall back to reading the raw pickle and extracting just the state_dict
    tensors, which is all we need for evaluation.
    """
    state = None
    # Attempt 1: normal load (works for most checkpoints).
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt["state_dict"]
    except TypeError as e:
        if "RNG state" not in str(e):
            raise
        # Attempt 2: the env's __setstate__ chokes on the RNG. Patch it
        # to a no-op for the duration of this load, then restore it.
        import rl4co.envs.common.base as base
        cls = base.RL4COEnvBase
        orig = getattr(cls, "__setstate__", None)
 
        def _safe_setstate(self, s):
            # Restore everything except the problematic RNG state.
            try:
                s = dict(s)
                s.pop("rng", None)
            except Exception:
                pass
            self.__dict__.update(s)
 
        try:
            cls.__setstate__ = _safe_setstate
            ckpt = torch.load(ckpt_path, map_location=device,
                              weights_only=False)
            state = ckpt["state_dict"]
        finally:
            if orig is not None:
                cls.__setstate__ = orig
            else:
                del cls.__setstate__
 
    pol = {k[len("policy."):]: v for k, v in state.items()
           if k.startswith("policy.")}
    missing, unexpected = policy.load_state_dict(pol, strict=False)
    return len(missing), len(unexpected)
 
 
@torch.no_grad()
def evaluate(policy, env, td, decode_type, n_samples, device):
    policy.eval()
    td = td.clone()
    if decode_type == "greedy":
        out = policy(td, env, decode_type="greedy", return_actions=False)
        cost = -out["reward"]
    elif decode_type == "sampling":
        best = None
        for _ in range(n_samples):
            out = policy(td.clone(), env, decode_type="sampling",
                         return_actions=False)
            r = out["reward"]
            best = r if best is None else torch.maximum(best, r)
        cost = -best
    elif decode_type == "multistart_greedy":
        from rl4co.utils.ops import unbatchify
        ns = env.generator.num_loc
        out = policy(td, env, decode_type="multistart_greedy",
                     num_starts=ns, return_actions=False)
        r = unbatchify(out["reward"], ns)
        cost = -r.max(dim=1).values
    else:
        raise ValueError(decode_type)
    return cost.mean().item()
 
 
def gen_test_td(env, n, seed, device):
    torch.manual_seed(seed)
    td = env.generator(batch_size=[n]).to(device)
    return env.reset(td)
 
 
def register_globals():
    from rl4co.envs.routing import (TSPEnv, TSPGenerator,
                                    CVRPEnv, CVRPGenerator)
    from rl4co.models import (AttentionModel, AttentionModelPolicy, POMO, PPO)
    from rl4co.models.rl.reinforce.baselines import (
        ExponentialBaseline, MeanBaseline, NoBaseline,
        RolloutBaseline, SharedBaseline, WarmupBaseline)
    safe = [TSPEnv, CVRPEnv, TSPGenerator, CVRPGenerator, AttentionModel,
            AttentionModelPolicy, POMO, PPO, ExponentialBaseline,
            MeanBaseline, NoBaseline, RolloutBaseline, SharedBaseline,
            WarmupBaseline]
    for mod in ["grpo_rl4co", "p3o_rl4co"]:
        try:
            m = __import__(mod)
            safe += [getattr(m, n) for n in dir(m)
                     if isinstance(getattr(m, n), type)]
        except Exception:
            pass
    torch.serialization.add_safe_globals(safe)
    for modn in ["torchrl.data.tensor_specs", "torchrl.data",
                 "tensordict", "tensordict.tensordict"]:
        try:
            import importlib, inspect
            m = importlib.import_module(modn)
            torch.serialization.add_safe_globals(
                [o for o in vars(m).values() if inspect.isclass(o)])
        except Exception:
            pass
 
 
def run_eval(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    register_globals()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
 
    # only these methods are meaningful to re-decode
    algos = ["grpo_outcome", "pomo", "reinforce"]
    rows = []
    for ps in args.problems:
        problem, size = ps.split(":")
        size = int(size)
        for algo in algos:
            for seed in args.seeds:
                # locate the default run directory + its best checkpoint
                pat = os.path.join(
                    args.benchmark_dir,
                    f"{algo}_{problem}{size}_s{seed}_ep100_*")
                cands = [d for d in glob.glob(pat) if os.path.isdir(d)]
                # pick the default-config dir (no bpe/extra suffixes)
                cands = [d for d in cands if "bpe" not in d]
                if not cands:
                    print(f"[skip] no run dir for {algo} {problem}{size} s{seed}")
                    continue
                run_dir = sorted(cands, key=len)[0]
                mp = os.path.join(run_dir, "metrics.json")
                if not os.path.exists(mp):
                    continue
                ckpt = json.load(open(mp)).get("best_fixed_val_ckpt")
                if not ckpt or not os.path.exists(ckpt):
                    print(f"[skip] no ckpt for {run_dir}")
                    continue
 
                for dist in ["uniform", "cluster"]:
                    env = make_env(problem, size, dist)
                    policy = build_policy(env, device)
                    nmiss, nunexp = load_policy_weights(ckpt, policy, device)
                    if nmiss > 5:
                        print(f"[warn] {nmiss} missing keys for {run_dir}")
                    td = gen_test_td(env, args.n_test, args.test_seed, device)
 
                    strategies = [("greedy", 1), ("sampling", args.sample_k)]
                    if problem == "tsp":
                        strategies.append(("multistart_greedy", 1))
 
                    for decode, k in strategies:
                        t0 = time.time()
                        try:
                            cost = evaluate(policy, env, td, decode, k, device)
                            rows.append(dict(
                                algo=algo, problem=problem, size=size,
                                seed=seed, distribution=dist,
                                decode=decode, n_samples=k,
                                cost=round(cost, 4),
                                wall_s=round(time.time() - t0, 2)))
                            print(f"  {algo:<12} {problem}{size} s{seed} "
                                  f"{dist:<8} {decode:<18} k={k} "
                                  f"cost={cost:.3f}")
                        except Exception as e:
                            print(f"  [fail] {algo} {problem}{size} {dist} "
                                  f"{decode}: {e!r}")
 
    if rows:
        keys = ["algo", "problem", "size", "seed", "distribution",
                "decode", "n_samples", "cost", "wall_s"]
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {args.out}")
 
 
def summarize(path):
    import statistics
    from collections import defaultdict
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["cost"] = float(r["cost"])
        r["seed"] = int(r["seed"])
    LAB = {"grpo_outcome": "GRPO", "pomo": "POMO", "reinforce": "REINFORCE"}
    print("\n=== OOD + DECODING SUMMARY (median over seeds) ===")
    # group by problem, distribution, decode, algo
    g = defaultdict(list)
    for r in rows:
        g[(r["problem"], r["size"], r["distribution"], r["decode"],
           r["algo"])].append(r["cost"])
    probs = sorted({(r["problem"], int(r["size"])) for r in rows})
    for prob, size in probs:
        print(f"\n--- {prob.upper()}-{size} ---")
        for dist in ["uniform", "cluster"]:
            for decode in ["greedy", "sampling", "multistart_greedy"]:
                cells = []
                for algo in ["grpo_outcome", "pomo", "reinforce"]:
                    v = g.get((prob, str(size), dist, decode, algo))
                    if v:
                        cells.append(f"{LAB[algo]}={statistics.median(v):.3f}")
                if cells:
                    print(f"  {dist:<8} {decode:<18} " + "  ".join(cells))
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_dir", default="outputs/canonical")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--problems", nargs="+", default=["tsp:100", "cvrp:100"])
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--sample_k", type=int, default=16)
    ap.add_argument("--test_seed", type=int, default=999999)
    ap.add_argument("--out", default="outputs/ood_decoding_results.csv")
    ap.add_argument("--summarize", default=None,
                    help="Path to an existing results CSV to summarize.")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        run_eval(args)
 
 
if __name__ == "__main__":
    main()