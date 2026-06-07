"""
validate_checkpoints.py — Validación definitiva de checkpoints RL4CO
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

# ================================================================
# FIX DEFINITIVO: forzar weights_only=False globalmente.
# Esto evita el whack-a-mole con safe_globals de torchrl/rl4co.
# Es seguro porque los checkpoints son tuyos (fuente confiable).
# ================================================================
_original_torch_load = torch.load

def _patched_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_load
# ================================================================

from rl4co.envs.routing.tsp.env import TSPEnv
from rl4co.envs.routing.tsp.generator import TSPGenerator
from rl4co.envs.routing.cvrp.env import CVRPEnv
from rl4co.envs.routing.cvrp.generator import CVRPGenerator
from rl4co.models import AttentionModelPolicy


def create_env(problem, size):
    if problem == "tsp":
        return TSPEnv(generator=TSPGenerator(num_loc=size))
    elif problem == "cvrp":
        return CVRPEnv(generator=CVRPGenerator(num_loc=size))
    raise ValueError(problem)


def load_policy_from_checkpoint(ckpt_path, problem, size, device):
    """
    Carga SOLO los pesos de la policy desde un checkpoint Lightning.
    
    Estrategia:
      1. Cargar checkpoint en CPU (evita error de RNG state en GPU)
      2. Extraer state_dict de la policy
      3. Inferir arquitectura desde las shapes de los tensores
      4. Construir policy fresca con la arquitectura correcta
      5. Cargar pesos
      6. Mover a device
    """
    env = create_env(problem, size)

    # Paso 1: cargar en CPU siempre (evita "RNG state must be ByteTensor")
    ckpt = _original_torch_load(ckpt_path, map_location="cpu", weights_only=False)

    state_dict = ckpt.get("state_dict", {})

    # Paso 2: extraer solo los pesos de la policy
    policy_state = {}
    for k, v in state_dict.items():
        if k.startswith("policy."):
            policy_state[k[len("policy."):]] = v

    if not policy_state:
        raise RuntimeError(f"No 'policy.*' keys found in checkpoint. "
                          f"Keys: {list(state_dict.keys())[:10]}")

    # Paso 3: inferir embed_dim desde los pesos
    embed_dim = None
    num_heads = None
    num_encoder_layers = None

    for k, v in policy_state.items():
        # init_embedding tiene shape [embed_dim, input_dim]
        if "init_embedding" in k and "weight" in k and v.dim() == 2:
            embed_dim = v.shape[0]
        # Contar capas del encoder
        if "encoder.net.layers" in k:
            layer_idx = int(k.split("encoder.net.layers.")[1].split(".")[0])
            if num_encoder_layers is None or layer_idx + 1 > num_encoder_layers:
                num_encoder_layers = layer_idx + 1
        # Inferir num_heads desde projection weight
        if "encoder" in k and "in_proj_weight" in k and v.dim() == 2:
            # in_proj_weight shape = [3 * embed_dim, embed_dim]
            if embed_dim and v.shape[0] == 3 * embed_dim:
                pass  # embed_dim ya inferido
        if "Wq" in k and v.dim() == 2:
            # Wq shape = [embed_dim, head_dim] per head, o [embed_dim, embed_dim]
            pass

    # Defaults si no se pudo inferir
    embed_dim = embed_dim or 128
    num_encoder_layers = num_encoder_layers or 6
    
    # Inferir num_heads de hparams si disponible
    hparams = ckpt.get("hyper_parameters", {})
    num_heads = hparams.get("num_heads", 8)
    # Override con hparams si disponibles
    embed_dim = hparams.get("embed_dim", embed_dim)
    num_encoder_layers = hparams.get("num_encoder_layers", num_encoder_layers)

    # Paso 4: construir policy
    policy = AttentionModelPolicy(
        env_name=env.name,
        embed_dim=embed_dim,
        num_encoder_layers=num_encoder_layers,
        num_heads=num_heads,
    )

    # Paso 5: cargar pesos (strict=True para detectar problemas)
    try:
        policy.load_state_dict(policy_state, strict=True)
    except RuntimeError as e:
        print(f"    strict=True failed: {e}")
        print(f"    Falling back to strict=False...")
        result = policy.load_state_dict(policy_state, strict=False)
        n_model = len(policy.state_dict())
        n_loaded = n_model - len(result.missing_keys)
        print(f"    Loaded {n_loaded}/{n_model} keys")
        if n_loaded < n_model * 0.9:
            raise RuntimeError(f"Too many missing keys ({len(result.missing_keys)})")

    # Paso 6: mover a device
    policy = policy.to(device)
    policy.eval()

    return policy, env


def evaluate_policy(policy, env, test_size, batch_size, device):
    """Greedy evaluation en instancias aleatorias frescas."""
    policy.eval()
    all_costs = []

    for i in range(0, test_size, batch_size):
        bs = min(batch_size, test_size - i)
        td = env.reset(batch_size=[bs]).to(device)

        with torch.no_grad():
            out = policy(td, env, decode_type="greedy", return_actions=True)
            cost = -out["reward"]
            all_costs.append(cost.cpu())

    costs = torch.cat(all_costs)
    return {
        "cost_mean": costs.mean().item(),
        "cost_std": costs.std().item(),
        "n": len(costs),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary_csv", required=True)
    p.add_argument("--test_size", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--output_dir", default="outputs/validation")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--filter_algo", default=None)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.summary_csv)

    if args.filter_algo:
        df = df[df["algo"] == args.filter_algo]

    results = []

    for _, row in df.iterrows():
        tag = f"{row['algo']}_{row['problem']}{row['size']}_s{row['seed']}"
        ckpt = row["best_fixed_val_ckpt"]

        if not os.path.exists(str(ckpt)):
            ckpt = row.get("best_random_val_ckpt", "")
        if not os.path.exists(str(ckpt)):
            print(f"\n  ✗ {tag}: checkpoint not found")
            results.append({"tag": tag, "status": "NOT_FOUND"})
            continue

        print(f"\n  {tag}...")
        print(f"    ckpt: ...{str(ckpt)[-55:]}")

        try:
            policy, env = load_policy_from_checkpoint(
                ckpt, row["problem"], row["size"], args.device
            )
        except Exception as e:
            print(f"    LOAD ERROR: {e}")
            results.append({"tag": tag, "status": "LOAD_ERROR"})
            continue

        t0 = time.time()
        try:
            res = evaluate_policy(
                policy, env, args.test_size, args.batch_size, args.device
            )
        except Exception as e:
            print(f"    EVAL ERROR: {e}")
            results.append({"tag": tag, "status": "EVAL_ERROR"})
            continue
        elapsed = time.time() - t0

        reported = row["fixed_test_cost_estimate"]
        validated = res["cost_mean"]
        diff_pct = abs(validated - reported) / reported * 100

        ok = "✓" if diff_pct < 2.0 else "⚠"
        print(f"    Reported:  {reported:.4f}")
        print(f"    Validated: {validated:.4f} ± {res['cost_std']:.4f}")
        print(f"    Diff:      {diff_pct:.2f}%  {ok}")
        print(f"    Time:      {elapsed:.1f}s")

        results.append({
            "tag": tag, "algo": row["algo"], "problem": row["problem"],
            "size": row["size"], "seed": row["seed"],
            "reported": reported, "validated": validated,
            "diff_pct": diff_pct,
            "status": "OK" if diff_pct < 2.0 else "MISMATCH",
        })

    rdf = pd.DataFrame(results)
    rdf.to_csv(os.path.join(args.output_dir, "validation.csv"), index=False)

    print(f"\n{'='*50}")
    n_ok = (rdf["status"] == "OK").sum()
    n_mm = (rdf["status"] == "MISMATCH").sum()
    n_err = rdf["status"].isin(["NOT_FOUND", "LOAD_ERROR", "EVAL_ERROR"]).sum()
    print(f"  ✓ OK: {n_ok}  ⚠ Mismatch: {n_mm}  ✗ Error: {n_err}  Total: {len(rdf)}")

    if n_mm > 0:
        print(f"\n  MISMATCHES:")
        for _, r in rdf[rdf["status"] == "MISMATCH"].iterrows():
            print(f"    {r['tag']}: reported={r['reported']:.4f} "
                  f"validated={r['validated']:.4f} ({r['diff_pct']:.1f}%)")

    # Restore original torch.load
    torch.load = _original_torch_load


if __name__ == "__main__":
    main()
