"""
Analisador Pós-Treino Offline em CPU para ThorNet-v8 (results/v8_telemetry/):
  1. Lê `metrics_v8.csv` e gera curva de convergência + alertas automáticos
     (regressão em C0/C1/C2, colapso de entropia, colapso de candidatos únicos,
     abandono de arma secundária).
  2. Lê `eval_probe_samples.npz` e mede:
     - Calibração do Value Head (SignAcc, MSE, |V|) por cenário (C0, C1, C2)
     - Histogramas de ações (33 bins movimento, 9 lead, 2 armas) + detecção de bins mortos
  3. Opcionalmente (`--bench-snapshots`): testa cada snapshot (25%, 50%, 75%, 100%)
     na Arena CPU contra `v7-pure` para escolher o verdadeiro pico de Elo!

Uso:
  PYTHONPATH=. .venv/bin/python scripts/analyze_v8_run.py results/v8_telemetry [--bench-snapshots]
"""
import argparse
import csv
import os
import subprocess
import sys
import numpy as np


def analyze_csv(csv_path: str):
    if not os.path.exists(csv_path):
        print(f"[WARN] Missing {csv_path}")
        return
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("[WARN] Empty metrics_v8.csv")
        return

    print(f"\n=== 1. CURVA DE TREINO ({csv_path}, {len(rows)} pontos) ===")
    idxs = sorted(set([0, len(rows) // 4, len(rows) // 2, (3 * len(rows)) // 4, len(rows) - 1]))
    print(f"  {'Iter':>6} {'Min':>5} {'Steps':>10} {'L_pi':>6} {'L_hlv':>6} {'MSE':>6} {'C0':>6} {'C1':>6} {'C2':>6} {'Uniq':>5} {'Wep1%':>6} {'LgWR':>5}")
    for i in idxs:
        r = rows[i]
        wep_p = float(r.get("wep_alt_frac") or 0) * 100.0
        print(
            f"  {int(r['iter']):6d} {float(r['elapsed_min']):5.1f} {int(r['steps']):10,d} "
            f"{float(r['L_pi']):6.3f} {float(r['L_hlv']):6.3f} {float(r['v_mse']):6.4f} "
            f"{r.get('c0_mse', '')[:6]:>6} {r.get('c1_mse', '')[:6]:>6} {r.get('c2_mse', '')[:6]:>6} "
            f"{float(r.get('avg_uniq_move0') or 0):5.2f} {wep_p:5.1f}% {float(r.get('league_wr') or 50):4.0f}%"
        )

    # Automated health warnings
    last = rows[-1]
    alerts = []
    if float(last.get("avg_uniq_move0") or 6) < 3.5:
        alerts.append(f"COLAPSO DE CANDIDATOS: avg_uniq_move0={last['avg_uniq_move0']} (<3.5)")
    if float(last.get("ent_move") or 1) < 0.8:
        alerts.append(f"BAIXA ENTROPIA DE MOVIMENTO: ent_move={last['ent_move']} (<0.8)")
    if float(last.get("wep_alt_frac") or 0.2) < 0.05:
        alerts.append(f"ARMA SECUNDÁRIA ABANDONADA: wep_alt_frac={float(last['wep_alt_frac'])*100:.1f}%")
    if last.get("c1_mse") and last.get("c0_mse"):
        if float(last["c1_mse"]) > float(last["c0_mse"]) * 1.35:
            alerts.append(f"DESBALANCEAMENTO C1: c1_mse={last['c1_mse']} >> c0_mse={last['c0_mse']}")
    if alerts:
        print("\n  [ALERTAS AUTOMÁTICOS]")
        for a in alerts:
            print(f"    ! {a}")
    else:
        print("\n  [SAÚDE DO TREINO] OK — nenhum alerta de colapso ou regressão detectado.")


def analyze_probes(npz_path: str):
    if not os.path.exists(npz_path):
        print(f"[WARN] Missing {npz_path}")
        return
    d = np.load(npz_path)
    obs = d["obs"].astype(np.float32)       # [N, 12, 24]
    act = d["act"].astype(np.int64)         # [N, 3, 4]
    val_tgt = d["val_tgt"].astype(np.float32)
    pred_v = d["pred_v"].astype(np.float32)

    is_c1 = obs[:, 0, 22] > 0.5
    is_c2 = obs[:, 0, 23] > 0.5
    is_c0 = (~is_c1) & (~is_c2)

    print(f"\n=== 2. CALIBRAÇÃO & DISTRIBUIÇÃO DE AÇÕES ({npz_path}, n={len(val_tgt)}) ===")
    for name, mask in [("ALL", np.ones(len(val_tgt), dtype=bool)), ("C0", is_c0), ("C1", is_c1), ("C2", is_c2)]:
        if not np.any(mask):
            continue
        p, t = pred_v[mask], val_tgt[mask]
        dec = np.abs(t) > 0.15
        acc = float(np.mean((p[dec] > 0) == (t[dec] > 0)) * 100.0) if np.any(dec) else 50.0
        mse = float(np.mean((p - t) ** 2))
        print(f"  {name:4s} (n={int(mask.sum()):4d}) | SignAcc={acc:5.1f}% | MSE={mse:.4f} | mean|V|={np.mean(np.abs(p)):.3f}")

    alive = obs[:, :3, 0] > 0.5
    mv = act[:, :, 0][alive]
    ld = act[:, :, 2][alive]
    wp = act[:, :, 3][alive]
    mv_hist = np.bincount(mv, minlength=33)
    ld_hist = np.bincount(ld, minlength=9)
    wp_hist = np.bincount(wp, minlength=2)
    dead_mv = int(np.sum(mv_hist == 0))
    dead_ld = int(np.sum(ld_hist == 0))
    print(
        f"  Ações: stay={mv_hist[0]/max(1,len(mv))*100:.1f}% | half_r={mv_hist[1:17].sum()/max(1,len(mv))*100:.1f}% | "
        f"full_r={mv_hist[17:33].sum()/max(1,len(mv))*100:.1f}% | dead_mv_bins={dead_mv}/33 | dead_ld_bins={dead_ld}/9 | "
        f"wep_alt={wp_hist[1]/max(1,len(wp))*100:.1f}%"
    )


def bench_snapshots(snap_dir: str, pairs: int = 15):
    if not os.path.isdir(snap_dir):
        print(f"[WARN] Missing snapshots dir {snap_dir}")
        return
    snaps = sorted([f for f in os.listdir(snap_dir) if f.endswith(".json")])
    if not snaps:
        print("[WARN] No snapshot .json files found")
        return
    print(f"\n=== 3. CURVA DE ELO DOS SNAPSHOTS NA ARENA CPU (vs v7-pure, {pairs*2} jogos cada) ===")
    for sf in snaps:
        spath = os.path.join(snap_dir, sf)
        cmd = ["node", "scripts/bench_v7_eval.js", "--v7", spath, "--pairs", str(pairs), "--suite", "pure"]
        print(f"\n--- Snapshot: {sf} ---")
        subprocess.run(cmd, check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("telemetry_dir", type=str, nargs="?", default="results/v8_telemetry")
    ap.add_argument("--bench-snapshots", action="store_true")
    ap.add_argument("--pairs", type=int, default=15)
    args = ap.parse_args()

    analyze_csv(os.path.join(args.telemetry_dir, "metrics_v8.csv"))
    analyze_probes(os.path.join(args.telemetry_dir, "eval_probe_samples.npz"))
    if args.bench_snapshots:
        bench_snapshots(os.path.join(args.telemetry_dir, "snapshots"), pairs=args.pairs)


if __name__ == "__main__":
    main()
