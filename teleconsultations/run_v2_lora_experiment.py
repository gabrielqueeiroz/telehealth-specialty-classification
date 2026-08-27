"""
Orquestrador v2-lite para execucoes LoRA (smoke/full/cpu_vs_gpu).

Este script nao treina LoRA por conta propria. Ele:
- carrega config JSON (configs/lora/*.json)
- executa um comando externo de treino/avaliacao (runner real de LoRA)
- salva metadata e status em artefatos versionados
- atualiza experiment_registry.json para rastreabilidade

Exemplo:
  python teleconsultations/run_v2_lora_experiment.py \
    --config configs/lora/v2_lite_qwen25_3b.json \
    --mode smoke \
    --external-command "python tools/train_lora.py --config {config} --mode {mode}"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


DEFAULT_REGISTRY = _ROOT / "teleconsultations" / "processed" / "experiments" / "experiment_registry.json"


@dataclass
class RunResult:
    exit_code: int
    command: str
    stdout: str
    stderr: str
    started_at: str
    finished_at: str
    mode: str


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_command(template: str, *, config_path: Path, mode: str) -> str:
    return template.format(config=str(config_path), mode=mode)


def _run_external_command(command: str, *, cwd: Path) -> RunResult:
    started_at = _now_iso()
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    finished_at = _now_iso()
    return RunResult(
        exit_code=proc.returncode,
        command=command,
        stdout=proc.stdout,
        stderr=proc.stderr,
        started_at=started_at,
        finished_at=finished_at,
        mode="",
    )


def _update_registry_status(
    registry_path: Path,
    *,
    experiment_id: str,
    mode: str,
    status: str,
    command: str,
    notes: str,
    artifact_dir: str,
) -> None:
    data = _load_json(registry_path)
    found = False
    for row in data:
        if row.get("experiment_id") == experiment_id:
            row["status"] = status
            row["last_run_mode"] = mode
            row["last_run_command"] = command
            row["last_run_at"] = _now_iso()
            row["artifact_dir"] = artifact_dir
            row["notes"] = notes
            found = True
            break
    if not found:
        data.append(
            {
                "experiment_id": experiment_id,
                "created_at": _now_iso(),
                "status": status,
                "last_run_mode": mode,
                "last_run_command": command,
                "last_run_at": _now_iso(),
                "artifact_dir": artifact_dir,
                "notes": notes,
            }
        )
    _write_json(registry_path, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Arquivo JSON de configuracao LoRA.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["smoke", "full", "cpu_vs_gpu"],
        help="Modo de execucao.",
    )
    parser.add_argument(
        "--external-command",
        type=str,
        default="",
        help="Template do comando externo. Use {config} e {mode} como placeholders.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="Caminho para experiment_registry.json.",
    )
    args = parser.parse_args()

    if not args.config.is_file():
        raise FileNotFoundError(f"Config nao encontrada: {args.config}")

    cfg = _load_json(args.config)
    experiment_id = str(cfg.get("experiment_id", args.config.stem))
    artifacts_cfg = cfg.get("artifacts", {})
    output_dir = _ROOT / str(artifacts_cfg.get("output_dir", "teleconsultations/processed/experiments/v2_latest_slm_lora"))
    output_dir.mkdir(parents=True, exist_ok=True)

    run_record_path = output_dir / f"{experiment_id}_{args.mode}_run_record.json"
    train_cfg_dump_path = output_dir / f"{experiment_id}_training_config.json"

    _write_json(train_cfg_dump_path, cfg)

    if not args.external_command.strip():
        msg = (
            "Nenhum --external-command informado. "
            "Passe o comando do runner LoRA real com placeholders {config} e {mode}."
        )
        _write_json(
            run_record_path,
            {
                "status": "blocked",
                "reason": msg,
                "experiment_id": experiment_id,
                "mode": args.mode,
                "config_path": str(args.config),
                "created_at": _now_iso(),
            },
        )
        _update_registry_status(
            args.registry,
            experiment_id=experiment_id,
            mode=args.mode,
            status="blocked",
            command="",
            notes=msg,
            artifact_dir=str(output_dir).replace("\\", "/"),
        )
        raise RuntimeError(msg)

    command = _build_command(args.external_command, config_path=args.config, mode=args.mode)
    result = _run_external_command(command, cwd=_ROOT)
    result.mode = args.mode

    _write_json(
        run_record_path,
        {
            "experiment_id": experiment_id,
            "mode": args.mode,
            "exit_code": result.exit_code,
            "command": result.command,
            "started_at": result.started_at,
            "finished_at": result.finished_at,
            "stdout": result.stdout,
            "stderr": result.stderr,
        },
    )

    status = "completed" if result.exit_code == 0 else "failed"
    notes = f"v2-lite {args.mode} executado via comando externo."
    _update_registry_status(
        args.registry,
        experiment_id=experiment_id,
        mode=args.mode,
        status=status,
        command=result.command,
        notes=notes,
        artifact_dir=str(output_dir).replace("\\", "/"),
    )

    if result.exit_code != 0:
        raise RuntimeError(
            "Execucao externa retornou falha.\n"
            f"Comando: {result.command}\n"
            f"stderr:\n{result.stderr}"
        )

    print(
        json.dumps(
            {
                "status": status,
                "experiment_id": experiment_id,
                "mode": args.mode,
                "output_dir": str(output_dir),
                "run_record": str(run_record_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
