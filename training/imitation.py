"""Stage 2: Behavioral Cloning / Imitation Learning from teacher demonstrations."""

import json
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split

from config.model_config import ModelConfig
from config.training_config import TrainingConfig
from agent.actor_critic import ActorCriticAgent
from agent.checkpoint import save_checkpoint


def train_imitation(
    dataset_path: str | Path = "datasets/teacher_demos.npz",
    checkpoint_out: str | Path = "checkpoints/imitation_best.pt",
    training_config: Optional[TrainingConfig] = None,
    model_config: Optional[ModelConfig] = None,
    device: Optional[str] = None,
    metrics_callback: Optional[Callable[[dict], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """
    Train ActorCriticAgent from scratch using teacher-generated demonstrations.

    Minimizes masked cross-entropy across factorized heads plus critic return MSE.
    """
    tcfg = training_config or TrainingConfig()
    mcfg = model_config or ModelConfig()
    ds_path = Path(dataset_path)
    if not ds_path.exists():
        raise FileNotFoundError(f"Demonstration dataset not found: {ds_path}")

    data = np.load(ds_path)
    n_samples = len(data["actions"])
    if n_samples == 0:
        raise ValueError("Demonstration dataset is empty")

    dataset = TensorDataset(
        torch.from_numpy(data["grid"]),
        torch.from_numpy(data["structured"]),
        torch.from_numpy(data["card_ids"]),
        torch.from_numpy(data["action_type_mask"]),
        torch.from_numpy(data["card_mask"]),
        torch.from_numpy(data["spatial_masks"]),
        torch.from_numpy(data["actions"]),
        torch.from_numpy(data["returns"]),
    )

    val_len = max(1, int(0.1 * n_samples))
    train_len = n_samples - val_len
    gen = torch.Generator().manual_seed(tcfg.seed)
    train_ds, val_ds = random_split(dataset, [train_len, val_len], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=tcfg.imitation_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=tcfg.imitation_batch_size, shuffle=False)

    agent = ActorCriticAgent(model_config=mcfg, device=device)
    net = agent.network
    optimizer = torch.optim.Adam(net.parameters(), lr=tcfg.imitation_lr)

    # Balance wait vs deploy loss so policy does not under/over-wait
    actions_all = data["actions"]
    n_deploy = max(1, int((actions_all[:, 0] == 1).sum()))
    n_wait = max(1, int((actions_all[:, 0] == 0).sum()))
    type_weights = torch.tensor(
        [n_samples / (2.0 * n_wait), n_samples / (2.0 * n_deploy)],
        dtype=torch.float32,
        device=agent.device,
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, tcfg.imitation_epochs + 1):
        if stop_flag is not None and stop_flag():
            break

        net.train()
        tr_loss_sum = 0.0
        tr_steps = 0
        for batch in train_loader:
            grid, struct, cids, tmask, cmask, spmask, act, ret = [b.to(agent.device) for b in batch]
            out = net.forward_policy_and_value(
                grid, struct, cids, tmask, cmask, spmask, actions=act
            )

            loss_type = F.cross_entropy(out["type_logits"], act[:, 0], weight=type_weights)
            deploy_mask = act[:, 0] == 1
            if deploy_mask.any():
                loss_card = F.cross_entropy(out["card_logits"][deploy_mask], act[deploy_mask, 1])
                loss_y = F.cross_entropy(out["y_logits"][deploy_mask], act[deploy_mask, 3])
                loss_x = F.cross_entropy(out["x_logits"][deploy_mask], act[deploy_mask, 2])
                policy_loss = loss_type + loss_card + 0.8 * (loss_y + loss_x)
            else:
                policy_loss = loss_type

            val_loss = F.mse_loss(out["value"], ret)
            loss = policy_loss + tcfg.imitation_value_coef * val_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), tcfg.max_grad_norm)
            optimizer.step()

            tr_loss_sum += float(loss.item())
            tr_steps += 1

        # Validation evaluation
        net.eval()
        val_loss_sum = 0.0
        val_steps = 0
        type_correct = 0
        type_total = 0
        card_correct = 0
        card_total = 0
        with torch.no_grad():
            for batch in val_loader:
                grid, struct, cids, tmask, cmask, spmask, act, ret = [b.to(agent.device) for b in batch]
                out = net.forward_policy_and_value(
                    grid, struct, cids, tmask, cmask, spmask, actions=act
                )
                loss_type = F.cross_entropy(out["type_logits"], act[:, 0], weight=type_weights)
                deploy_mask = act[:, 0] == 1
                if deploy_mask.any():
                    loss_card = F.cross_entropy(out["card_logits"][deploy_mask], act[deploy_mask, 1])
                    loss_y = F.cross_entropy(out["y_logits"][deploy_mask], act[deploy_mask, 3])
                    loss_x = F.cross_entropy(out["x_logits"][deploy_mask], act[deploy_mask, 2])
                    p_loss = loss_type + loss_card + 0.8 * (loss_y + loss_x)
                    card_pred = out["card_logits"][deploy_mask].argmax(dim=-1)
                    card_correct += int((card_pred == act[deploy_mask, 1]).sum().item())
                    card_total += int(deploy_mask.sum().item())
                else:
                    p_loss = loss_type
                v_loss = F.mse_loss(out["value"], ret)
                val_loss_sum += float((p_loss + tcfg.imitation_value_coef * v_loss).item())
                val_steps += 1

                type_pred = out["type_logits"].argmax(dim=-1)
                type_correct += int((type_pred == act[:, 0]).sum().item())
                type_total += int(act.shape[0])

        avg_tr = tr_loss_sum / max(1, tr_steps)
        avg_val = val_loss_sum / max(1, val_steps)
        type_acc = type_correct / max(1, type_total)
        card_acc = card_correct / max(1, card_total)

        row = {
            "stage": "imitation",
            "epoch": epoch,
            "train_loss": round(avg_tr, 4),
            "val_loss": round(avg_val, 4),
            "type_accuracy": round(type_acc, 4),
            "card_accuracy": round(card_acc, 4),
        }
        history.append(row)
        if metrics_callback is not None:
            metrics_callback(row)

        if avg_val <= best_val_loss:
            best_val_loss = avg_val
            agent.metadata = {
                "training_stage": "imitation",
                "source_data": "teacher_demonstrations",
                "imitation_epoch": epoch,
                "val_loss": round(avg_val, 4),
                "type_accuracy": round(type_acc, 4),
                "card_accuracy": round(card_acc, 4),
            }
            save_checkpoint(agent, checkpoint_out)

    log_dir = Path(tcfg.logs_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "imitation_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "checkpoint": str(checkpoint_out),
        "samples": n_samples,
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
    }
