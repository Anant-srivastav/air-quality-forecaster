"""Train the forecaster. Usage: python -m aqf.train"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import TRAIN_END, VAL_END, Windows, load_cities
from .model import Forecaster, pinball_loss

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "forecaster.pt"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def build_model(cities) -> Forecaster:
    n_cov = cities[0].cov.shape[1]
    return Forecaster(len(cities), n_past=2 + n_cov, n_cov=n_cov)


def run_epoch(model, loader, opt=None):
    model.train(opt is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for city, past, future, target in loader:
            city, past, future, target = (x.to(DEVICE) for x in (city, past, future, target))
            loss = pinball_loss(model(city, past, future), target)
            if opt:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total, n = total + loss.item() * len(city), n + len(city)
    return total / n


def main(epochs: int = 20, patience: int = 4):
    torch.manual_seed(0)
    cities = load_cities()
    train = DataLoader(Windows(cities, "2000-01-01", TRAIN_END), batch_size=256, shuffle=True)
    val = DataLoader(Windows(cities, TRAIN_END, VAL_END, stride=3), batch_size=1024)
    model = build_model(cities).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, bad = float("inf"), 0
    MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(epochs):
        tr, va = run_epoch(model, train, opt), run_epoch(model, val)
        sched.step()
        print(f"epoch {epoch + 1}: train {tr:.4f}  val {va:.4f}", flush=True)
        if va < best:
            best, bad = va, 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            bad += 1
            if bad == patience:
                break
    print(f"best val pinball loss {best:.4f}, saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
