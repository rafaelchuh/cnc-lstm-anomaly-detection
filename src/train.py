import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import os

# ── Config ────────────────────────────────────────────────
DEFAULT = {
    'window_size' : 10,
    'hidden_size' : 32,
    'num_layers'  : 1,
    'lr'          : 0.001,
    'batch_size'  : 32,
    'epochs'      : 50,
    'patience'    : 10,
    'split_ratio' : 0.8,
    'model_path'  : 'models/best_model.pth',
}

# ── Dataset ───────────────────────────────────────────────
class CNCDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


# ── Pipeline ──────────────────────────────────────────────
def build_pipeline(sensor_data, labels, cfg):
    X_all, y_all = [], []
    for i in range(len(sensor_data) - cfg['window_size']):
        X_all.append(sensor_data[i : i + cfg['window_size']])
        y_all.append(labels[i + cfg['window_size']])
    X_all, y_all = np.array(X_all), np.array(y_all)
    split       = int(len(X_all) * cfg['split_ratio'])
    X_tr, X_te  = X_all[:split], X_all[split:]
    y_tr, y_te  = y_all[:split], y_all[split:]
    mu          = X_tr.mean(axis=(0, 1))
    sig         = X_tr.std(axis=(0, 1))
    X_tr        = (X_tr - mu) / (sig + 1e-8)
    X_te        = (X_te - mu) / (sig + 1e-8)
    tr = DataLoader(CNCDataset(X_tr, y_tr), batch_size=cfg['batch_size'], shuffle=False)
    te = DataLoader(CNCDataset(X_te, y_te), batch_size=cfg['batch_size'], shuffle=False)
    return tr, te, (mu, sig)


# ── Model ─────────────────────────────────────────────────
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=0.2 if num_layers > 1 else 0)
        self.fc      = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.sigmoid(self.fc(out[:, -1, :])).squeeze(1)


# ── Early Stopping ────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=10, path='models/best_model.pth'):
        self.patience    = patience
        self.path        = path
        self.best_loss   = float('inf')
        self.counter     = 0
        self.should_stop = False
    def step(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter   = 0
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


# ── Train / Eval ──────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        pred = model(X)
        loss = criterion(pred, y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total_loss += loss.item()
        correct += ((pred > 0.5).float() == y).sum().item()
        total   += len(y)
    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            pred = model(X)
            loss = criterion(pred, y)
            total_loss += loss.item()
            correct += ((pred > 0.5).float() == y).sum().item()
            total   += len(y)
    return total_loss / len(loader), correct / total


# ── Main ──────────────────────────────────────────────────
def main(cfg):
    torch.manual_seed(42)
    np.random.seed(42)
    os.makedirs('models', exist_ok=True)

    # Load data
    # Replace this block with real CNC dataset:
    #   sensor_data = np.load('data/cnc_sensors.npy')
    #   labels      = np.load('data/cnc_labels.npy')
    n_steps, n_features = 200, 4
    sensor_data = np.random.randn(n_steps, n_features)
    sensor_data[100:] += np.array([1.5, 0.8, 1.2, -0.5])
    labels = np.zeros(n_steps); labels[100:] = 1

    train_loader, test_loader, _ = build_pipeline(sensor_data, labels, cfg)

    model     = LSTMClassifier(n_features, cfg['hidden_size'], cfg['num_layers'])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
    es        = EarlyStopping(patience=cfg['patience'], path=cfg['model_path'])

    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Test Loss':>9} | {'Test Acc':>8}")
    print('-' * 55)

    for epoch in range(1, cfg['epochs'] + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer)
        te_loss, te_acc = evaluate(model, test_loader, criterion)
        es.step(te_loss, model)
        if epoch % 10 == 0 or es.should_stop:
            print(f"{epoch:>6} | {tr_loss:>10.4f} | {tr_acc:>8.1%} | {te_loss:>9.4f} | {te_acc:>7.1%}")
        if es.should_stop:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    # Final evaluation
    best = LSTMClassifier(n_features, cfg['hidden_size'], cfg['num_layers'])
    best.load_state_dict(torch.load(cfg['model_path']))
    best.eval()
    _, final_acc = evaluate(best, test_loader, criterion)
    print(f"\nFinal test accuracy: {final_acc:.1%}")
    print(f"Model saved to {cfg['model_path']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CNC Tool Wear LSTM Classifier')
    for k, v in DEFAULT.items():
        parser.add_argument(f'--{k}', type=type(v), default=v)
    args = parser.parse_args()
    main(vars(args))
