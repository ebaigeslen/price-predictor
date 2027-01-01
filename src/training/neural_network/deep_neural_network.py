"""Deep neural network on the bag of words: residual blocks, dropout and log prices (PyTorch).

    python -m training.neural_network.deep_neural_network    # (from src/) train, validate, save, evaluate
    run()                                       # the same from a notebook; returns the evaluation metrics
    load()                                      # the saved model: deep_neural_network(item) -> price in dollars
    show_weights()                              # how many weights and biases the network has, part by part

Same data as the vanilla network: learns from 100% of train, is checked on 100% of validation after each
epoch, and the epoch with the lowest validation error is kept. Test is only used by hub.evaluate at the end.
"""

import copy
from pathlib import Path

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from hub.evaluate import Predictor, evaluate
from training.data import load_items
from training.neural_network.vanilla_neural_network import N_FEATURES, to_X, to_y

NAME = "Deep Neural Network"
SAVED_PATH = Path(__file__).parent / "saved" / "deep_neural_network.pt"         # git-ignored

HIDDEN_SIZE = 512                                   # neurons per layer
N_BLOCKS = 8                                        # residual blocks of 2 linear layers each
DROPOUT = 0.2                                       # share of neurons switched off at random while training
EPOCHS = 5                                          # full passes over the train split
BATCH_SIZE = 64                                     # items seen before each weight update
LEARNING_RATE = 0.001                               # at the start; shrinks after every epoch
WEIGHT_DECAY = 0.01                                 # pulls weights towards 0, against memorising
SEED = 42                                           # same starting weights and shuffling every run


class ResidualBlock(nn.Module):
    """Two linear layers whose output is added to their input (skip connection)."""

    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.LayerNorm(HIDDEN_SIZE), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.LayerNorm(HIDDEN_SIZE),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.block(x))


class DeepNeuralNetwork(nn.Module):
    """N_FEATURES word columns -> HIDDEN_SIZE -> N_BLOCKS residual blocks -> 1 normalised log price."""

    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(N_FEATURES, HIDDEN_SIZE), nn.LayerNorm(HIDDEN_SIZE), nn.ReLU(), nn.Dropout(DROPOUT),
        )
        self.residual_blocks = nn.Sequential(*[ResidualBlock() for _ in range(N_BLOCKS)])
        self.output_layer = nn.Linear(HIDDEN_SIZE, 1)
        # Mean and spread of the train log prices: not learned, but saved with the model to get dollars back.
        self.register_buffer("y_mean", torch.tensor(0.0))
        self.register_buffer("y_std", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.residual_blocks(self.input_layer(x)))

    def normalise(self, dollars: torch.Tensor) -> torch.Tensor:
        return (torch.log1p(dollars) - self.y_mean) / self.y_std

    def to_dollars(self, output: torch.Tensor) -> torch.Tensor:
        return torch.expm1(output * self.y_std + self.y_mean).clamp(min=0)


def show_weights(model: nn.Module | None = None) -> None:
    """Number of weights and biases in each part of the network. The design fixes them, not the data."""
    model = model or DeepNeuralNetwork()
    total_weights = total_biases = 0
    print(f"{'part':<18}{'weights':>12}{'biases':>10}")
    for name, part in model.named_children():
        counts = {"weights": 0, "biases": 0}
        for key, p in part.named_parameters():
            counts["biases" if key.endswith("bias") else "weights"] += p.numel()
        print(f"{name:<18}{counts['weights']:>12,}{counts['biases']:>10,}")
        total_weights += counts["weights"]
        total_biases += counts["biases"]
    print(f"{'total':<18}{total_weights:>12,}{total_biases:>10,}   = {total_weights + total_biases:,} learned numbers")


def train(train_items: list[dict], validation_items: list[dict], save: bool = True) -> DeepNeuralNetwork:
    """Learn from every train item, check on every validation item, keep the best epoch (and save it)."""
    torch.manual_seed(SEED)
    model = DeepNeuralNetwork()
    show_weights(model)

    y_train = to_y(train_items)
    model.y_mean, model.y_std = torch.log1p(y_train).mean(), torch.log1p(y_train).std()     # from train only
    loader = DataLoader(TensorDataset(to_X(train_items), model.normalise(y_train)), batch_size=BATCH_SIZE, shuffle=True)
    X_val, y_val = to_X(validation_items), to_y(validation_items)

    loss_function = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best_loss, best_epoch, best_state = float("inf"), 0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch_X, batch_y in tqdm(loader, desc=f"epoch {epoch}/{EPOCHS}", leave=False):
            optimizer.zero_grad()                       # forget the previous batch
            loss = loss_function(model(batch_X), batch_y)   # 1. predict  2. measure the error
            loss.backward()                             # 3. each weight's share of the error
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)      # no extreme updates
            optimizer.step()                            # 4. adjust the weights
            total += loss.item() * len(batch_X)
        scheduler.step()

        model.eval()
        with torch.no_grad():                           # validation: predict only, no learning
            output = model(X_val)
            val_loss = loss_function(output, model.normalise(y_val)).item()
            val_error = (model.to_dollars(output) - y_val).abs().mean().item()
        print(f"epoch {epoch}/{EPOCHS} | train loss {total / len(train_items):.4f} "
              f"| validation loss {val_loss:.4f} | validation error ${val_error:,.2f}")
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    print(f"kept epoch {best_epoch} (lowest validation loss)")
    if save:
        SAVED_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), SAVED_PATH)
        print(f"✅ saved to {SAVED_PATH}")
    return model


def make_predictor(model: DeepNeuralNetwork) -> Predictor:
    """The function hub.evaluate calls: deep_neural_network(item) -> price in dollars."""
    model.eval()

    def deep_neural_network(item: dict) -> float:
        with torch.no_grad():
            return model.to_dollars(model(to_X([item]))).item()

    deep_neural_network.name = NAME                     # the title of the evaluation graph
    return deep_neural_network


def load() -> Predictor:
    """The saved model (run this script first); deep_neural_network(item) -> price in dollars."""
    if not SAVED_PATH.exists():
        raise FileNotFoundError(f"no trained model at {SAVED_PATH}: "
                                "run python -m training.neural_network.deep_neural_network (from src/) first")
    model = DeepNeuralNetwork()
    model.load_state_dict(torch.load(SAVED_PATH, weights_only=True))
    return make_predictor(model)


def run(lite: bool = False) -> dict:
    """Train on the train split, check on the validation split, save, then evaluate on the test split."""
    splits = load_items(lite=lite)
    train_items, validation_items, test = splits["train"], splits["validation"], splits["test"]
    print(f"{NAME} | train {len(train_items):,} | validation {len(validation_items):,} | test {len(test):,}\n")

    deep_neural_network = make_predictor(train(train_items, validation_items))
    return evaluate(deep_neural_network, test)


if __name__ == "__main__":
    print(run())
