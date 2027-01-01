"""Vanilla neural network on the bag of words: 8 linear layers with ReLU between them (PyTorch).

    python -m training.neural_network.vanilla_neural_network    # (from src/) train, validate, save, evaluate
    run()                                       # the same from a notebook; returns the evaluation metrics
    load()                                      # the saved model: neural_network(item) -> price in dollars

The network learns from 100% of the train split and is checked on 100% of the validation split after each
epoch. The test split is only used at the end, by the global evaluation (hub.evaluate).
"""

from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from hub.evaluate import Predictor, evaluate
from training.data import load_items

NAME = "Vanilla Neural Network"
SAVED_PATH = Path(__file__).parent / "saved" / "vanilla_neural_network.pt"      # git-ignored

N_FEATURES = 5_000                                  # columns in the bag of words = inputs of the network
EPOCHS = 2                                          # full passes over the train split
BATCH_SIZE = 64                                     # items seen before each weight update
LEARNING_RATE = 0.001
SEED = 42                                           # same starting weights and shuffling every run

# A fixed formula maps each word to a column, so there is nothing to fit: train, validation and test
# all go through this same vectorizer.
vectorizer = HashingVectorizer(n_features=N_FEATURES, stop_words="english", binary=True)


class NeuralNetwork(nn.Module):
    """N_FEATURES word columns -> 128 -> 64 (x6) -> 1 price."""

    def __init__(self, input_size: int = N_FEATURES):
        super().__init__()
        self.layer1 = nn.Linear(input_size, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, 64)
        self.layer4 = nn.Linear(64, 64)
        self.layer5 = nn.Linear(64, 64)
        self.layer6 = nn.Linear(64, 64)
        self.layer7 = nn.Linear(64, 64)
        self.layer8 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        x = self.relu(self.layer4(x))
        x = self.relu(self.layer5(x))
        x = self.relu(self.layer6(x))
        x = self.relu(self.layer7(x))
        return self.layer8(x)                       # no ReLU on the output: it is the price itself


def to_X(items: list[dict]) -> torch.Tensor:
    """Item texts -> tensor, one row per item and one column per word slot."""
    return torch.from_numpy(vectorizer.transform([item["text"] for item in items]).toarray()).float()


def to_y(items: list[dict]) -> torch.Tensor:
    """Item prices -> tensor, one row per item and a single column."""
    return torch.tensor([[item["price"]] for item in items], dtype=torch.float32)


def train(train_items: list[dict], validation_items: list[dict], save: bool = True) -> NeuralNetwork:
    """Learn from every train item, check on every validation item after each epoch (and save the model)."""
    torch.manual_seed(SEED)
    loader = DataLoader(TensorDataset(to_X(train_items), to_y(train_items)), batch_size=BATCH_SIZE, shuffle=True)
    X_val, y_val = to_X(validation_items), to_y(validation_items)

    model = NeuralNetwork()
    print(f"{sum(p.numel() for p in model.parameters()):,} weights to learn")
    loss_function = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch_X, batch_y in tqdm(loader, desc=f"epoch {epoch}/{EPOCHS}", leave=False):
            optimizer.zero_grad()                       # forget the previous batch
            loss = loss_function(model(batch_X), batch_y)   # 1. predict  2. measure the error
            loss.backward()                             # 3. each weight's share of the error
            optimizer.step()                            # 4. adjust the weights
            total += loss.item() * len(batch_X)

        model.eval()
        with torch.no_grad():                           # validation: predict only, no learning
            val_loss = loss_function(model(X_val), y_val).item()
        print(f"epoch {epoch}/{EPOCHS} | train RMSE ${np.sqrt(total / len(train_items)):,.2f} "
              f"| validation RMSE ${np.sqrt(val_loss):,.2f}")

    if save:
        SAVED_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), SAVED_PATH)
        print(f"✅ saved to {SAVED_PATH}")
    return model


def make_predictor(model: NeuralNetwork) -> Predictor:
    """The function hub.evaluate calls: neural_network(item) -> price in dollars."""
    model.eval()

    def neural_network(item: dict) -> float:
        with torch.no_grad():
            return max(0.0, model(to_X([item])).item())

    neural_network.name = NAME                          # the title of the evaluation graph
    return neural_network


def load() -> Predictor:
    """The saved model (run this script first); neural_network(item) -> price in dollars."""
    if not SAVED_PATH.exists():
        raise FileNotFoundError(f"no trained model at {SAVED_PATH}: "
                                "run python -m training.neural_network.vanilla_neural_network (from src/) first")
    model = NeuralNetwork()
    model.load_state_dict(torch.load(SAVED_PATH, weights_only=True))
    return make_predictor(model)


def run(lite: bool = False) -> dict:
    """Train on the train split, check on the validation split, save, then evaluate on the test split."""
    splits = load_items(lite=lite)
    train_items, validation_items, test = splits["train"], splits["validation"], splits["test"]
    print(f"{NAME} | train {len(train_items):,} | validation {len(validation_items):,} | test {len(test):,}\n")

    neural_network = make_predictor(train(train_items, validation_items))
    return evaluate(neural_network, test)


if __name__ == "__main__":
    print(run())
