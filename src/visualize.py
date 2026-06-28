import pandas as pd
import matplotlib.pyplot as plt

import config as cfg


def plot_loss(history):

    plt.figure(figsize=(8,5))

    plt.plot(history["epoch"], history["train_loss"], label="Train Loss")
    plt.plot(history["epoch"], history["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Training vs Validation Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(cfg.LOSS_CURVE_PATH)

    plt.close()


def plot_accuracy(history):

    plt.figure(figsize=(8,5))

    plt.plot(history["epoch"], history["train_acc"], label="Train Accuracy")
    plt.plot(history["epoch"], history["val_acc"], label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.title("Training vs Validation Accuracy")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(cfg.ACCURACY_CURVE_PATH)

    plt.close()


def main():

    history = pd.read_csv(cfg.HISTORY_PATH)

    plot_loss(history)

    plot_accuracy(history)

    print("Training curves saved successfully.")


if __name__ == "__main__":
    main()