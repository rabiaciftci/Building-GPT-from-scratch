"""
Small matplotlib helpers for Assignment 4.

Kept in their own module (rather than added to evaluation.py) so that
evaluation.py -- reused unchanged from Assignment 2 -- never has to change,
and so run_experiments.py / assignment4.ipynb don't each re-implement the
same plotting code.
"""
import matplotlib.pyplot as plt


def plot_loss_curve(history, title, save_path=None):
    """Plot train/val loss vs. step for a history dict with
    'steps', 'train_loss', 'val_loss' (as returned by gpt.train() and
    neural_ngram.train_neural_ngram())."""
    plt.figure(figsize=(6, 4))
    plt.plot(history["steps"], history["train_loss"], label="train loss")
    plt.plot(history["steps"], history["val_loss"], label="val loss")
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()


def plot_metric_vs_x(x_values, y_series, xlabel, ylabel, title,
                      x_log=False, save_path=None):
    """
    Plot one or more metric curves against a shared x axis.

    y_series : dict {label: [values...]} (each aligned with x_values) for a
        legend with multiple lines, or a single flat list of values for one
        unlabeled line.
    """
    plt.figure(figsize=(6, 4))
    if isinstance(y_series, dict):
        for label, y_values in y_series.items():
            plt.plot(x_values, y_values, marker="o", label=label)
        plt.legend()
    else:
        plt.plot(x_values, y_series, marker="o")
    if x_log:
        plt.xscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()


def plot_hparam_pair(nl_x, nl_y, lr_x, lr_y, save_path=None):
    """Two side-by-side subplots for Experiment 2 (n_layer, learning rate)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(nl_x, nl_y, marker="o")
    axes[0].set_xlabel("n_layer")
    axes[0].set_ylabel("validation perplexity per character")
    axes[0].set_title("Effect of n_layer")

    axes[1].plot(lr_x, lr_y, marker="o", color="tab:orange")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("learning rate (log scale)")
    axes[1].set_ylabel("validation perplexity per character")
    axes[1].set_title("Effect of learning rate")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()
