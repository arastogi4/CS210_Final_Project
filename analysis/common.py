"""Paths and plotting helpers."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
NAMES = {'ceas':'CEAS','enron':'Enron','ling':'Ling-Spam','nazario':'Nazario','nigerian_fraud':'Nigerian Fraud','spamassassin':'SpamAssassin'}
MODELS = {'lr':'Logistic regression','nb':'Naive Bayes','rf':'Random forest'}

def read(name):
    return pd.read_csv(RESULTS / name)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / (name + '.png'), dpi=250, bbox_inches='tight')
    plt.close(fig)
    print('Saved', name)

def bars(data, title, ylabel, name, stacked=False):
    ax = data.plot.bar(figsize=(10,5), stacked=stacked, rot=20)
    ax.set(title=title, ylabel=ylabel, xlabel='')
    ax.grid(axis='y', alpha=.2)
    save(ax.figure, name)
