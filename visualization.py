# visualization.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable

def plot_paths(paths, strike, spot_price, barrier, filename='price_paths.png'):
    """Plots a subset of asset paths and key levels."""
    fig = plt.figure(figsize=(16, 6))
    ax = plt.gca()
    ax.plot(paths[:, ::max(1, paths.shape[1] // 50)], linewidth=0.8)
    ax.grid(True)
    ax.set_xlabel('Time Steps')
    ax.set_ylabel('Asset Price')
    ax.axhline(strike, color='r', ls='dashed', lw=2, label='Strike Price')
    ax.axhline(barrier, color='orange', ls=':', lw=2, label='Barrier Level')
    ax.scatter(0, spot_price, c='black', marker='x', s=100, zorder=3, label='Start Price')
    ax.set_title('Simulated Asset Price Paths (Geometric Brownian Motion)')
    ax.legend()
    
    divider = make_axes_locatable(ax)
    ax_dist = divider.append_axes("right", size="24%", pad=0.1)
    n, bins, patches = ax_dist.hist(paths[-1], bins=200, orientation='horizontal', density=True, color='gray', alpha=0.6)
    for i in range(len(patches)):
        bin_center = (bins[i] + bins[i+1]) / 2
        if bin_center >= strike:
            patches[i].set_facecolor('blue')
        patches[i].set_alpha(0.7)
    ax_dist.axhline(strike, color='r', ls='dashed', lw=2)
    ax_dist.set_ylim(ax.get_ylim())
    ax_dist.set_xlabel('Final Price Distribution')
    ax_dist.set_yticklabels([])
    ax_dist.grid(True)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close(fig)
    print(f"Path plot saved as '{filename}'")

def plot_pnl(pnl, premium, filename='hedging_pnl.png'):
    """Plots the distribution of the hedging P&L."""
    plt.figure(figsize=(10, 6))
    sns.histplot(pnl, kde=True, bins=50)
    plt.axvline(premium, color='r', ls='dashed', lw=2, label=f'Initial Premium ({premium:.2f})')
    plt.title('Distribution of Hedging P&L')
    plt.xlabel('Final Profit & Loss')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"P&L plot saved as '{filename}'")