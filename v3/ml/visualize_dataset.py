
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "datasets"
    / "posture_dataset_v1.csv"
)

FIGURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "figures"
)

DEVIATION_COLUMNS = [
    "neck_deviation",
    "arm_deviation",
    "head_deviation",
]

POSTURE_ORDER = [
    "neutral",
    "forward_head",
    "slouched",
]


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


def plot_deviation_distributions(df):
    """Create individual box plots for posture deviations."""

    FIGURES_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    for feature in DEVIATION_COLUMNS:

        plt.figure(figsize=(9, 6))

        data = [
            df.loc[
                df["posture_label"] == posture,
                feature,
            ].dropna()
            for posture in POSTURE_ORDER
        ]

        plt.boxplot(
            data,
            tick_labels=POSTURE_ORDER,
            showmeans=True,
        )

        plt.title(
            f"{feature.replace('_', ' ').title()} by Posture"
        )

        plt.xlabel("Posture")
        plt.ylabel("Deviation (degrees)")
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        output_path = (
            FIGURES_PATH / f"{feature}_boxplot.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
        )

        plt.close()

        print(f"Saved: {output_path}")


def plot_feature_scatter(df):
    """Plot neck deviation against arm deviation."""

    FIGURES_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(figsize=(9, 6))

    for posture in POSTURE_ORDER:
        posture_data = df[
            df["posture_label"] == posture
        ]

        plt.scatter(
            posture_data["neck_deviation"],
            posture_data["arm_deviation"],
            label=posture,
            alpha=0.7,
            s=35,
        )

    plt.title("Neck Deviation vs Arm Deviation")

    plt.xlabel("Neck Deviation (degrees)")
    plt.ylabel("Arm Deviation (degrees)")

    plt.legend(title="Posture")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_path = (
        FIGURES_PATH / "neck_vs_arm_scatter.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    print(f"Saved: {output_path}")


def plot_subject_scatter(df):
    """Compare posture measurements across subjects."""

    FIGURES_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    posture_colors = {
        "neutral": "tab:blue",
        "forward_head": "tab:orange",
        "slouched": "tab:green",
    }

    subject_markers = {
        "subject_001": "o",
        "subject_002": "^",
    }

    plt.figure(figsize=(11, 7))

    for posture in POSTURE_ORDER:
        for subject, marker in subject_markers.items():

            subset = df[
                (df["posture_label"] == posture)
                & (df["subject_id"] == subject)
            ]

            plt.scatter(
                subset["neck_deviation"],
                subset["arm_deviation"],
                color=posture_colors[posture],
                marker=marker,
                label=f"{posture} - {subject}",
                alpha=0.7,
                s=45,
            )

    plt.title("Neck vs Arm Deviation by Subject")

    plt.xlabel("Neck Deviation (degrees)")
    plt.ylabel("Arm Deviation (degrees)")

    plt.legend(title="Posture - Subject")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_path = (
        FIGURES_PATH / "subject_comparison_scatter.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    print(f"Saved: {output_path}")



if __name__ == "__main__":
    df = load_dataset()

    plot_deviation_distributions(df)
    plot_feature_scatter(df)
    plot_subject_scatter(df)

    print("\nVisualization complete.")
