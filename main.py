import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.stats import skew
import os
import seaborn as sns

# LOAD DATA

def load_data(filepath):

    try:
        df = pd.read_csv(filepath)

        print("Dataset loaded successfully!")
        print("Dataset Shape:", df.shape)

        return df

    except FileNotFoundError:

        print("Error: Dataset file not found.")
        return None

# CLEAN DATA

def clean_data(df):

    # Remove missing values
    df = df.dropna()

    # Remove duplicates
    df = df.drop_duplicates()

    # Save cleaned dataset
    df.to_csv(
        "data/dataset_cleaned.csv",
        index=False
    )

    print("Dataset cleaned successfully!")
    print("Cleaned Dataset Shape:", df.shape)

    return df

# FILTER DATA

def filter_data(df):

    # Unique filtering condition
    df_filtered = df[
        (df["vehicle_speed"] > 60) &
        (df["road_surface_index"] > 0.3)
    ]

    print("Data filtered successfully!")
    print("Filtered Dataset Shape:",
          df_filtered.shape)

    return df_filtered

# DESCRIPTIVE STATISTICS

def descriptive_statistics(df):

    steering_angle = df[
        "steering_angle"
    ].to_numpy()

    wheel_load = df[
        "wheel_load"
    ].to_numpy()

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    print("\nSTEERING ANGLE")

    print("Mean:",
          np.mean(steering_angle))

    print("Median:",
          np.median(steering_angle))

    print("Standard Deviation:",
          np.std(steering_angle))

    print("Variance:",
          np.var(steering_angle))

    print("Skewness:",
          skew(steering_angle))


    print("\nWHEEL LOAD")

    print("Mean:",
          np.mean(wheel_load))

    print("Median:",
          np.median(wheel_load))

    print("Standard Deviation:",
          np.std(wheel_load))

    print("Variance:",
          np.var(wheel_load))

    print("Skewness:",
          skew(wheel_load))

# CORRELATION ANALYSIS

def correlation_analysis(df):

    steering_angle = df[
        "steering_angle"
    ].to_numpy()

    wheel_load = df[
        "wheel_load"
    ].to_numpy()

    correlation = np.corrcoef(
        steering_angle,
        wheel_load
    )[0,1]

    print("\n========== CORRELATION ANALYSIS ==========")

    print("Correlation Coefficient:",
          correlation)

# COMPARATIVE ANALYSIS

def comparative_analysis(df):

    low_speed = df[
        df["vehicle_speed"] < 100
    ]

    high_speed = df[
        df["vehicle_speed"] >= 100
    ]

    print("\n========== COMPARATIVE ANALYSIS ==========")

    print("\nLOW-SPEED DRIVING")

    print("Mean Wheel Load:",
          np.mean(low_speed["wheel_load"]))

    print("Variance:",
          np.var(low_speed["wheel_load"]))


    print("\nHIGH-SPEED DRIVING")

    print("Mean Wheel Load:",
          np.mean(high_speed["wheel_load"]))

    print("Variance:",
          np.var(high_speed["wheel_load"]))

# SCATTER PLOT

def scatter_plot(df):

    plt.figure(figsize=(8,5))

    plt.scatter(
        df["steering_angle"],
        df["wheel_load"],
        color="pink"
    )

    plt.xlabel("Steering Angle")
    plt.ylabel("Wheel Load")

    plt.title(
        "Wheel Load vs Steering Angle"
    )

    plt.savefig(
        "outputs/scatter_plot.png"
    )

    plt.close()

    print("Scatter plot saved.")

# HISTOGRAM

def histogram_plot(df):

    plt.figure(figsize=(8,5))

    plt.hist(
        df["wheel_load"],
        bins=20,
        color="pink"
    )

    plt.xlabel("Wheel Load")
    plt.ylabel("Frequency")

    plt.title(
        "Wheel Load Distribution"
    )

    plt.savefig(
        "outputs/histogram.png"
    )

    plt.close()

    print("Histogram saved.")

# BOXPLOT

def boxplot(df):

    plt.figure(figsize=(8,5))

    plt.boxplot(df["wheel_load"])

    plt.title(
        "Wheel Load Boxplot"
    )

    plt.savefig(
        "outputs/boxplot.png"
    )

    plt.close()

    print("Boxplot saved.")

# TREND ANALYSIS

def trend_analysis(df):

    steering_angle = df["steering_angle"]
    wheel_load = df["wheel_load"]

    # Sort values
    sorted_indices = np.argsort(steering_angle)

    x_sorted = steering_angle.iloc[sorted_indices]
    y_sorted = wheel_load.iloc[sorted_indices]

    # Polynomial trend line
    z = np.polyfit(
        x_sorted,
        y_sorted,
        1
    )

    p = np.poly1d(z)

    plt.figure(figsize=(8,5))

    # Scatter points
    plt.scatter(
        x_sorted,
        y_sorted
    )

    # Smooth trend line
    plt.plot(
        x_sorted,
        p(x_sorted),
        color="pink",
        linewidth=3
    )

    plt.xlabel("Steering Angle")
    plt.ylabel("Wheel Load")

    plt.title("Trend Analysis")

    plt.savefig(
        "outputs/trend_analysis.png"
    )

    plt.close()

    print("Trend analysis graph saved.")

# HEATMAP

def heatmap(df):

    correlation_matrix = df.corr(
        numeric_only=True
    )

    plt.figure(figsize=(8,6))

    plt.imshow(
        correlation_matrix,
        cmap="rocket",
        aspect="auto"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation_matrix.columns)),
        correlation_matrix.columns,
        rotation=90
    )

    plt.yticks(
        range(len(correlation_matrix.columns)),
        correlation_matrix.columns
    )

    plt.title(
        "Correlation Heatmap"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/heatmap.png"
    )

    plt.close()

    print("Heatmap saved.")

# ANIMATION

def speed_animation(df):

    vehicle_speed = df[
        "vehicle_speed"
    ].to_numpy()

    fig, ax = plt.subplots()

    x = []
    y = []

    def animate(i):

        x.append(i)
        y.append(vehicle_speed[i])

        ax.clear()

        ax.plot(
            x,
            y,
            color="pink"
        )

        ax.set_title(
            "Vehicle Speed Animation"
        )

        ax.set_xlabel("Sample")
        ax.set_ylabel("Speed")


    ani = FuncAnimation(
        fig,
        animate,
        frames=100,
        interval=100
    )

    ani.save(
        "outputs/speed_animation.gif",
        writer="pillow"
    )

    plt.close()

    print("Speed animation saved.")

# SECOND ANIMATION

def steering_animation(df):

    steering_angle = df[
        "steering_angle"
    ].to_numpy()

    fig, ax = plt.subplots()

    x = []
    y = []

    def animate(i):

        x.append(i)
        y.append(steering_angle[i])

        ax.clear()

        ax.plot(
            x,
            y,
            color="pink"
        )

        ax.set_title(
            "Steering Angle Animation"
        )

        ax.set_xlabel("Sample")
        ax.set_ylabel("Steering Angle")


    ani = FuncAnimation(
        fig,
        animate,
        frames=100,
        interval=100
    )

    ani.save(
        "outputs/steering_animation.gif",
        writer="pillow"
    )

    plt.close()

    print("Steering animation saved.")

# MAIN FUNCTION

def main():

    # Create outputs folder if missing
    os.makedirs("outputs",
                exist_ok=True)

    os.makedirs("data",
                exist_ok=True)

    # Load dataset
    df = load_data(
        "data/dataset_original.csv"
    )

    if df is None:
        return

    # Clean dataset
    df = clean_data(df)

    # Filter dataset
    df = filter_data(df)

    # Statistical analysis
    descriptive_statistics(df)

    # Correlation analysis
    correlation_analysis(df)

    # Comparative analysis
    comparative_analysis(df)

    # Static visualizations
    scatter_plot(df)

    histogram_plot(df)

    boxplot(df)

    trend_analysis(df)

    heatmap(df)

    # Animations
    speed_animation(df)

    steering_animation(df)

    print("\nPipeline execution completed!")

# RUN PROGRAM

if __name__ == "__main__":
    main()