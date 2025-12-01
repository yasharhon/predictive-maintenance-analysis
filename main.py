from src.data.load import load_data

from scipy.stats import weibull_min
import matplotlib.pyplot as plt
import numpy as np

def main():
    data = load_data()

    time = data["TIME"]
    event = data["Event"]

    # Fit data
    failed_times = time.filter(event == 1)
    weib_fit = weibull_min.fit(failed_times, floc=0)

    # Histogram of time with fit
    plot_times = np.linspace(failed_times.min(), failed_times.max())
    plot_dist = weibull_min.pdf(plot_times, *weib_fit)

    fig, ax = plt.subplots()
    ax.hist(time, density=True)
    ax.plot(plot_times, plot_dist)
    plt.show()

if __name__ == "__main__":
    main()
