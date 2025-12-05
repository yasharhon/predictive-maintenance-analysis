from src.data.load import load_similarity_data, load_survival_data

from argparse import ArgumentParser
from polars import col
from scipy.optimize import fsolve
from scipy.stats import weibull_min, ecdf
import matplotlib.pyplot as plt
import numpy as np

def survival_main():
    data = load_survival_data()

    time = data["TIME"]
    event = data["Event"]

    # Fit data
    failed_times = time.filter(event == 1)
    weib_fit = weibull_min.fit(failed_times, floc=0)

    # Notify of censoring rate
    print(
        f"Censoring rate: {(len(time) - len(failed_times))/len(time) * 100}%")

    # Histogram of time with fit
    plot_times = np.linspace(failed_times.min(), failed_times.max())
    plot_dist = weibull_min.pdf(plot_times, *weib_fit)

    fig, ax = plt.subplots()
    ax.set_title("Distribution")
    ax.hist(time, density=True)
    ax.plot(plot_times, plot_dist)

    # Survivor function
    sf = lambda t: weibull_min.sf(t, *weib_fit)
    plot_sf = sf(plot_times)

    fig_sf, ax_sf = plt.subplots()
    ax_sf.set_title("Survivor function")
    ax_sf.plot(plot_times, plot_sf)

    # RUL estimation
    t_current = failed_times.mean()
    fail_thres = 0.7
    rul_solve = lambda t: sf(t) - (1 - fail_thres)
    t_RUL = fsolve(rul_solve, x0=t_current) - t_current

    print(f"RUL: {t_RUL}")

    ax.axvline(t_current + t_RUL, c="r")
    ax_sf.axvline(t_current + t_RUL, c="r")

    # Calculate ECDF with confidence interval
    ecdf_res = ecdf(failed_times.to_list())
    plot_sf = ecdf_res.sf.evaluate(plot_times)
    ecdf_ci = ecdf_res.sf.confidence_interval()

    fig_ecdf, ax_ecdf = plt.subplots()
    ax_ecdf.plot(plot_times, plot_sf, ecdf_res.cdf.quantiles,
                 ecdf_ci.low.probabilities, ecdf_res.cdf.quantiles,
                 ecdf_ci.high.probabilities)
    ax_ecdf.legend(["ESF", "Lower limit", "Upper limit"])

    # Calculate RUL from ECDF
    if (np.where(plot_sf <= 1 - fail_thres)[0].shape[0] == 0):
        print(f"Could not find RUL with failure threshold {fail_thres}")
    else:
        t_RUL_e = plot_times[np.where(plot_sf <= 1 - fail_thres)[0][0]] - t_current
        print(f"Empirical RUL: {t_RUL_e}")
        ax_ecdf.axvline(t_current + t_RUL_e, c="r")

def similarity_main():
    data = load_similarity_data()
    ASSET_ID_COLUMN = "AssetID"
    HI_COLUMN = "HI"
    TIME_COLUMN = "TIME"

    current_time = 120
    k = 5

    asset_ids = data[ASSET_ID_COLUMN].unique().to_list()
    target_asset = asset_ids[-1]

    other_assets = asset_ids[:-1]

    data_pivoted = (
        data
        .filter(
            col(TIME_COLUMN).max().over(ASSET_ID_COLUMN) >= current_time
        )
        .pivot(on=ASSET_ID_COLUMN, index=TIME_COLUMN, values=HI_COLUMN)
    )

    msq_vals = (
        data_pivoted
        .filter(
            col(TIME_COLUMN) <= current_time
        )
        .select(
            [
                (col(str(target_asset)) - col(str(other)))
                .pow(2)
                .mean()
                .sqrt()
                .alias(f"dist_{other}")
                for other in other_assets
            ]
        )
    )

def main(do_survival: bool, do_similarity):
    if do_survival:
        survival_main()

    if do_similarity:
        similarity_main()

    plt.show()


if __name__ == "__main__":
    parser = ArgumentParser(
                    prog='ProgramName',
                    description='What the program does',
                    epilog='Text at the bottom of help'
    )

    parser.add_argument('-sur', '--survival',
                    action='store_true')
    parser.add_argument('-sim', '--similarity',
                    action='store_true')

    args = parser.parse_args()

    main(args.survival, args.similarity)
