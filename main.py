from src.data.load import load_similarity_data, load_survival_data

from argparse import ArgumentParser
from polars import col, Int64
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
    ASSET_ID_COLUMN = "AssetID"
    HI_COLUMN = "HI"
    TIME_COLUMN = "TIME"
    eps = 1e-6 # Regularization constant

    current_time = 120 # Arbitrary reference time
    k = 5 # Number of references to use
    Z = 1.96 # Confidence interval parameter for 95%

    data = load_similarity_data()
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
                (
                    1 / (
                        (col(str(target_asset)) - col(str(other)))
                        .pow(2)
                        .mean()
                        .sqrt()
                        + eps
                    )
                )
                .alias(f"rdist_{other}")
                for other in other_assets
            ]
        )
    )

    # Convert the single row of scores into a sortable column
    sorted_scores = (
        msq_vals
        .unpivot(variable_name=ASSET_ID_COLUMN, value_name="rdist")
        .with_columns(
            col(ASSET_ID_COLUMN).str.strip_prefix("rdist_").cast(Int64)
        )
        .sort("rdist", descending=True)
    )

    top_k_ids = sorted_scores.head(k).get_column(ASSET_ID_COLUMN).to_list()
    top_k_scores = sorted_scores.head(k).get_column("rdist").to_numpy()

    ruls = np.zeros(k)

    for i, asset_id in enumerate(top_k_ids):
        rul = (
            data
            .filter(
                (col(ASSET_ID_COLUMN) == asset_id) & (col(HI_COLUMN).is_not_null())
            )
            .select(
                col(TIME_COLUMN).max()
            )
        )

        ruls[i] = rul.get_column(TIME_COLUMN)[0]

    rul_estimate = np.dot(ruls, top_k_scores) / np.sum(top_k_scores) - current_time
    ci_width = Z * np.std(ruls) / np.sqrt(k)

    print(f"Estimated RUL: {rul_estimate}")
    print(f"95% confidence interval: [{rul_estimate - ci_width}, {rul_estimate + ci_width}]")

    fig_hi, ax_hi = plt.subplots()
    ax_hi.set_title("HI Progression")

    time_series = data_pivoted.get_column(TIME_COLUMN)

    ax_hi.plot(
        time_series.filter(time_series <= current_time),
        data_pivoted.filter(time_series <= current_time).get_column(str(target_asset)),
        label="Target"
    )

    for i, asset_id in enumerate(top_k_ids):
        hi_data = data_pivoted.get_column(str(asset_id))

        ax_hi.plot(
            time_series.filter(hi_data.is_not_null()),
            hi_data.filter(hi_data.is_not_null()),
            label=str(asset_id),
            alpha=0.3
        )

    ax_hi.legend()
    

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
