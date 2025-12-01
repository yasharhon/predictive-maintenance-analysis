from src.data.load import load_data
import matplotlib.pyplot as plt

def main():
    data = load_data()

    time = data["TIME"]
    event = data["Event"]

    # Histogram of time
    fig, ax = plt.subplots()
    ax.hist(time)
    plt.show()

if __name__ == "__main__":
    main()
