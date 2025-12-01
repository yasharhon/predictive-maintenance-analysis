from src.data.load import load_data

def main():
    data = load_data()

    print(data.head())

if __name__ == "__main__":
    main()
