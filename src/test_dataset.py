from dataset import get_dataloaders


def main():

    train_loader, val_loader, test_loader = get_dataloaders()

    print("=" * 50)

    print("Train batches :", len(train_loader))
    print("Validation batches :", len(val_loader))
    print("Test batches :", len(test_loader))

    print("=" * 50)

    images, labels = next(iter(train_loader))

    print("Image Tensor Shape :", images.shape)
    print("Label Tensor Shape :", labels.shape)

    print("=" * 50)

    print("First 10 Labels")

    print(labels[:10])

    print("=" * 50)


if __name__ == "__main__":
    main()