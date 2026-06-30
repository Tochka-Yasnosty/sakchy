import argparse

from datamodules.brain import validate_manifest


def main():
    parser = argparse.ArgumentParser(description="Validate a preprocessed head CT manifest.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--manifest_name", default="manifest.csv")
    args = parser.parse_args()
    summary = validate_manifest([args.data_dir], args.manifest_name)
    print(summary)


if __name__ == "__main__":
    main()
