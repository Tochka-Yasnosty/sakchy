from argparse import ArgumentParser


class BaseHeadCTArgs:
    @staticmethod
    def add_data_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument("--batch_size", default=8, type=int)
        parser.add_argument("--dataset", default="brain", type=str)
        parser.add_argument("--target_size", default=(1, 50, 50, 50), nargs=4, type=int)
        parser.add_argument("--patch_size", default=(1, 50, 50, 50), nargs=4, type=int)
        parser.add_argument("--manifest_name", default="manifest.csv", type=str)
        return parser
