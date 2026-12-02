import gzip
import pickle


def load_gzip_pickle(path):
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)
