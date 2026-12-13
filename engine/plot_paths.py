from pathlib import Path


def plot_path(filename):
    """Keep generated plots together in the working directory."""
    directory = Path("plots")
    directory.mkdir(exist_ok=True)
    return directory / Path(filename).name
