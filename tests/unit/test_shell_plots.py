"""Plots are captured however the generated code builds its figure.

Uses a real Jupyter kernel (a few seconds, no network).
"""

import base64
import io

import pytest
from PIL import Image

from flowco.pythonshell.shell import PythonShell


def height(plot: str) -> int:
    """Flowco stacks every figure a cell shows into one image, top to bottom,
    so a figure shown twice doubles the height."""
    return Image.open(io.BytesIO(base64.b64decode(plot.split(",", 1)[1]))).height


@pytest.fixture(scope="module")
def shell():
    from flowco.session.session import session
    from flowco.util.config import Config
    from flowco.util.output import Output

    session.set(config=Config(), output=Output())
    s = PythonShell()
    yield s
    s.close()


@pytest.mark.parametrize(
    "code",
    [
        # Regression: newer models write this; the figure isn't managed by
        # pyplot, so the inline backend never showed it.
        "fig = plt.Figure()\nax = fig.subplots()\nsns.histplot(x=np.random.randn(50), ax=ax)",
        "from matplotlib.figure import Figure\nf = Figure()\nf.add_subplot().plot([1, 2])",
        "fig, ax = plt.subplots()\nax.plot([1, 2])",
        "plt.plot([1, 2])\nplt.show()",
    ],
    ids=["plt.Figure", "Figure-class", "plt.subplots", "plt.show"],
)
def test_plot_captured_exactly_once(shell, code, one_figure_height):
    plot = shell.run(code).plot
    assert plot.startswith("data:image/png;base64,")
    # Regression: pyplot figures were shown by the inline backend and then
    # again by the unmanaged-figure check, giving a duplicate plot.
    assert height(plot) == pytest.approx(one_figure_height, abs=2)


@pytest.fixture(scope="module")
def one_figure_height(shell):
    # Same default figure size as the cases above.
    return height(shell.run("plt.figure()\nplt.plot([0, 1])\nplt.show()").plot)


def test_two_figures_both_shown_once(shell, one_figure_height):
    plot = shell.run(
        "fig, ax = plt.subplots()\nax.plot([1])\n"
        "g = plt.Figure()\ng.subplots().plot([2])"
    ).plot
    assert height(plot) == pytest.approx(2 * one_figure_height, abs=4)


def test_seaborn_on_pyplot_axes_once(shell, one_figure_height):
    plot = shell.run("sns.scatterplot(x=[1, 2, 3], y=[3, 1, 2])").plot
    assert height(plot) == pytest.approx(one_figure_height, abs=2)


def test_plot_inside_function_returning_none(shell):
    shell.run(
        "def plot_it() -> None:\n"
        "    fig = plt.Figure()\n"
        "    fig.subplots().plot([3, 1, 2])\n"
    )
    assert shell.run("result = plot_it()").plot


@pytest.mark.parametrize("code", ["x = 1", "f = plt.Figure()"], ids=["no-plot", "empty-figure"])
def test_no_plot(shell, code):
    assert shell.run(code).plot is None


def test_figure_shown_once_not_repeated(shell):
    shell.run("fig = plt.Figure()\nfig.subplots().plot([1])")
    assert shell.run("y = 2").plot is None


def test_expression_value_still_captured(shell):
    assert shell.run("1 + 41").outputs == ["42"]
