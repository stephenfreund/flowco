"""Plots are captured however the generated code builds its figure.

Uses a real Jupyter kernel (a few seconds, no network).
"""

import pytest

from flowco.pythonshell.shell import PythonShell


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
def test_plot_captured(shell, code):
    assert shell.run(code).plot.startswith("data:image/png;base64,")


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
