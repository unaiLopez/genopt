"""
Interactive figures of an optimization (`pip install genopt[plot]`).

    from genopt.visualization import Visualizer
    viz = Visualizer(results)
    viz.convergence().show()
    viz.report('report.html')
"""
try:
    import plotly.graph_objects as go
except ImportError as error:  # pragma: no cover - exercised with a blocked import in the tests
    raise ImportError('genopt.visualization needs plotly: pip install genopt[plot]') from error

from typing import List, Optional

from genopt.results import Results
from genopt.visualization.convergence import convergence
from genopt.visualization.evolution_tree import evolution_tree
from genopt.visualization.parameter_evolution import parameter_evolution
from genopt.visualization.pareto_front import pareto_front
from genopt.visualization.report import REPORT_TITLE, build_report

__all__ = ['Visualizer']


class Visualizer:
    """
    Figures of the `Results` of an optimization. Every method returns a `plotly.graph_objects.Figure`.
    """

    def __init__(self, results: Results):
        if results.history_dataframe.empty:
            raise ValueError('The results are empty: run an optimization first.')
        self.results = results

    @property
    def is_multiple_objective(self) -> bool:
        return not isinstance(self.results.direction, str)

    def convergence(self, x: str = 'generation', title: Optional[str] = None) -> go.Figure:
        """Best score so far and the middle half of the population, per generation (x='generation') or evaluation (x='evaluations')."""
        return convergence(self.results, x, title)

    def pareto_front(self, title: Optional[str] = None) -> go.Figure:
        """Non dominated solutions (multiple objective only): 2D or 3D scatter, parallel coordinates for more objectives."""
        return pareto_front(self.results, title)

    def parameter_evolution(self, title: Optional[str] = None) -> go.Figure:
        """One small chart per param (up to 12) with its value in the best solution, generation by generation."""
        return parameter_evolution(self.results, title)

    def evolution_tree(self, animate: bool = True, title: Optional[str] = None) -> go.Figure:
        """Ancestry of the chosen solution. With `animate`, a play button and a slider reveal it generation by generation."""
        return evolution_tree(self.results, animate, title)

    def report(self, path: str, plotlyjs: str = 'inline', title: Optional[str] = None) -> str:
        """Writes one self-contained HTML page with every figure and returns its path. plotlyjs: 'inline' or 'cdn'."""
        figures: List[go.Figure] = [self.convergence()]
        if self.is_multiple_objective:
            figures.append(self.pareto_front())
        figures += [self.parameter_evolution(), self.evolution_tree()]
        return build_report(self.results, figures, path, plotlyjs, title or REPORT_TITLE)
