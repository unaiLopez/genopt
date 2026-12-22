"""The look of every figure: one calm, editorial plotly template and a small colorblind-safe palette."""
import plotly.graph_objects as go
import plotly.io as pio

INDIGO = '#3B4CCA'  # Primary series.
TEAL = '#0F9D8A'  # Secondary series.
AMBER = '#F59E0B'  # The chosen solution.
GRAY = '#9CA3AF'
INK = '#111827'
MUTED = '#6B7280'
GRID = '#ECEEF1'
BAND = 'rgba(59, 76, 202, 0.12)'  # Population band.
# Sequential scale for magnitudes (generation, fitness): light to dark indigo-blue, darker is more.
SEQUENTIAL = [[0.0, '#C7D2FE'], [0.5, '#5B6BD6'], [1.0, '#1E3A8A']]
FONT = 'Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif'
TEMPLATE_NAME = 'genopt'


def _axis(grid: bool) -> dict:
    font = dict(size=12, color=MUTED)
    return dict(showline=False, zeroline=False, showgrid=grid, gridcolor=GRID, gridwidth=1, ticks='outside', ticklen=4,
                tickcolor=GRID, tickfont=font, title=dict(font=font), automargin=True)


def _build_template() -> go.layout.Template:
    scene_axis = dict(showline=False, zeroline=False, showgrid=True, gridcolor=GRID, backgroundcolor='white',
                      tickfont=dict(size=11, color=MUTED), title=dict(font=dict(size=12, color=MUTED)))
    title = dict(font=dict(size=18, color=INK), x=0.0, xanchor='left', y=0.96, yanchor='top', yref='container',
                 pad=dict(l=24))
    hoverlabel = dict(bgcolor='white', bordercolor='#D1D5DB', font=dict(family=FONT, size=12, color=INK))
    legend = dict(orientation='h', x=0, xanchor='left', y=1.0, yanchor='bottom', bgcolor='rgba(0,0,0,0)', borderwidth=0,
                  font=dict(size=12, color=MUTED))
    layout = go.Layout(
        font=dict(family=FONT, size=13, color=INK),
        paper_bgcolor='white',
        plot_bgcolor='white',
        colorway=[INDIGO, TEAL, AMBER, GRAY],
        margin=dict(l=70, r=40, t=96, b=64),
        title=title,
        xaxis=_axis(grid=False),
        yaxis=_axis(grid=True),
        hovermode='closest',
        hoverlabel=hoverlabel,
        legend=legend,
        scene=dict(xaxis=scene_axis, yaxis=scene_axis, zaxis=scene_axis),
    )
    return go.layout.Template(layout=layout)


pio.templates[TEMPLATE_NAME] = _build_template()


def title_text(title: str, subtitle: str) -> str:
    """Title with a one-line muted subtitle."""
    return f"<b>{title}</b><br><span style='font-size:13px;font-weight:400;color:{MUTED}'>{subtitle}</span>"


def new_layout(figure: go.Figure, title: str, subtitle: str, height: int) -> None:
    """Applies the template and the title. The raw title and subtitle are kept in `layout.meta` (used by reports)."""
    figure.update_layout(template=TEMPLATE_NAME, title_text=title_text(title, subtitle), height=height,
                         meta=dict(title=title, subtitle=subtitle))
