import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from numpyro.diagnostics import hpdi
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "none"
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import seaborn as sns

from hbmep.dataset import make_features
from hbmep.util import site, invert_combination

logger = logging.getLogger(__name__)


def _default_response_colors(response: list[str]):
    colors = sns.color_palette(
        palette="rainbow",
        as_cmap=True,
    )(np.linspace(0, 1, len(response)))
    return dict(zip(response, list(colors)))


def _build_hue_palette(
    df: pd.DataFrame,
    hue: list[str] | None,
) -> tuple[pd.Series | None, dict]:
    if not hue:
        return None, {}

    missing = [column for column in hue if column not in df.columns]
    if missing:
        raise ValueError(f"Missing hue columns: {missing}")

    values = pd.Series(
        list(df[hue].itertuples(index=False, name=None)),
        index=df.index,
    )
    categories = values.unique().tolist()
    colors = sns.color_palette("tab10", n_colors=len(categories))
    return values, dict(zip(categories, colors))


def _get_prediction_chunk(
    predictive: dict | None,
    var: str | None,
    pred_idx,
):
    if predictive is None or var is None:
        return None
    if var not in predictive:
        return None
    return predictive[var][:, pred_idx, :]


def mep_plot(
    ax: plt.Axes,
    *,
    intensity: np.ndarray,
    mep_array: np.ndarray,
    mep_time: np.ndarray,
    mep_size_window: tuple[float, float] | None = None,
    **kw,
):
    for i in range(mep_array.shape[0]):
        x = mep_array[i, :] + intensity[i]
        if not np.isnan(x).all():
            ax.plot(x, mep_time, **kw)

    if mep_size_window is not None:
        lo, hi = mep_size_window
        padding = 0.05 * (hi - lo)

        ax.axhline(lo, color="r", linestyle="--", linewidth=1)
        ax.axhline(hi, color="r", linestyle="--", linewidth=1)
        ax.set_ylim(lo - padding, hi + padding)

    return ax


def curve_plot(
    ax: plt.Axes,
    *,
    x: np.ndarray,
    samples: np.ndarray | None = None,
    hdi_samples: np.ndarray | None = None,
    hdi_prob: float = 0.95,
    hdi_color=None,
    hdi_kw: dict | None = None,
    **kw,
) -> plt.Axes:
    order = np.argsort(x)
    x = np.asarray(x)[order]

    if samples is not None:
        sns.lineplot(
            x=x,
            y=np.mean(samples, axis=0)[order],
            ax=ax,
            **kw,
        )

    if hdi_samples is not None and hdi_prob > 0:
        band = hpdi(hdi_samples, axis=0, prob=hdi_prob)
        ax.fill_between(
            x,
            band[0, order],
            band[1, order],
            **{"color": hdi_color, "alpha": 0.10, **(hdi_kw or {})},
        )

    return ax


def posterior_plot(
    ax: plt.Axes,
    *,
    samples: np.ndarray,
    name: str,
    color,
    hdi_prob: float = 0.95,
) -> plt.Axes:
    sns.kdeplot(x=samples, ax=ax, color=color)

    ax.axvline(np.mean(samples), color=color, linewidth=1.2)

    if hdi_prob > 0:
        lo, hi = hpdi(samples, prob=hdi_prob)
        ax.axvline(lo, color=color, linestyle="--", linewidth=1)
        ax.axvline(hi, color=color, linestyle="--", linewidth=1)

    ax.set_ylabel(name, fontsize=8)
    ax.tick_params(axis="y", left=False, labelleft=False)
    return ax


def posterior_overlay(
    ax: plt.Axes,
    *,
    samples: dict[str, np.ndarray],
    color,
) -> plt.Axes:
    xlim = ax.get_xlim()
    autoscale_x = ax.get_autoscalex_on()
    overlay = inset_axes(
        ax,
        width="100%",
        height="50%",
        loc="lower left",
        bbox_to_anchor=(0, 0, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )
    overlay.sharex(ax)
    overlay.set_zorder(ax.get_zorder() + 1)
    overlay.set_facecolor("none")
    overlay.spines[["right", "left", "top", "bottom"]].set_visible(False)
    overlay.tick_params(
        axis="both",
        which="both",
        left=False,
        right=False,
        top=False,
        bottom=False,
        labelbottom=False,
        labelleft=False,
    )

    line_styles = ("-", "--", "-.", ":")
    for k, (var, values) in enumerate(samples.items()):
        sns.kdeplot(
            x=values,
            ax=overlay,
            color=color,
            linestyle=line_styles[k % len(line_styles)],
            linewidth=1,
            alpha=0.7,
            label=str(var),
        )

    ax.set_xlim(xlim)
    ax.set_autoscalex_on(autoscale_x)
    overlay.set_ylim(bottom=0)
    overlay.set_yticks([])
    overlay.set_ylabel("")
    if len(samples) > 1:
        overlay.legend(fontsize=7, loc="upper left")
    return overlay


def plotter(
    df: pd.DataFrame,
    *,
    intensity: str,
    features: list[str],
    response: list[str],
    encoder: dict[str, LabelEncoder] | None = None,

    prediction_df: pd.DataFrame | None = None,
    predictive: dict | None = None,
    predictive_vars: list[str] | tuple[str, ...] | None = (site.mu,),
    predictive_hdi_vars: list[str] | tuple[str, ...] | None = (site.obs,),
    predictive_hdi_prob: float = 0.95,

    posterior: dict | None = None,
    posterior_vars: list[str] | tuple[str, ...] | None = (site.a,),
    posterior_x_vars: list[str] | tuple[str, ...] | None = (site.a,),
    posterior_hdi_prob: float = 0.95,

    figsize: tuple[float, float] = (3.5, 2.45),
    num_rows: int = 10,
    num_columns: int = 1,

    sort_key: Callable[[tuple], object] | None = None,
    response_colors: dict[str, str] | None = None,
    hue: list[str] | None = None,

    mep_array: np.ndarray | None = None,
    mep_scale: float = 1.0,
    mep_window: tuple[float, float] | None = None,
    mep_size_window: tuple[float, float] | None = None,
    mep_response: list[str] | None = None,

    trace_kw: dict | None = None,
    scatter_kw: dict | None = None,
    curve_kw: dict | None = None,
):
    trace_kw = {
        "alpha": 0.4,
        **(trace_kw or {})
    }
    scatter_kw = {
        "legend": False,
        **(scatter_kw or {})
    }
    curve_kw = {
        "color": "k",
        "linewidth": 1,
        **(curve_kw or {})
    }

    # Page layout
    show_traces = mep_array is not None
    predictive_vars = list(dict.fromkeys(
        var for var in (predictive_vars or ())
        if predictive is not None and var in predictive
    ))
    predictive_hdi_vars = list(dict.fromkeys(
        var for var in (predictive_hdi_vars or ())
        if predictive is not None and var in predictive
    ))
    show_curves = (
        prediction_df is not None
        and bool(predictive_vars or predictive_hdi_vars)
    )
    line_styles = ("-", "--", "-.", ":")
    band_hatches = ("", "///", "xxx", "...", "+++", "ooo")
    posterior_vars = (
        [var for var in posterior_vars if var in posterior]
        if posterior is not None and posterior_vars is not None
        else []
    )
    show_posterior = bool(posterior_vars)
    posterior_x_vars = list(dict.fromkeys(
        var for var in (posterior_x_vars or ())
        if posterior is not None and var in posterior
    ))

    # Each response has a main panel, optional traces,
    # and an optional column of vertically stacked posterior densities
    kc = 1 + int(show_traces) + int(show_posterior)
    num_response = len(response)

    if num_rows < 1 or num_columns < 1:
        raise ValueError("num_rows and num_columns must be positive")

    if num_response != 1 and num_columns != 1:
        raise ValueError("num_columns > 1 requires exactly one response")

    cols_per_combination = num_response * kc
    num_cols = num_columns * cols_per_combination

    if response_colors is None:
        response_colors = _default_response_colors(response)

    missing = [name for name in response if name not in response_colors]
    if missing:
        raise ValueError(f"Missing response colors: {missing}")

    hue_values, hue_palette = _build_hue_palette(df, hue)

    # MEP traces preprocessing
    mep_time = None
    mep_size_time = None
    if show_traces:
        assert mep_array.shape[0] == df.shape[0]

        if mep_response is not None:
            idx = [mep_response.index(u) for u in response]
            mep_array = mep_array[..., idx]

        if mep_window is None:
            mep_window = [0, 1]

        normalization_window = (
            mep_window if mep_size_window is None else mep_size_window
        )
        assert (
            normalization_window[0] >= mep_window[0]
            and normalization_window[1] <= mep_window[1]
        )

        mep_time = np.linspace(*mep_window, mep_array.shape[1])
        mep_size_time = (
            (mep_time >= normalization_window[0])
            & (mep_time <= normalization_window[1])
        )
        if not mep_size_time.any():
            raise ValueError("Normalization window contains no waveform samples")

    # Combinations
    df_features = make_features(df, features=features)
    combinations = sorted(df_features.unique().tolist(), key=sort_key)
    num_combinations = len(combinations)

    # num_pages = num_combinations // num_rows + (num_combinations % num_rows > 0)
    combinations_per_page = num_rows * num_columns
    num_pages = (
        num_combinations + combinations_per_page - 1
    ) // combinations_per_page

    if show_curves:
        pred_features = make_features(prediction_df, features=features)

    figures = []

    for page in range(num_pages):
        start = page * combinations_per_page
        page_combinations = combinations[start:start + combinations_per_page]

        num_rows_current = (
            len(page_combinations) + num_columns - 1
        ) // num_columns

        fig, axes = plt.subplots(
            nrows=num_rows_current,
            ncols=num_cols,
            figsize=(num_cols * figsize[0], num_rows_current * figsize[1]),
            squeeze=False,
            gridspec_kw={
                "width_ratios": (
                    [1.0] * (kc - 1) + [0.60 if show_posterior else 1.0]
                ) * (num_response * num_columns),
            },
        )

        for index, combination in enumerate(page_combinations):
            row, column = divmod(index, num_columns)
            column_offset = column * cols_per_combination

            df_idx = df_features.isin([combination])
            curr_df = df[df_idx].reset_index(drop=True).copy()
            curr_hue = (
                hue_values.loc[df_idx].reset_index(drop=True)
                if hue_values is not None
                else None
            )

            # Normalized traces
            if show_traces:
                curr_mep = mep_array[df_idx, ...]
                max_amplitude = np.nanmax(
                    np.abs(curr_mep[:, mep_size_time, :]),
                    axis=(0, 1),
                    keepdims=True,
                )
                max_amplitude = np.where(
                    np.isfinite(max_amplitude) & (max_amplitude > 0),
                    max_amplitude,
                    1.0,
                )
                curr_mep = curr_mep / max_amplitude * mep_scale

            pred_idx = None
            curr_pred_df = None
            curve_chunks = {}
            hdi_chunks = {}

            if show_curves:
                pred_idx = pred_features.isin([combination])
                curr_pred_df = prediction_df[pred_idx].reset_index(drop=True).copy()
                curve_chunks = {
                    var: _get_prediction_chunk(predictive, var, pred_idx)
                    for var in predictive_vars
                }
                hdi_chunks = {
                    var: _get_prediction_chunk(predictive, var, pred_idx)
                    for var in predictive_hdi_vars
                }

            row_main_axes = []

            for j, response_name in enumerate(response):
                base = column_offset + j * kc
                response_color = response_colors[response_name]

                # Traces panel
                if show_traces:
                    ax_trace = axes[row, base]
                    trace_kw.update(
                        {"colors": [hue_palette[value] for value in curr_hue]}
                        if curr_hue is not None
                        else {"color": response_color}
                    )
                    mep_plot(
                        ax_trace,
                        intensity=curr_df[intensity].to_numpy(),
                        mep_array=curr_mep[..., j],
                        mep_time=mep_time,
                        mep_size_window=mep_size_window,
                        **trace_kw,
                    )
                    ax_trace.set_ylabel(response_name, fontsize=8)

                # Main panel
                main_col = base + 1 if show_traces else base
                ax_main = axes[row, main_col]
                scatter_kw.update(
                    {"hue": curr_hue, "palette": hue_palette}
                    if curr_hue is not None
                    else {"color": response_color}
                )
                sns.scatterplot(
                    ax=ax_main,
                    x=curr_df[intensity].to_numpy(),
                    y=curr_df[response_name].to_numpy(),
                    **scatter_kw,
                )
                if show_curves and not curr_pred_df.empty:
                    x_pred = curr_pred_df[intensity].to_numpy()
                    for k, var in enumerate(predictive_hdi_vars):
                        curve_plot(
                            ax_main,
                            x=x_pred,
                            hdi_samples=hdi_chunks[var][..., j],
                            hdi_prob=predictive_hdi_prob,
                            hdi_color=response_color,
                            hdi_kw={
                                "hatch": band_hatches[k % len(band_hatches)],
                                "edgecolor": response_color,
                                "linewidth": 0.5,
                                "label": f"{var} HDI",
                                "zorder": 1,
                            },
                        )
                    for k, var in enumerate(predictive_vars):
                        curve_plot(
                            ax_main,
                            x=x_pred,
                            samples=curve_chunks[var][..., j],
                            **{
                                "color": response_color,
                                "linestyle": line_styles[k % len(line_styles)],
                                "label": str(var),
                                "zorder": 2,
                                **curve_kw,
                            },
                        )
                    if (len(predictive_vars) > 1
                            or len(predictive_hdi_vars) > 1):
                        ax_main.legend(fontsize=7)
                ax_main.set_ylabel(response_name if not show_traces else "", fontsize=8)
                row_main_axes.append(ax_main)

                if posterior_x_vars:
                    x_samples = {}
                    for var in posterior_x_vars:
                        values = np.asarray(posterior[var])
                        x_samples[var] = (
                            values[(slice(None), *combination, j)]
                            if features
                            else values[:, j]
                        )
                    posterior_overlay(
                        ax_main,
                        samples=x_samples,
                        color=response_color,
                    )

                # Posterior panel
                if show_posterior:
                    posterior_col = base + 2 if show_traces else base + 1
                    placeholder = axes[row, posterior_col]
                    subplot_spec = placeholder.get_subplotspec()
                    placeholder.remove()

                    posterior_grid = subplot_spec.subgridspec(
                        nrows=len(posterior_vars),
                        ncols=1,
                        hspace=0.35,
                    )

                    posterior_axes = []
                    for k, var in enumerate(posterior_vars):
                        values = np.asarray(posterior[var])
                        samples = (
                            values[(slice(None), *combination, j)]
                            if features
                            else values[:, j]
                        )
                        ax_posterior = fig.add_subplot(posterior_grid[k, 0])
                        posterior_plot(
                            ax_posterior,
                            samples=samples,
                            name=var,
                            color=response_color,
                            hdi_prob=posterior_hdi_prob,
                        )
                        posterior_axes.append(ax_posterior)

            annotation = ", ".join(map(str, combination))
            annotation_inverse = ""
            if encoder is not None:
                try:
                    ccinverse = invert_combination(combination, features, encoder)
                    ccinverse = ", ".join(map(str, ccinverse)).strip()
                    sep = " | " if len(ccinverse) <= 22 else " |\n"
                    annotation_inverse = f"{sep}{ccinverse}"
                except Exception:
                    pass

            for j in range(num_response):
                base = column_offset + j * kc
                main_col = base + 1 if show_traces else base
                ax = axes[row, main_col]
                ax.set_title(f"({annotation}, {j})" + annotation_inverse, fontsize=8)

        for index in range(
            len(page_combinations),
            num_rows_current * num_columns,
        ):
            row, column = divmod(index, num_columns)
            start_col = column * cols_per_combination

            for ax in axes[row, start_col:start_col + cols_per_combination]:
                ax.set_visible(False)

        for ax in fig.axes:
            ax.tick_params(axis="both", which="major", length=2, pad=1)
            ax.tick_params(axis="both", which="minor", length=1)
            ax.tick_params(axis="both", labelsize=8)
            ax.set_xlabel("")

        logger.info(f"Page {page + 1} of {num_pages} done.")
        figures.append([fig, axes])

    return figures
