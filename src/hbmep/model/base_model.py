import tomllib
import logging
from collections.abc import Callable

import numpy as np
from jax import random, numpy as jnp, Array
from sklearn.preprocessing import LabelEncoder
import pandas as pd

from hbmep.structures import Variables, ModelSites
from hbmep.dataset import (
    process as _process,
    inverse_transform as _inverse_transform,
    make_prediction_dataset as _make_prediction_dataset
)
from hbmep.plotter import plotter
from hbmep.model.infer import InferenceMixin
from hbmep.model.default_kw import MCMCkw, NUTSkw
from hbmep.util import site, timing, make_pdf

logger = logging.getLogger(__name__)


class BaseModel(InferenceMixin, Variables):
    """
    Base class for hbMEP models.

    This class provides core functionality for loading and processing datasets,
    running inference (MCMC) to estimate curves, generating predictions,
    and plotting datasets and estimated curves.

    Notes
    -----
    - Subclasses must implement the `_model` method, which defines
      the probabilistic model.
    """
    def __init__(
        self,
        *,
        key: Array | None = None,
        config: dict | None = None,
        toml_path: str | None = None,
    ):
        super().__init__()
        self.key = random.key(0) if key is None else key
        self.sites = ModelSites()
        self.mcmc_kw = MCMCkw()
        self.nuts_kw = NUTSkw()

        if config is not None and toml_path is not None:
            raise ValueError("Specify either config or toml_path, not both")

        if toml_path is not None:
            with open(toml_path, "rb") as f:
                config = tomllib.load(f)

        if config is not None:
            self._update_config(config)

    def _update_config(self, config: dict) -> None:
        for key, value in config.get("variables", {}).items():
            setattr(self, key, value)

        self.mcmc_kw = MCMCkw(
            **{
                **self.mcmc_kw.model_dump(),
                **config.get("mcmc_kw", {}),
            }
        )
        self.nuts_kw = NUTSkw(
            **{
                **self.nuts_kw.model_dump(),
                **config.get("nuts_kw", {}),
            }
        )

    @property
    def mcmc_kw(self) -> MCMCkw:
        return self._mcmc_kw

    @mcmc_kw.setter
    def mcmc_kw(self, value: MCMCkw | dict) -> None:
        self._mcmc_kw = MCMCkw.model_validate(value)

    @property
    def nuts_kw(self) -> NUTSkw:
        return self._nuts_kw

    @nuts_kw.setter
    def nuts_kw(self, value: NUTSkw | dict) -> None:
        self._nuts_kw = NUTSkw.model_validate(value)

    @timing
    def process(
        self,
        df: pd.DataFrame,
        mask_non_positive: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
        return _process(
            df,
            **self.variables,
            mask_non_positive=mask_non_positive,
        )

    @timing
    def inverse_transform(
        self,
        df: pd.DataFrame,
        *,
        encoder: dict[str, LabelEncoder],
    ) -> pd.DataFrame:
        return _inverse_transform(
            df,
            encoder=encoder,
            features=self.features,
        )

    def make_prediction_dataset(
        self,
        df: pd.DataFrame,
        *,
        num_points: int = 100,
        min_intensity: float | None = None,
        max_intensity: float | None = None,
        scale: str = "linear",  # "linear", "log"
    ) -> pd.DataFrame:
        return _make_prediction_dataset(
            df,
            intensity=self.intensity,
            features=self.features,
            num_points=num_points,
            min_intensity=min_intensity,
            max_intensity=max_intensity,
            scale=scale,
        )

    def _model(self, intensity, features, response=None, **kw):
        raise NotImplementedError

    def __setattr__(self, name, value):
        super().__setattr__(name, value)

        if name == "_model" and hasattr(self, "sites"):
            super().__setattr__("sites", ModelSites())

    @staticmethod
    def gamma_likelihood(mu, c1, c2):
        def body_gamma_rate(mu, c1, c2):
            z = 1 / (c2 * mu)
            z = (1 / c1) + z
            return z

        def body_gamma_concentration(mu, beta):
            return beta * mu

        beta = body_gamma_rate(mu, c1, c2)
        alpha = body_gamma_concentration(mu, beta)
        return alpha, beta

    def state_dict(self) -> dict:
        key_data = random.key_data(self.key)
        return {
            "key_data": key_data.tolist(),
            "key_dtype": str(key_data.dtype.name),
            "variables": self.variables,
            "mcmc_kw": self.mcmc_kw.model_dump(),
            "nuts_kw": self.nuts_kw.model_dump(),
            "model_name": (
                None if getattr(self, "_model", None) is None
                else self._model.__name__
            ),
            "sites": self.sites.state_dict(),
        }

    def load_state_dict(self, state: dict):
        key_data = state.get("key_data", [0, 0])
        key_dtype = jnp.dtype(state.get("key_dtype", jnp.uint32))
        self.key = random.wrap_key_data(jnp.array(key_data, dtype=key_dtype))

        self._update_config({
            "variables": state.get("variables", {}),
            "mcmc_kw": state.get("mcmc_kw", {}),
            "nuts_kw": state.get("nuts_kw", {}),
        })

        model_name = state.get("model_name", None)
        if model_name is not None:
            if not hasattr(self, model_name):
                raise AttributeError(
                    f"{type(self).__name__} has no "
                    f"method '{model_name}' needed to restore _model."
                )
            self._model = getattr(self, model_name)

        self.sites = ModelSites.from_state(state.get("sites", {}))
        return self

    @timing
    def plot(
        self,
        df: pd.DataFrame,
        *,
        output_path: str,
        encoder: dict[str, LabelEncoder] | None = None,
        figsize: tuple[float, float] = (4, 2.8),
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
    ):
        """
        Parameters
        ----------
        sort_key : callable, optional
            Function mapping each feature combination tuple to a sortable value.
            Tuple entries follow the order of `features` and contain the values
            stored in `df` (encoded values if the dataframe was processed).
            Defaults to lexicographic ordering of the combinations.
            For example, with features=["participant", "condition"]:
            sort_key=lambda combination: (combination[1], combination[0])
        """
        logger.info("Plotting dataset...")
        logger.info(output_path)
        figures = plotter(
            df,
            **self.variables,
            encoder=encoder,
            figsize=figsize,
            num_rows=num_rows,
            num_columns=num_columns,
            sort_key=sort_key,
            response_colors=response_colors,
            hue=hue,
            mep_array=mep_array,
            mep_scale=mep_scale,
            mep_window=mep_window,
            mep_size_window=mep_size_window,
            mep_response=mep_response,
            trace_kw=trace_kw,
            scatter_kw=scatter_kw,
        )
        figures = [fig for fig, _ in figures]
        make_pdf(figures=figures, output_path=output_path)
        return

    @timing
    def plot_curves(
        self,
        df: pd.DataFrame,
        *,
        output_path: str,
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

        figsize: tuple[float, float] = (4, 2.8),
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
        logger.info("Plotting curves...")
        logger.info(output_path)
        figures = plotter(
            df,
            **self.variables,
            encoder=encoder,
            prediction_df=prediction_df,
            predictive=predictive,
            predictive_vars=predictive_vars,
            predictive_hdi_vars=predictive_hdi_vars,
            predictive_hdi_prob=predictive_hdi_prob,
            posterior=posterior,
            posterior_vars=posterior_vars,
            posterior_x_vars=posterior_x_vars,
            posterior_hdi_prob=posterior_hdi_prob,
            figsize=figsize,
            num_rows=num_rows,
            num_columns=num_columns,
            sort_key=sort_key,
            response_colors=response_colors,
            hue=hue,
            mep_array=mep_array,
            mep_scale=mep_scale,
            mep_window=mep_window,
            mep_size_window=mep_size_window,
            mep_response=mep_response,
            trace_kw=trace_kw,
            scatter_kw=scatter_kw,
            curve_kw=curve_kw,
        )
        figures = [fig for fig, _ in figures]
        make_pdf(figures=figures, output_path=output_path)
        return
