import logging
from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np
from jax import Array
import numpyro as pyro
from numpyro.infer import NUTS, MCMC, Predictive
from numpyro.infer.inspect import get_dependencies as get_deps

import arviz as az
import pandas as pd

from hbmep.util import timing

logger = logging.getLogger(__name__)


class InferenceMixin:
    def take_intensity(self, df: pd.DataFrame) -> np.ndarray:
        columns = (
            self.intensity if isinstance(self.intensity, list)
            else [self.intensity]
        )
        return df[columns].to_numpy()

    def take_features(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.features].to_numpy()

    def take_response(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.response].to_numpy()

    def get_deps(self, df: pd.DataFrame, **kw):
        return get_deps(
            self._model,
            intensity=self.take_intensity(df),
            features=self.take_features(df),
            response=self.take_response(df),
            **kw,
        )

    @timing
    def trace(
        self,
        df: pd.DataFrame,
        *,
        key: Array | None = None,
        **kw,
    ):
        key = self.key if key is None else key
        with pyro.handlers.seed(rng_seed=key):
            trace = pyro.handlers.trace(self._model).get_trace(
                intensity=self.take_intensity(df),
                features=self.take_features(df),
                response=self.take_response(df),
                **kw,
            )
        return trace

    @timing
    def run(
        self,
        df: pd.DataFrame,
        *,
        mcmc: MCMC | None = None,
        extra_fields: list | tuple = (),
        init_params=None,
        key: Array | None = None,
        **kw,
    ) -> tuple[MCMC, dict]:
        key = self.key if key is None else key

        if not self.sites.sample:
            model_trace = self.trace(df, key=key, **kw)
            self.sites.update(model_trace)

        if mcmc is None:
            kernel = NUTS(self._model, **self.nuts_kw.model_dump())
            mcmc = MCMC(kernel, **self.mcmc_kw.model_dump())

        mcmc.run(
            key,
            intensity=self.take_intensity(df),
            features=self.take_features(df),
            response=self.take_response(df),
            extra_fields=extra_fields,
            init_params=init_params,
            **kw,
        )

        posterior = mcmc.get_samples()
        posterior = {u: np.asarray(v) for u, v in posterior.items()}
        return mcmc, posterior

    @timing
    def predict(
        self,
        df: pd.DataFrame,
        *,
        posterior: dict | None = None,
        return_sites: list[str] | None = None,
        num_samples: int = 100,
        key: Array | None = None,
        **kw,
    ) -> dict:
        if posterior is None:   # prior predictive
            predictive_fn = Predictive(
                model=self._model,
                num_samples=num_samples,
                return_sites=return_sites
            )
        else:   # posterior predictive
            predictive_fn = Predictive(
                model=self._model,
                posterior_samples=posterior,
                return_sites=return_sites
            )

        # Generate predictions
        key = self.key if key is None else key
        predictive = predictive_fn(
            key,
            intensity=self.take_intensity(df),
            features=self.take_features(df),
            **kw,
        )

        predictive = {u: np.asarray(v) for u, v in predictive.items()}
        return predictive

    @timing
    def summary(
        self,
        samples: dict,
        *,
        prob: float = 0.95,
        return_sites: list[str] | None = None,
        exclude_deterministic: bool = True,
        **kw,
    ) -> pd.DataFrame:
        default_sites = [*self.sites.sample]
        if not exclude_deterministic:
            default_sites += self.sites.deterministic

        if return_sites is None:
            return_sites = default_sites
        else:
            excluded = {
                name[1:] for name in return_sites
                if name.startswith("~")
            }
            included = [
                name for name in return_sites
                if not name.startswith("~")
            ]
            return_sites = [
                name for name in (included or default_sites)
                if not any(fnmatchcase(name, pattern) for pattern in excluded)
            ]

        return_sites = [name for name in return_sites if name in samples]
        if not return_sites:
            raise ValueError(
                "No matching sites. Specify return_sites explicitly "
                "or initialize model.sites from a model trace."
            )

        num_chains = self.mcmc_kw.num_chains

        reshaped = {}
        for name in return_sites:
            values = np.asarray(samples[name])
            if values.ndim == 0 or values.shape[0] % num_chains:
                raise ValueError(
                    f"Samples for {name!r} must have a leading dimension "
                    f"divisible by num_chains={num_chains}"
                )

            reshaped[name] = values.reshape(
                num_chains,
                -1,
                *values.shape[1:],
            )

        return az.summary(
            reshaped,
            var_names=return_sites,
            hdi_prob=prob,
            **kw,
        )

    def print_summary(
        self,
        samples: dict,
        *,
        prob: float = 0.95,
        return_sites: list[str] | None = None,
        exclude_deterministic: bool = True,
        **kw,
    ) -> None:
        summary_df = self.summary(
            samples,
            prob=prob,
            return_sites=return_sites,
            exclude_deterministic=exclude_deterministic,
            **kw,
        )
        logger.info("Summary:\n%s", summary_df.to_string())
