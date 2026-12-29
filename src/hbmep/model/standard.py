import logging

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr
import numpyro as pyro
import numpyro.distributions as dist

from hbmep import functional as F
from hbmep.model import BaseModel
from hbmep.util import site

logger = logging.getLogger(__name__)
EPS = 1e-3


class StandardHB(BaseModel):
    """
    Standard hierarchical Bayesian model for MEP recruitment curves.

    Supports multiple recruitment functions, an optional mixture component for
    outliers, and an optional joint prior for threshold, growth rate, and
    saturation height in the rectified-logistic model.

    Notes
    -----
    - Uses default priors for TMS 0--100% MSO intensity and peak-to-peak MEP
      amplitudes in millivolts (mV).
    - To customize the default priors, subclass ``StandardHB`` and override
      the ``_priors`` property.
    """
    def __init__(
        self,
        *args,
        likelihood: str = "gamma",
        use_mixture: bool = False,
        use_correlated_priors: bool = False,
        **kw,
    ):
        super().__init__(*args, **kw)

        if likelihood not in ("gamma", "lognormal"):
            raise ValueError(
                "likelihood must be 'gamma' or 'lognormal'"
            )

        self.likelihood = likelihood
        self.use_mixture = use_mixture
        self.use_correlated_priors = use_correlated_priors
        return

    @property
    def _independent_priors(self):
        return {
            site.a.loc: (50.0, 50.0),
            site.a.scale: (50.0,),
            site.b.scale: (5.0,),

            site.g.scale: (0.1,),
            site.h.scale: (5.0,),
            site.v.scale: (5.0,),

            site.c1.scale: (
                5.0 if self.likelihood == "gamma" else 1.0,
            ),
            site.c2.scale: (0.5,),
        }

    @property
    def _correlated_priors(self):
        return {
            site.a.loc: (50.0, 50.0),
            site.a.scale: (50.0,),

            site.b.loc: (0.5, 1.0),
            site.b.scale: (5.0,),

            site.h.loc: (3.0, 5.0),
            site.h.scale: (5.0,),

            site.g.scale: (0.1,),
            site.v.scale: (5.0,),

            site.c1.scale: (
                5.0 if self.likelihood == "gamma" else 1.0,
            ),
            site.c2.scale: (0.5,),
        }

    @property
    def _priors(self):
        if self.use_correlated_priors:
            return self._correlated_priors
        return self._independent_priors

    def _model(self, *args, **kw):
        return self.rectified_logistic(*args, **kw)

    def _sample_priors(self, *, num_features, use_v, **priors):
        use_c2 = self.likelihood in ("gamma",)
        sample_fn = (
            self._sample_correlated_priors
            if self.use_correlated_priors
            else self._sample_independent_priors
        )
        return sample_fn(
            num_features=num_features,
            use_v=use_v,
            use_c2=use_c2,
            **priors,
        )

    def _sample_independent_priors(
        self,
        *,
        num_features,
        use_v,
        use_c2,
        **priors,
    ):
        priors = {**self._priors, **priors}

        # Hyper-priors
        a_loc = pyro.sample(
            site.a.loc,
            dist.TruncatedNormal(*priors[site.a.loc], low=0),
        )

        fn_names = [site.b, site.g, site.h]
        lik_names = [site.c1]

        if use_v:
            fn_names.append(site.v)
        if use_c2:
            lik_names.append(site.c2)

        scales = {
            name: pyro.sample(
                site(name).scale,
                dist.HalfNormal(*priors[site(name).scale]),
            )
            for name in [site.a, *fn_names, *lik_names]
        }

        fn_params, lik_params = {}, {}

        with pyro.plate(site.num_response, self.num_response):
            with pyro.plate_stack(
                site.num_features, num_features, rightmost_dim=-2
            ):
                # Priors
                fn_params[site.a] = pyro.sample(
                    site.a,
                    dist.TruncatedNormal(
                        a_loc, scales[site.a], low=0
                    ),
                )

                for names, params in (
                    (fn_names, fn_params),
                    (lik_names, lik_params),
                ):
                    for name in names:
                        raw = pyro.sample(site(name).raw, dist.HalfNormal(1))
                        params[name] = pyro.deterministic(
                            name, scales[name] * raw
                        )

        return fn_params, lik_params

    def _sample_correlated_priors(
        self,
        *,
        num_features,
        use_v,
        use_c2,
        **priors,
    ):
        priors = {**self._priors, **priors}

        # Hyper-priors
        correlated_names = [site.a, site.b, site.h]
        fn_names = [site.g]
        lik_names = [site.c1]

        if use_v:
            fn_names.append(site.v)
        if use_c2:
            lik_names.append(site.c2)

        scales = {
            name: pyro.sample(
                site(name).scale,
                dist.HalfNormal(*priors[site(name).scale]),
            )
            for name in [*correlated_names, *fn_names, *lik_names]
        }

        fn_params, lik_params = {}, {}

        with pyro.plate(site.num_response, self.num_response):
            loc = jnp.stack(
                [
                    pyro.sample(
                        site(name).loc,
                        dist.TruncatedNormal(
                            *priors[site(name).loc],
                            low=0,
                        ),
                    )
                    for name in correlated_names
                ],
                axis=-1,
            )
            scale = jnp.stack(
                [scales[name] for name in correlated_names],
                axis=-1,
            )

            # Truncated-normal moments
            t = loc / scale
            ratio = jnp.exp(-0.5 * t ** 2) / (
                jnp.sqrt(2.0 * jnp.pi) * ndtr(t)
            )
            mean = loc + scale * ratio
            variance = scale ** 2 * (
                1.0 - t * ratio - ratio ** 2
            )

            # Moment-matched lognormal parameters
            log_variance = jnp.log1p(variance / mean**2)
            log_scale = jnp.sqrt(log_variance)
            log_loc = jnp.log(mean) - 0.5 * log_variance

            # Cholesky factor of the log-parameter
            # correlation matrix
            corr_chol = pyro.sample(
                "abh_corr_chol",
                dist.LKJCholesky(
                    dimension=len(correlated_names),
                    concentration=1.0,
                ),
            )

            # L = diag(log_scale) @ corr_chol
            scale_tril = log_scale[..., :, None] * corr_chol
            pyro.deterministic(
                "abh_log_corr",
                corr_chol @ jnp.swapaxes(corr_chol, -1, -2),
            )

            with pyro.plate_stack(
                site.num_features, num_features, rightmost_dim=-2
            ):
                # Priors
                log_abh = pyro.sample(
                    "abh_log",
                    dist.MultivariateNormal(
                        loc=log_loc,
                        scale_tril=scale_tril,
                    ),
                )
                abh = jnp.exp(log_abh)

                for index, name in enumerate(correlated_names):
                    fn_params[name] = pyro.deterministic(
                        name, abh[..., index]
                    )

                for names, params in (
                    (fn_names, fn_params),
                    (lik_names, lik_params),
                ):
                    for name in names:
                        raw = pyro.sample(
                            site(name).raw,
                            dist.HalfNormal(1),
                        )
                        params[name] = pyro.deterministic(
                            name, scales[name] * raw
                        )

        return fn_params, lik_params

    def _likelihood(self, mu, lik_params):
        if self.likelihood == "gamma":
            concentration, rate = self.gamma_likelihood(
                mu=mu,
                c1=lik_params[site.c1],
                c2=lik_params[site.c2],
            )
            return dist.Gamma(
                concentration=concentration,
                rate=rate,
            )

        if self.likelihood == "lognormal":
            return dist.LogNormal(
                loc=jnp.log(mu),
                scale=lik_params[site.c1],
            )

        raise ValueError(
            f"Unknown likelihood: {self.likelihood!r}"
        )

    def _observe(
        self,
        *,
        mu,
        response,
        num_data,
        fn_params,
        lik_params,
        features,
        mu_site=site.mu,
        obs_site=site.obs,
    ):
        g, h = fn_params[site.g], fn_params[site.h]

        lik_params = {
            name: values[*features.T]
            for name, values in lik_params.items()
        }

        if self.use_mixture:
            if response is None:
                q = 0.0
            else:
                q = pyro.sample(site.outlier_prob, dist.Uniform(0.0, 0.01))

        mask_obs = True if response is None else ~np.isnan(response)

        with pyro.handlers.mask(mask=mask_obs):
            with pyro.plate(site.num_response, self.num_response):
                with pyro.plate(site.num_data, num_data):
                    mu = pyro.deterministic(mu_site, mu)

                    if self.use_mixture:
                        mixing_distribution = dist.Categorical(
                            probs=jnp.stack([1 - q, q], axis=-1)
                        )
                        component_distributions = [
                            self._likelihood(mu, lik_params),
                            dist.HalfNormal(
                                scale=(g[*features.T] + h[*features.T])
                            ),
                        ]
                        dist_ = dist.MixtureGeneral(
                            mixing_distribution=mixing_distribution,
                            component_distributions=component_distributions,
                        )
                    else:
                        dist_ = self._likelihood(mu, lik_params)

                    y_ = pyro.sample(obs_site, dist_, obs=response)

                    if self.use_mixture:
                        log_probs = dist_.component_log_probs(y_)
                        pyro.deterministic(
                            f"{obs_site}_p",
                            log_probs - jax.nn.logsumexp(
                                log_probs, axis=-1, keepdims=True
                            ),
                        )

    def _forward_pass(
        self,
        intensity,
        features,
        response,
        *,
        functional,
        **functional_kw,
    ):
        fn_params, lik_params = self._sample_priors(
            num_features=np.max(features, axis=0) + 1,
            use_v=functional in (
                F.rectified_logistic,
                F.logistic5,
            ),
        )

        params = {
            name: values[*features.T]
            for name, values in fn_params.items()
        }
        mu = functional(intensity, **params, **functional_kw)

        return self._observe(
            mu=mu,
            response=response,
            num_data=intensity.shape[0],
            fn_params=fn_params,
            lik_params=lik_params,
            features=features,
        )

    def rectified_logistic(self, intensity, features, response=None, **kw):
        return self._forward_pass(
            intensity,
            features,
            response,
            functional=F.rectified_logistic,
            eps=EPS,
        )

    def logistic5(self, intensity, features, response=None, **kw):
        return self._forward_pass(
            intensity,
            features,
            response,
            functional=F.logistic5,
        )

    def logistic4(self, intensity, features, response=None, **kw):
        return self._forward_pass(
            intensity,
            features,
            response,
            functional=F.logistic4,
        )

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["standard_hb"] = {
            "likelihood": self.likelihood,
            "use_mixture": self.use_mixture,
            "use_correlated_priors": self.use_correlated_priors,
        }
        return state

    def load_state_dict(self, state: dict):
        super().load_state_dict(state)
        d = state.get("standard_hb") or {}
        self.likelihood = d.get("likelihood", self.likelihood)
        self.use_mixture = d.get("use_mixture", self.use_mixture)
        self.use_correlated_priors = d.get(
            "use_correlated_priors",
            self.use_correlated_priors
        )
        return self

    @property
    def population_sites(self):
        names = [
            site.a.loc,
            site.a.scale,
            site.b.scale,
            site.g.scale,
            site.h.scale,
            site.v.scale,
            site.c1.scale,
        ]

        if self.likelihood == "gamma":
            names.append(site.c2.scale)

        if self.use_correlated_priors:
            names.extend([
                site.b.loc,
                site.h.loc,
                "abh_corr_chol",
            ])

        return tuple(names)
