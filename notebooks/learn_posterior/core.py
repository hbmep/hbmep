import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")
import logging

import hbmep as mep
from jax import random
import pandas as pd

logger = logging.getLogger(__name__)

RESPONSE = [
    "PKPK_APB",
    # "PKPK_ECR",
    # "PKPK_FCR",
]

BUILD_DIR = os.path.expanduser(
    f"~/reports/hbmep/notebooks/learn_posterior/"
    f"num_response_{len(RESPONSE):02d}"
)
os.makedirs(BUILD_DIR, exist_ok=True)


def load_data():
    data_path = "https://zenodo.org/records/15875078/files/human_tms.csv?download=1"
    df = pd.read_csv(data_path)
    idx = df["participant_condition"].isin(["Uninjured"])
    df = df.loc[idx].reset_index(drop=True).copy()
    df = df[["TMSInt", "participant", *RESPONSE]]
    return df


def main():
    mep.enable_logging(BUILD_DIR)

    vars = dict(
        intensity="TMSInt",
        features=["participant"],
        response=RESPONSE,
    )
    mcmc_kw = dict(
        num_chains=4,
        num_warmup=100_000,
        num_samples=100_000,
        thinning=10,
    )
    nuts_kw = dict(
        target_accept_prob=.95,
        max_tree_depth=(12, 12)
    )
    config = dict(variables=vars, mcmc_kw=mcmc_kw, nuts_kw=nuts_kw)

    df = load_data()

    model_kw = dict(
        config=config,
        use_correlated_priors=True,
    )

    model = mep.StandardHB(**model_kw)

    df, encoder = model.process(df)
    _, post = model.run(df)
    model.print_summary(post)

    num_draws = post[mep.site.a].shape[0]
    idx = random.permutation(random.key(162), num_draws)
    post = {
        name: values[idx]
        for name, values in post.items()
    }

    inf = mep.InferenceResult(
        model=model,
        posterior=post,
        df=df,
        encoder=encoder,
    )
    inf.save(BUILD_DIR)
    predict(inf)
    return


def predict(inf: mep.InferenceResult):
    pred_df = inf.model.make_prediction_dataset(inf.df)
    ppd = inf.model.predict(pred_df, posterior=inf.posterior)
    out = os.path.join(BUILD_DIR, "curves.pdf")
    inf.model.plot_curves(
        output_path=out,
        df=inf.df,
        encoder=inf.encoder,
        prediction_df=pred_df,
        predictive=ppd,
        posterior=inf.posterior,
        posterior_vars=(mep.site.a,),
        posterior_x_vars=(mep.site.a,),
    )
    return


if __name__ == "__main__":
    main()
