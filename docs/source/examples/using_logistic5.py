# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# (using_logistic5)=
# # Using Logistic-5
#

# %% [markdown]
# We use the same dataset from {ref}`getting_started` with a five-parameter logistic-5 function.
#

# %% tags=["remove-input", "remove-output"]
from util import plot

# %% tags=["remove-output"]
import os

import pandas as pd
import hbmep as mep

url = "https://raw.githubusercontent.com/hbmep/hbmep/refs/heads/docs-data/data/mock_data.csv"
df = pd.read_csv(url)


# %% [markdown]
# ## Build the model

# %% tags=["remove-output"]
model = mep.StandardHB()

# Point to the respective columns in dataframe
model.intensity = "TMSIntensity"
model.features = ["participant"]
model.response = ["PKPK_ECR", "PKPK_FCR"]

# Set the function
model._model = model.logistic5


# %% [markdown]
# ## Running the model

# %% tags=["hide-output"]
# Process the dataframe
df, encoder = model.process(df)

# Run
mcmc, posterior = model.run(df=df)

# Check convergence diagnostics
summary_df = model.summary(posterior)
print(summary_df.to_string())


# %% [markdown]
# ## Visualizing the curves

# %% tags=["remove-output"]
# Create prediction dataframe
prediction_df = model.make_prediction_dataset(df=df, num_points=1000)

# Use the model to predict on the prediction dataframe
predictive = model.predict(df=prediction_df, posterior=posterior)

# Create the output directory
current_dir = os.getcwd()
output_dir = os.path.join(current_dir, "hbmep-using-logistic5")
os.makedirs(output_dir, exist_ok=True)

# Plot estimated curves
output_path = os.path.join(output_dir, "curves.pdf")
model.plot_curves(
    df=df,
    prediction_df=prediction_df,
    predictive=predictive,
    posterior=posterior,
    encoder=encoder,
    output_path=output_path
)


# %% tags=["remove-input"]
plot(
    df=df,
    **model.variables,
    encoder=encoder,
    posterior=posterior,
    prediction_df=prediction_df,
    predictive=predictive,
    predictive_hdi_var=mep.site.obs,
    predictive_hdi_prob=0.95,
)


# %% [markdown]
# ## Accessing parameters

# %% [markdown]
# In this model, the parameter `a` corresponds to the $S_{50}$ and can be accessed as below.
#

# %%
# S50 parameter
a = posterior[mep.site.a]
print(a.shape)
