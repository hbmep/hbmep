# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: .venv (3.11.14)
#     language: python
#     name: python3
# ---

# %% [markdown]
# (getting_started)=
# # Getting Started
#

# %% [markdown]
# We're going to use a standard hierarchical Bayesian model and the rectified-logistic function to estimate neural recruitment curves.
#

# %% [markdown]
# ## A Simple Example
# ```{eval-rst}
# .. tip::
#
#     If you have trouble running the commands in this tutorial, please copy the command
#     and its output, then `open an issue <https://github.com/hbmep/hbmep/issues/new/choose>`_ on our GitHub repository. We'll do our best to help you!
# ```
#

# %% [markdown]
# Begin by reading the [mock_data.csv](https://raw.githubusercontent.com/hbmep/hbmep/docs-data/data/mock_data.csv) file:
#

# %% tags=["remove-input", "remove-output"]
from util import plot

# %%
import pandas as pd

url = "https://raw.githubusercontent.com/hbmep/hbmep/refs/heads/docs-data/data/mock_data.csv"
df = pd.read_csv(url)


# %% tags=["remove-input"]
print(f"df shape:\t\t{df.shape}")
print(f"df columns:\t\t{', '.join(df.columns.tolist())}")
print(f"All participants:\t{', '.join(df['participant'].unique().tolist())}")

n = 5
print(f"\nFirst {n} rows:\n\n{df.head(n=n).to_string()}")

# %% [markdown]
# This dataset contains TMS responses (peak-to-peak amplitude, in mV) for three participants (P1, P2, P3), recorded from two muscles (ECR and FCR). 
# The column `TMSIntensity` represents stimulation intensity in percent maximum stimulator output (0–100% MSO).
#

# %% [markdown] vscode={"languageId": "plaintext"}
# ## Build the model
#

# %% [markdown]
# (build-the-model)=
# Next, we initialize a standard hierarchical Bayesian model. This step typically consists of assigning the model’s attributes to the appropriate dataframe columns, setting the sampling parameters, and choosing the recruitment curve function.
#

# %% tags=["remove-output"]
import hbmep as mep

model = mep.StandardHB()

# Point to the columns in dataframe
model.intensity = "TMSIntensity"
model.features = ["participant"]
model.response = ["PKPK_ECR", "PKPK_FCR"]

# Specify the sampling parameters
model.mcmc_kw = {
    "num_chains": 4,
    "thinning": 1,
    "num_warmup": 1000,
    "num_samples": 1000,
}

# Set the function
model._model = model.rectified_logistic


# %% [markdown]
# ## Running the model
#

# %% [markdown]
# Before running the model, we can visualize the dataset. Since the plot is saved as a PDF, we need to specify an output path.
#

# %% tags=["remove-output"]
import os

# Create the output directory
current_dir = os.getcwd()
output_dir = os.path.join(current_dir, "hbmep-getting-started")
os.makedirs(output_dir, exist_ok=True)

# Plot dataset and save it as a PDF
output_path = os.path.join(output_dir, "dataset.pdf")
model.plot(df, output_path=output_path)


# %% tags=["remove-input"]
plot(df=df, **model.variables)


# %% [markdown]
# The plot shows rows as participants and columns as muscles. The x-axis is TMS intensity (% MSO), and the y-axis is MEP peak-to-peak amplitude (mV).
#

# %% [markdown]
# Next, we process the dataframe by encoding categorical feature columns. This returns the same dataframe with encoded values, plus an encoder dictionary for mapping back to original labels.
#

# %% tags=["remove-output"]
# Process the dataframe
df, encoder = model.process(df)


# %% tags=["remove-input"]
print(f"Encoded participants:\t{', '.join(map(str, df['participant'].unique().tolist()))}")

f = sorted(df[model.features[0]].unique().tolist())
finv = encoder[model.features[0]].inverse_transform(f)
f = map(str, f)
mapping = [" -> ".join(u) for u in list(zip(f, finv))]
print(f"Participant mapping:\t{', '.join(mapping)}")


# %% [markdown]
# Now we run the model to estimate curves.
#

# %% tags=["hide-output"]
# Run
mcmc, posterior = model.run(df=df)

# Check convergence diagnostics
summary_df = model.summary(posterior)
print(summary_df.to_string())


# %% [markdown]
# ## Generate posterior predictive
#

# %% [markdown]
# Before plotting the curves, we have to generate predictions using the posterior. The following returns the posterior predictive distribution.
#

# %% tags=["remove-output"]
# Create prediction dataframe
prediction_df = model.make_prediction_dataset(df=df, num_points=1000)

# Use the model to predict on the prediction dataframe
predictive = model.predict(df=prediction_df, posterior=posterior)


# %% [markdown]
# ## Visualizing the curves
#

# %% [markdown]
# We can use the posterior predictive to plot the estimated curves. Again, we specify the path where the generated PDF will be stored.
#

# %% tags=["remove-output"]
# Plot estimated curves
output_path = os.path.join(output_dir, "curves.pdf")
model.plot_curves(
    df=df,
    output_path=output_path,
    prediction_df=prediction_df,
    predictive=predictive,
    posterior=posterior,
    encoder=encoder,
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
# In each panel above, the top plot shows the estimated curve overlaid on data, and the bottom plot shows the posterior distribution of the threshold parameter.
# The shading indicates the 95% highest density intervals around the curves and contain most of the data. 
#

# %% [markdown]
# ## Mixture extension

# %% [markdown]
# The curves look good overall, except for participant P1's FCR muscle, where the growth rate seems to be biased by a few data points. 
# This can be addressed with a mixture model. To enable it, we can add the following line at the end of the [model-building code](build-the-model):
#
# ```python
# # Enable mixture model
# model.use_mixture = True
# ```
#
# For a complete example, see {ref}`mixture_extension`.

# %% [markdown]
# ## Accessing parameters

# %% [markdown]
# Each participant, muscle combination is assigned a tuple index, which can be used to access the curve parameters, which are stored in the ``posterior`` dictionary as NumPy arrays. 
# Here we show how to access the threshold parameter.
#

# %%
# Threshold parameter
a = posterior[mep.site.a]


# %% tags=["remove-input"]
print(f"Shape of a:\t{a.shape}")
print(f"\nFirst dimension corresponds to the number of samples:\t\t{a.shape[0]}")
print(f"Second dimension corresponds to the number of participants:\t{a.shape[1]}")
print(f"Last dimension corresponds to the number of muscles:\t\t{a.shape[2]}")


# %% [markdown]
# By default, we have 4000 posterior samples (4 chains, 1000 samples each). We can set more chains or samples by updating the [model-building code](build-the-model):
#
# ```python
# # Use 4 chains, 2000 samples each, for a total of 8000 samples
# model.mcmc_kw = {
#     "num_chains": 4,
#     "thinning": 1,
#     "num_warmup": 2000,
#     "num_samples": 2000,
# }
# ```

# %% [markdown]
# The other curve parameters can be accessed similarly using their keys.
#

# %%
print(f"{mep.site.b} controls the growth rate")
print(f"{mep.site.g} is the offset")
print(f"({mep.site.g} + {mep.site.h}) is the saturation")


# %% [markdown]
# ## Saving the model

# %% [markdown]
# We can save the model, posterior samples, and other objects for later analysis.
# Note that we don't save the predictions as we can always generate them after loading the saved model.
#

# %% tags=["remove-output"]
# Inference result
inference = mep.InferenceResult(
    model=model,
    posterior=posterior,
    df=df,
    encoder=encoder,
    mcmc=mcmc
)

# Save to output directory
inference.save(output_dir)


# %% [markdown]
# ## Loading the saved model

# %% [markdown]
# A saved model can be loaded by specifying the directory where it's saved as follows.

# %% tags=["remove-output"]
# Load inference result
inference = mep.load(output_dir, model_class=mep.StandardHB)

model, posterior, df, encoder, mcmc = (
    inference.model,
    inference.posterior,
    inference.df, inference.encoder,
    inference.mcmc
)


# %% [markdown]
# ## Using other functions
#

# %% [markdown]
# Alternatively, we can use other functions to estimate the recruitment curves. The following choices are available:
#
# * logistic-4, also known as the Boltzmann sigmoid, is the most common function used to estimate recruitment curves
# * logistic-5 is a more generalized version of logistic-4
# * rectified-linear
#
# If estimating threshold is not important, we recommend using logistic-5 over logistic-4, which has a much better predictive performance.
#

# %% [markdown]
# For example, to use logistic-5 function, we need to update the [model-building code](build-the-model) and point to it, and rest of the tutorial remains the same.
#
# ```python
# # Set the function to logistic-5
# model._model = model.logistic5
# ```
#
# For a complete example, see {ref}`using_logistic5`.
#
