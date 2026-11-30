import gc
import json
import logging
import os
import pickle
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
import pandas as pd
from numpyro.infer import MCMC
from sklearn.preprocessing import LabelEncoder

from hbmep.model import BaseModel

logger = logging.getLogger(__name__)

POSTERIOR_DIR = "posterior"
POSTERIOR_KEYS_PKL = "keys.pkl"
POSTERIOR_META_JSON = "meta.json"
DF_FILE = "df.pkl"
ENCODER_FILE = "encoder.pkl"
DATA_FILE = "data.pkl"  # Legacy file containing (df, encoder)
MODEL_STATE_FILE = "model_state.pkl"
MCMC_FILE = "mcmc.pkl"

ModelT = TypeVar("ModelT", bound=BaseModel)


def save(
    output_dir: str,
    *,
    model_state: dict | None = None,
    posterior: dict[str, np.ndarray] | None = None,
    df: pd.DataFrame | None = None,
    encoder: dict[str, LabelEncoder] | None = None,
    mcmc: MCMC | None = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    if model_state is not None:
        output_path = os.path.join(output_dir, MODEL_STATE_FILE)
        with open(output_path, "wb") as f:
            pickle.dump((model_state,), f, protocol=pickle.HIGHEST_PROTOCOL)

    if df is not None:
        output_path = os.path.join(output_dir, DF_FILE)
        with open(output_path, "wb") as f:
            pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)

    if encoder is not None:
        encoder_classes = {
            name: label_encoder.classes_
            for name, label_encoder in encoder.items()
        }
        output_path = os.path.join(output_dir, ENCODER_FILE)
        with open(output_path, "wb") as f:
            pickle.dump(encoder_classes, f, protocol=pickle.HIGHEST_PROTOCOL)

    if mcmc is not None:
        output_path = os.path.join(output_dir, MCMC_FILE)
        with open(output_path, "wb") as f:
            pickle.dump((mcmc,), f, protocol=pickle.HIGHEST_PROTOCOL)

    if posterior is not None:
        posterior_dir = os.path.join(output_dir, POSTERIOR_DIR)
        os.makedirs(posterior_dir, exist_ok=True)

        keys = list(posterior.keys())
        output_path = os.path.join(posterior_dir, POSTERIOR_KEYS_PKL)
        with open(output_path, "wb") as f:
            pickle.dump(keys, f, protocol=pickle.HIGHEST_PROTOCOL)

        items_meta = []
        num_draws = None
        for i, key in enumerate(keys):
            arr = np.asarray(posterior[key])

            if arr.ndim == 0:
                raise ValueError(
                    f"Posterior array for key '{key}' must have at least 1 dimension"
                )

            if num_draws is None:
                num_draws = int(arr.shape[0])
            elif arr.shape[0] != num_draws:
                raise ValueError(
                    "All posterior arrays must share the same first dimension "
                    f"(num draws). Got {num_draws} and {arr.shape[0]} for key '{key}'."
                )

            fname = f"arr_{i}.npy"
            np.save(os.path.join(posterior_dir, fname), arr)
            items_meta.append(
                {
                    "index": i,
                    "key": key,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                    "file": fname,
                }
            )

        meta = {
            "num_draws": 0 if num_draws is None else num_draws,
            "num_items": len(items_meta),
            "items": items_meta,
        }
        output_path = os.path.join(posterior_dir, POSTERIOR_META_JSON)
        with open(output_path, "w") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

    logger.debug("Saved to %s", output_dir)
    gc.collect()


def _load(
    output_dir: str,
    *,
    memmap_draw: int | None = None,
    data_file: str = DATA_FILE,
    model_state_file: str = MODEL_STATE_FILE,
    mcmc_file: str = MCMC_FILE,
) -> tuple[
    dict | None,
    dict[str, np.ndarray],
    pd.DataFrame | None,
    dict[str, LabelEncoder] | None,
    MCMC | None,
]:
    model_state = None
    df, encoder = None, None
    posterior: dict[str, np.ndarray] = {}
    mcmc = None

    src = os.path.join(output_dir, model_state_file)
    try:
        with open(src, "rb") as f:
            model_state, = pickle.load(f)
    except FileNotFoundError:
        logger.debug("%s not found in %s", model_state_file, output_dir)

    df_path = os.path.join(output_dir, DF_FILE)
    try:
        with open(df_path, "rb") as f:
            df = pickle.load(f)
    except FileNotFoundError:
        logger.debug("%s not found in %s", DF_FILE, output_dir)

    encoder_path = os.path.join(output_dir, ENCODER_FILE)
    try:
        with open(encoder_path, "rb") as f:
            encoder_classes = pickle.load(f)
    except FileNotFoundError:
        logger.debug("%s not found in %s", ENCODER_FILE, output_dir)
    else:
        encoder = {}
        for name, classes in encoder_classes.items():
            label_encoder = LabelEncoder()
            label_encoder.classes_ = classes
            encoder[name] = label_encoder

    if df is None or encoder is None:
        legacy_path = os.path.join(output_dir, data_file)
        try:
            with open(legacy_path, "rb") as f:
                legacy_df, legacy_encoder = pickle.load(f)
        except FileNotFoundError:
            logger.debug("%s not found in %s", data_file, output_dir)
        else:
            if df is None:
                df = legacy_df
            if encoder is None:
                encoder = legacy_encoder

    if memmap_draw is None:
        src = os.path.join(output_dir, mcmc_file)
        try:
            with open(src, "rb") as f:
                mcmc, = pickle.load(f)
        except FileNotFoundError:
            pass  # MCMC is optional.
        except Exception as exc:
            logger.warning("Could not load MCMC from %s: %s", src, exc)

    posterior_dir = os.path.join(output_dir, POSTERIOR_DIR)
    if os.path.isdir(posterior_dir):
        src = os.path.join(posterior_dir, POSTERIOR_KEYS_PKL)
        with open(src, "rb") as f:
            keys_list = pickle.load(f)

        src = os.path.join(posterior_dir, POSTERIOR_META_JSON)
        with open(src, "r") as f:
            meta = json.load(f)

        num_draws = int(meta.get("num_draws", 0))
        if memmap_draw is not None:
            if not (0 <= memmap_draw < num_draws):
                raise IndexError(
                    f"memmap_draw {memmap_draw} out of range [0, {num_draws - 1}]"
                )

        items = sorted(meta["items"], key=lambda item: item["index"])
        if len(items) != len(keys_list):
            raise ValueError("Posterior keys and items length mismatch")

        for i, key in enumerate(keys_list):
            src = os.path.join(posterior_dir, items[i]["file"])
            if memmap_draw is None:
                posterior[key] = np.load(src, mmap_mode=None)
            else:
                mm = np.load(src, mmap_mode="r")
                posterior[key] = mm[memmap_draw:memmap_draw + 1].copy()
                del mm

    return model_state, posterior, df, encoder, mcmc


@dataclass
class InferenceResult(Generic[ModelT]):
    model: ModelT
    posterior: dict[str, np.ndarray]
    df: pd.DataFrame | None = None
    encoder: dict[str, LabelEncoder] | None = None
    mcmc: MCMC | None = None

    def save(self, output_dir: str, *, save_mcmc: bool = False) -> None:
        save(
            output_dir,
            model_state=self.model.state_dict(),
            posterior=self.posterior,
            df=self.df,
            encoder=self.encoder,
            mcmc=self.mcmc if save_mcmc else None,
        )

    @classmethod
    def load(
        cls,
        output_dir: str,
        *,
        model_class: type[ModelT],
        memmap_draw: int | None = None,
    ) -> "InferenceResult[ModelT]":
        state, posterior, df, encoder, mcmc = _load(
            output_dir,
            memmap_draw=memmap_draw,
        )
        if state is None:
            raise ValueError(f"No model state found in {output_dir}")

        model = model_class()
        model.load_state_dict(state)

        return cls(
            model=model,
            posterior=posterior,
            df=df,
            encoder=encoder,
            mcmc=mcmc,
        )


def load(
    output_dir: str,
    *,
    model_class: type[ModelT],
    memmap_draw: int | None = None,
) -> InferenceResult[ModelT]:
    return InferenceResult.load(
        output_dir,
        model_class=model_class,
        memmap_draw=memmap_draw,
    )
