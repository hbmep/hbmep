from hbmep.util import site


class Variables:
    def __init__(self):
        self.intensity: str = ""
        self.features: list[str] = []
        self.__response: list[str] = []

    @property
    def variables(self) -> dict:
        return {
            "intensity": self.intensity,
            "features": self.features,
            "response": self.response,
        }

    @property
    def regressors(self) -> list[str]:
        return [self.intensity, *self.features]

    @property
    def num_features(self) -> int:
        return len(self.features)

    @property
    def response(self) -> list[str]:
        return self.__response

    @response.setter
    def response(self, response: list[str] | str):
        if isinstance(response, str):
            response = [response]

        if not (
            isinstance(response, list)
            and all(isinstance(r, str) for r in response)
        ):
            raise ValueError("Response must be a list of strings")

        if not response:
            raise ValueError("Response must have length greater than 0")

        old = self.__response
        self.__response = response
        self._on_response_changed(old, response)

    @property
    def num_response(self) -> int:
        return len(self.response)

    def _on_response_changed(
        self,
        old: list[str],
        new: list[str],
    ) -> None:  # subclass hook: react when response is changed
        pass


class ModelSites:
    def __init__(self):
        self.types: dict[str, str] = {}
        self.sample: list[str] = []
        self.deterministic: list[str] = []
        self.obs: list[str] = []

    def update(self, model_trace: dict) -> None:
        self.types = {
            name: node["type"]
            for name, node in model_trace.items()
        }

        self.sample = [
            name
            for name, typ in self.types.items()
            if (
                typ == "sample"
                and site.obs not in name.split("_")
                and name != site.outlier_prob
            )
        ]

        self.deterministic = [
            name
            for name, typ in self.types.items()
            if typ == "deterministic"
        ]

        self.obs = [
            name
            for name in self.types
            if site.obs in name.split("_")
        ]

    def state_dict(self) -> dict:
        return {
            "types": dict(self.types),
            "sample": list(self.sample),
            "deterministic": list(self.deterministic),
            "obs": list(self.obs),
        }

    def load_state_dict(self, state: dict):
        self.types = dict(state.get("types", {}))
        self.sample = list(state.get("sample", []))
        self.deterministic = list(state.get("deterministic", []))
        self.obs = list(state.get("obs", []))
        return self

    @classmethod
    def from_state(cls, state: dict):
        return cls().load_state_dict(state)
