from pydantic import BaseModel, ConfigDict, Field, field_validator


class MCMCkw(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    num_chains: int = Field(default=4, ge=1)
    num_warmup: int = Field(default=2000, ge=0)
    num_samples: int = Field(default=1000, ge=1)
    thinning: int = Field(default=1, ge=1)
    progress_bar: bool = True


class NUTSkw(BaseModel):
    @field_validator("max_tree_depth", mode="before")
    @classmethod
    def parse_tuple(cls, value):
        if isinstance(value, str):
            value = value.strip().removeprefix("(").removesuffix(")")
            if "," in value:
                return tuple(int(x.strip()) for x in value.split(","))
            return int(value)
        return value

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    target_accept_prob: float = Field(default=0.8, gt=0, lt=1)
    max_tree_depth: int | tuple[int, int] = (10, 10)
    dense_mass: bool | list[tuple[str, ...]] = False
