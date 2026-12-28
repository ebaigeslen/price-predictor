"""Schema for one clean product: the only fields the price predictor needs."""

from pydantic import BaseModel, ConfigDict, Field

from . import config


class Product(BaseModel):
    """One clean product. Building it raises ValidationError if a config rule is broken."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    title: str = Field(min_length=1)                                                      # no empty title
    category: str = Field(min_length=1)                                                   # file the product came from
    price: float = Field(ge=config.MIN_PRICE, le=config.MAX_PRICE)                        # in dollars, inside the price range
    text: str = Field(min_length=config.MIN_CHARS, max_length=config.MAX_CHARS_TOTAL)    # title + description + features + details
    weight_lbs: float | None = Field(default=None, gt=0)                                  # None when unknown, else positive
