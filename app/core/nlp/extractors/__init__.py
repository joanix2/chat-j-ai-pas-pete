"""Extracteurs du pipeline NLP. Un extracteur s'ajoute avec `registry.register(MonExtracteur())`."""
from __future__ import annotations

from ..registry import ExtractorRegistry


def register_defaults(registry: ExtractorRegistry) -> None:
    from .numeric import (DecimalExtractor, DurationExtractor, IntegerExtractor, MoneyExtractor,
                          PercentageExtractor, QuantityExtractor)
    from .operators import AggregationExtractor, OperatorExtractor, OrderingExtractor
    from .schema import (SchemaAttributeExtractor, SchemaConceptExtractor, SchemaEntityExtractor,
                         SchemaRelationshipExtractor)
    from .temporal import DateExtractor, DateRangeExtractor
    from .textual import BooleanExtractor, NamedEntityExtractor, TextExtractor

    for cls in (IntegerExtractor, DecimalExtractor, PercentageExtractor, MoneyExtractor, QuantityExtractor,
                DurationExtractor, DateExtractor, DateRangeExtractor, BooleanExtractor, TextExtractor,
                NamedEntityExtractor, OperatorExtractor, AggregationExtractor, OrderingExtractor, SchemaEntityExtractor,
                SchemaAttributeExtractor, SchemaRelationshipExtractor, SchemaConceptExtractor):
        registry.register(cls())
